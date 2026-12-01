"""Offline SDK integration tests. HTTP responses are fixtures, not live API results."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, os, unittest
import httpx
from openai import OpenAI
from rag_openai import OpenAIRAG, APPROACH

class OpenAIIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.data = self.folder / "data"
        self.data.mkdir()
        (self.data/"a.md").write_text("# Semantic handbook\nGeneral guidance about campus devices.")
        (self.data/"b.md").write_text("# Printer\nPrinter support costs twenty credits.")
        (self.data/"c.md").write_text("# Cooking\nFresh vegetables are used in the kitchen.")
        self.requests = []
        def transport(request):
            payload = json.loads(request.content)
            self.requests.append((request.url.path, payload))
            if request.url.path.endswith("/embeddings"):
                rows = []
                for i,text in enumerate(payload["input"]):
                    v = [0.8, 0.6] if text.startswith("Printer.") else [0, 1] if text.startswith("Cooking.") else [1, 0]
                    rows.append({"object":"embedding", "index":i, "embedding":v})
                return httpx.Response(200,json={"object":"list", "data":list(reversed(rows)),
                    "model":payload["model"], "usage":{"prompt_tokens":10,"total_tokens":10}})
            if request.url.path.endswith("/responses"):
                return httpx.Response(200,json={"id":"resp_fixture", "object":"response",
                    "created_at":0,"status":"completed", "model":payload["model"],
                    "output":[{"type":"message","id":"msg_fixture","status":"completed",
                    "role":"assistant","content":[{"type":"output_text","text":"Twenty credits.","annotations":[]}]}],
                    "usage":{"input_tokens":10,"output_tokens":3,"total_tokens":13}})
            raise AssertionError("Unexpected endpoint " + str(request.url))
        self.client = OpenAI(api_key="fixture-only-no-real-credential",max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)))

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def make_rag(self, **kwargs):
        return OpenAIRAG(self.data,client=self.client,index_dir=self.folder/"index",**kwargs)

    def test_actual_sdk_parses_embedding_and_response_fixtures(self):
        result = self.make_rag().ask("printer")
        expected = "b.md" if APPROACH == "hybrid" else "a.md"
        self.assertEqual(result["sources"][0]["source"],expected)
        self.assertEqual(result["answer"],"Twenty credits.")
        path, request = self.requests[-1]
        self.assertEqual(path,"/v1/responses")
        self.assertFalse(request["store"])
        self.assertEqual(json.loads(request["input"])["question"],"printer")
        self.assertIn("using only",request["instructions"])
        self.assertNotIn("fixture-only-no-real-credential",json.dumps(result))

    def test_cache_reused_but_invalidated_for_new_embedding_model_and_content(self):
        self.make_rag()
        calls=len(self.requests)
        self.make_rag()
        self.assertEqual(len(self.requests),calls)
        self.make_rag(embedding_model="another-embedding-model")
        self.assertEqual(len(self.requests),calls+1)
        (self.data/"c.md").write_text("# Cooking\nUpdated kitchen guidance.")
        self.make_rag(embedding_model="another-embedding-model")
        self.assertEqual(len(self.requests),calls+2)

    def test_retrieval_only_skips_generation_and_empty_question_is_rejected(self):
        rag=self.make_rag()
        result=rag.ask("printer",retrieve_only=True)
        self.assertIsNone(result["answer"])
        self.assertFalse(any(p.endswith("/responses") for p,_ in self.requests))
        with self.assertRaises(ValueError):rag.ask(" ")

    def test_missing_key_fails_before_any_network_request(self):
        with patch.dict(os.environ,{"OPENAI_API_KEY":""}):
            with self.assertRaisesRegex(RuntimeError,"OPENAI_API_KEY"):
                OpenAIRAG(self.data,index_dir=self.folder/"other")

if __name__ == "__main__":unittest.main()
