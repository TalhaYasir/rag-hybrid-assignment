"""Local, reproducible RAG with real neural retrieval and text generation."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, math, re, time
import numpy as np

APPROACH = "hybrid"
ROOT = Path(__file__).resolve().parent
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
GENERATOR = "google/flan-t5-small"

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def load_chunks(folder):
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ")
        body = " ".join(text.splitlines()[1:]).split()
        for start in range(0, len(body), 75):
            segment = body[start:start + 95]
            if not segment: continue
            chunks.append({"id": f"{path.name}:{start}", "source": path.name,
                           "title": title, "text": " ".join(segment), "start_word": start})
            if start + 95 >= len(body): break
    if not chunks: raise ValueError("No Markdown documents found")
    return chunks

def fingerprint(chunks):
    return hashlib.sha256(json.dumps([EMBEDDER, chunks], sort_keys=True).encode()).hexdigest()

def rrf(rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1): scores[int(idx)] += 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i)), dict(scores)

def bm25(query, chunks, k1=1.5, b=0.75):
    documents = [words(c["title"] + " " + c["text"]) for c in chunks]
    n, avg = len(documents), sum(map(len, documents)) / len(documents)
    frequencies = [Counter(d) for d in documents]
    scores = np.zeros(n)
    for term in set(words(query)):
        df = sum(term in f for f in frequencies)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, f in enumerate(frequencies):
            tf = f[term]
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(documents[i]) / avg))
    return scores

class RAG:
    def __init__(self, data=ROOT / "data", rebuild=False):
        from sentence_transformers import SentenceTransformer
        self.chunks = load_chunks(data)
        self.encoder = SentenceTransformer(EMBEDDER, device="cpu")
        cache = ROOT / "index"
        cache.mkdir(exist_ok=True)
        meta, vec = cache / "metadata.json", cache / "embeddings.npy"
        signature = fingerprint(self.chunks)
        valid = meta.exists() and vec.exists() and not rebuild
        if valid:
            saved = json.loads(meta.read_text())
            valid = saved.get("fingerprint") == signature
        if valid:
            self.vectors = np.load(vec, allow_pickle=False)
            if self.vectors.shape != (len(self.chunks), 384): valid = False
        if not valid:
            self.vectors = self.encoder.encode(
                [c["title"] + ". " + c["text"] for c in self.chunks],
                normalize_embeddings=True, show_progress_bar=False)
            np.save(vec, self.vectors)
            meta.write_text(json.dumps({"fingerprint": signature, "model": EMBEDDER,
                "chunks": self.chunks}, indent=2), encoding="utf-8")
        self.generator = None

    def retrieve(self, query, top_k=3):
        if not query.strip(): raise ValueError("The question cannot be empty")
        if top_k < 1: raise ValueError("top_k must be positive")
        q = self.encoder.encode([query], normalize_embeddings=True)[0]
        similarities = self.vectors @ q
        dense = np.argsort(-similarities, kind="stable")[:10]
        details = {"dense_ranking": [self.chunks[i]["id"] for i in dense]}
        if APPROACH == "hybrid":
            lexical = bm25(query, self.chunks)
            sparse = [i for i in np.argsort(-lexical, kind="stable")[:10] if lexical[i] > 0]
            ranking, fused = rrf([dense, sparse])
            details["bm25_ranking"] = [self.chunks[i]["id"] for i in sparse]
            details["fusion"] = "reciprocal rank fusion, k=60"
        else:
            ranking, fused = dense, {}
        selected, seen = [], set()
        for i in ranking:
            c = self.chunks[i]
            if c["source"] in seen: continue
            seen.add(c["source"])
            selected.append(dict(c, cosine=float(similarities[i]), rrf=fused.get(int(i))))
            if len(selected) == top_k: break
        return selected, details

    def ask(self, query, retrieve_only=False):
        started = time.perf_counter()
        evidence, trace = self.retrieve(query)
        # Scores are a heuristic, not a calibrated guarantee of answerability.
        if max(c["cosine"] for c in evidence) < 0.20:
            answer, prompt = "The supplied documents do not provide enough information.", ""
        else:
            # Keep source labels in the JSON metadata, out of the model's answer text.
            context = "\n\n".join(c["text"] for c in evidence)
            prefix = "Answer the question using only the context. If the answer is missing, say I do not know.\n\nContext: "
            suffix = f"\n\nQuestion: {query}\nAnswer:"
            prompt = prefix + context + suffix
            if retrieve_only:
                answer = None
            else:
                if self.generator is None:
                    from transformers import pipeline
                    self.generator = pipeline("text2text-generation", model=GENERATOR,
                                              tokenizer=GENERATOR, device=-1)
                tokenizer = self.generator.tokenizer
                budget = 512 - len(tokenizer.encode(prefix + suffix)) - 4
                if budget < 1: raise ValueError("Question is too long for the generator")
                context_tokens = tokenizer.encode(context, add_special_tokens=False)
                context = tokenizer.decode(context_tokens[:budget], skip_special_tokens=True)
                prompt = prefix + context + suffix
                answer = self.generator(prompt, max_new_tokens=100, do_sample=False,
                                        truncation=True)[0]["generated_text"].strip()
        return {"approach": APPROACH, "question": query, "answer": answer,
                "generator": GENERATOR, "embedding_model": EMBEDDER,
                "sources": evidence, "retrieval_trace": trace, "prompt": prompt,
                "seconds": round(time.perf_counter()-started, 3)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question", nargs="?")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--retrieve-only", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not args.evaluate and not args.question: p.error("provide a question or --evaluate")
    rag = RAG(args.data, args.rebuild)
    if args.evaluate:
        cases = json.loads((ROOT / "evaluation_questions.json").read_text())
        results = []
        for case in cases:
            result = rag.ask(case["question"], args.retrieve_only)
            result["expected_source"] = case["source"]
            result["expected_answer"] = case["answer"]
            result["source_hit_at_3"] = case["source"] in [s["source"] for s in result["sources"]]
            result["answer_contains_expected"] = (
                case["answer"].lower() in (result["answer"] or "").lower())
            results.append(result)
        output = {"results": results, "source_recall_at_3": sum(r["source_hit_at_3"] for r in results)/len(results),
                  "answer_substring_accuracy": sum(r["answer_contains_expected"] for r in results)/len(results),
                  "note": "Small authored test set; substring accuracy is not a faithfulness metric."}
    else:
        output = rag.ask(args.question, args.retrieve_only)
    text = json.dumps(output, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")

if __name__ == "__main__": main()
