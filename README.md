# Hybrid retrieval-augmented generation

Hybrid RAG searches two indexes: MiniLM dense embeddings and BM25 word statistics. Reciprocal Rank Fusion (RRF, k=60) combines the top ten results from each path before FLAN-T5 generation. Exact terms and semantic matches can therefore affect the final evidence order.

## Document collection

`data/` contains twelve short, original, fictional Northbridge College helpdesk documents. Policies are invented for this coursework and are not advice about a real college. The collection covers borrowing, printing, passwords, software, storage and support. It is included under the repository MIT license. No personal documents or credentials are needed.

## Architecture

```text
Markdown -> whitespace cleaning -> 95-word chunks / 20-word overlap
         -> MiniLM embeddings -> persistent NumPy vector index
Question -> dense search + BM25 -> RRF
         -> three distinct-source passages -> grounded prompt
         -> local FLAN-T5-small -> answer + separate evidence list
```

The index is saved under `index/` as `embeddings.npy` and `metadata.json`. A fingerprint of the document content and embedding model automatically invalidates stale caches. The same processing is used for questions and documents. Scores, passage identifiers, evidence text and the exact prompt are returned in JSON so every stage can be inspected. All generation runs locally; the initial model download needs internet access. No API key is required.

## Setup (Python 3.10-3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On macOS/Linux use `source .venv/bin/activate` and install the appropriate PyTorch wheel. Dependencies are NumPy, CPU PyTorch, Transformers, Sentence Transformers, and SentencePiece. Allow roughly 1 GB of disk space plus Python libraries. Models are downloaded from Hugging Face on first use and then cached. Check the model cards for their respective licenses: [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [FLAN-T5](https://huggingface.co/google/flan-t5-small).

## Run

```powershell
python rag.py "How long is a password recovery link valid?" --output examples/answer.json
python rag.py "Where is Power BI Desktop available?" --retrieve-only
python rag.py --evaluate --output examples/evaluation.json
python rag.py "How much does colour printing cost per page?" --rebuild
```

Use `--data path/to/folder` for another Markdown collection. An empty folder or question is rejected. `--retrieve-only` skips text generation and leaves `answer` null when evidence passes the score threshold. The normal command performs real neural text generation; it does not return a hard-coded answer or an extractive fallback.

## Evaluation and limitations

Six held-out questions are stored in `evaluation_questions.json`; they are never inserted into the prompt. `--evaluate` reports source recall at three and a simple expected-answer substring check. Inspect the generated text and retrieved passages as well: substring checks do not measure factual faithfulness. `examples/evaluation.json` contains the actual recorded run, including model names, prompts and elapsed times. These six examples do not establish general accuracy.

FLAN-T5-small is a compact teaching model: it can omit details or produce unsupported statements. The 0.20 cosine refusal threshold is a heuristic and cannot guarantee that an unrelated question will be rejected. Context is token-limited by the generator, so later passages may be truncated. Sources in the JSON are retrieved evidence, not proof that the model used every passage; inline citations are not fabricated. The code assumes trusted local documents and does not implement production prompt-injection defenses, access controls or a scalable vector database. Replacing the generator with a stronger model and evaluating answer support are sensible next steps.

## Approach comparison

Both coursework repositories use the same corpus, chunker, embeddings, generator and questions. The controlled difference is retrieval: dense-only versus dense plus BM25 with rank fusion. Hybrid search adds sparse indexing and can help exact phrase queries, but improvement is not guaranteed. This makes the two retrieval architectures directly comparable.

Author: Talha Yasir

## Recorded verification

The [successful CPU evaluation run](https://github.com/TalhaYasir/rag-hybrid-assignment/actions/runs/46649462422) tested commit `72f03c27df1fd026b0ad66053dab71679b364e74`. Expected sources appeared in the top three for 6/6 questions; the literal expected-answer substring check passed for 4/6. Full inputs, evidence, prompts and generated answers are included under `examples/`. Model weights and cached indexes are intentionally excluded from Git.

The password answer is `30 minutes`, while the literal expected string is `thirty minutes`; that valid numeric equivalent is counted as a substring failure. The colour-printing answer gives `twenty` and omits the unit `credits`, so that literal check also fails. These examples demonstrate both retrieval and actual generation, while illustrating the limits of this small generator and simple automated metric. Verification metadata identifies the tested code; the later results-only commit skips CI to avoid a redundant model run.

## OpenAI API option

`rag_openai.py` adds OpenAI embeddings and generation while retaining this repository's retrieval method. The dense repository uses cosine search; the hybrid repository combines dense search with BM25 and Reciprocal Rank Fusion. The original local-model command `rag.py` and its recorded results remain available.

```text
Documents -> chunks -> text-embedding-3-small -> separate OpenAI vector cache
Question -> OpenAI embedding -> dense search (plus BM25/RRF in hybrid)
         -> three source passages -> Responses API / gpt-4.1-mini -> answer
```

Install the lightweight OpenAI dependencies in a Python virtual environment:

```powershell
python -m pip install -r requirements-openai.txt
```

Configure `OPENAI_API_KEY` securely in your terminal environment before running. Never paste a real key into source code, commands saved in a repository, or example outputs. The SDK reads this variable automatically. The existing `.gitignore` excludes `.env`, but this program does not load `.env` files. No API credential is included here.

```powershell
python rag_openai.py "How much does colour printing cost per page?" --output examples/openai_answer.json
python rag_openai.py --evaluate --output examples/openai_evaluation.json
python rag_openai.py "Where is Power BI Desktop available?" --retrieve-only
python -m unittest test_openai_option.py -v
```

Both embedding requests and generation requests use the OpenAI API and may incur charges. Retrieval-only still calls the embeddings API for the question. The API receives the document chunks for indexing and the selected passages/question for generation. Generation requests set `store=False`; this does not mean that no data leaves your machine. Indexes are kept in `index/openai/`, separate from MiniLM, with a fingerprint covering document content and the embedding model. Changing the embedding model rebuilds the cache. Use `--rebuild` to force reindexing. `--model` can select another Responses-compatible generation model; the configured request parameters must be supported by the selected model.

**Verification status:** No live OpenAI API call was made for this submission, at the user's request. The tests use the actual OpenAI Python SDK with an offline HTTP mock. They verify response parsing, dense versus hybrid selection, cache invalidation, missing-key behaviour and retrieval-only behaviour. Fixture answers are test data, never reported as model-generated evaluation results. `examples/evaluation.json` still contains the earlier real MiniLM/FLAN-T5 CPU run. Run the OpenAI evaluation command after configuring your own key to obtain separate live results.

This option uses the generator to judge whether evidence answers the question; it does not reuse the local model's uncalibrated cosine refusal threshold. Retrieved sources are returned separately and do not guarantee answer faithfulness. The supplied corpus is fictional coursework material.

Official references: [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create), [embeddings guide](https://developers.openai.com/api/docs/guides/embeddings), [GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini), [text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small).
