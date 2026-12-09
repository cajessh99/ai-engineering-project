# Open questions

Questions this project hasn't settled. Each one lists the options and a recommended default, to use until someone decides.

## 1. Should `/ingest` and `/debug/retrieve` require a key on Render?

Neither endpoint has any login. Anyone with the Render URL can write to the vector store, read stored chunks, and run up OpenAI embedding costs (small per call, but unbounded).

- **Option A:** a shared-secret header (for example `X-API-Key`, checked against a value in `.env`) on `/ingest` and `/debug/*`.
- **Option B:** an env flag that turns `/debug/*` off in production, leaving `/ingest` open.
- **Option C:** leave both open while it's a course assignment with public sample data.

**Recommended default:** C for the course. Before the capstone pipeline ingests real postings, add A to `/ingest` and B to `/debug/*`.

## 2. Will `ask-api` fit in Render's free plan memory (512 MB)?

`requirements.txt` installs `chromadb` (and `onnxruntime` with it) even when Render uses Pinecone. The code imports Chroma only when `VECTOR_STORE=chroma`, but this has never been deployed, so memory use is unmeasured.

- **Option A:** keep one `requirements.txt` and check memory after the first deploy.
- **Option B:** move `chromadb` to a local-only requirements file so Render never installs it.

**Recommended default:** A. Deploy, look at memory in the Render dashboard, and split the requirements only if it's tight.

## 3. How should answers be evaluated, now that retrieval is measured?

**Settled on 2026-12-09:** retrieval is measured. `eval_retrieval.py` scores hit rate@k and MRR across chunk sizes and retrieval modes (dense, hybrid, either with rerank), using the course's 17 Northwind questions (made-up company data). The results are in `docs/chunk-size-comparison.md`. Storing `chunk_size` and `chunk_overlap` in chunk metadata (the old option B) wasn't needed, because the eval builds a throwaway index for each setting.

**Still open, for two reasons:**
- **Hit rate was counted per document, not per chunk.** Fixed by option A below: answer-level scores are in `docs/chunk-size-comparison.md`. They confirm the gap. "Can I take my work laptop home for personal use?" counts as a hit at the document level in every mode, but its answer chunk is never in the top 5 at 800/100, and `/ask` refuses it live.
- **Retrieval scores don't measure answers.** 300/50 chunks retrieve best, but the course found small chunks gave less complete answers. Hybrid + rerank retrieves best, but it refused the workplace-injury question once in 8 live runs.

- **Option A (done 2026-12-09):** label each question with its answer sentence (`expected_text`), and count a hit when a retrieved chunk contains it. This is cheap and needs no Claude calls.
- **Option B:** add answer scoring as well: run `/ask` several times per question and record refused / answered / cited-the-right-chunk, or grade answers against a golden set as the course's `northwind-rag` does.
- **Option C:** wait until the capstone fit check exists and evaluate that instead.

**Recommended default:** B next (A is done), before changing the default retrieval mode or the chunk size. Keep the questions made-up or course sample data, per `CLAUDE.md`.
