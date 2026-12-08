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

## 3. Should the evaluation approach from the course's `northwind-rag` exercise come over?

The course exercise (`AI-Internship/.../northwind-rag`) measures retrieval with a question set, hit rate and MRR, and checks the answers with a golden set. Its key finding: the chunk size with the best retrieval scores (300/50) gave worse answers than 800/120. This project has no retrieval measurement yet, and `PROJECT.md` promises measured quality.

- **Option A:** build a small golden set of made-up job postings and questions, with hit rate and MRR, before tuning `/ask`.
- **Option B:** also store `chunk_size` and `chunk_overlap` in each chunk's metadata, as `northwind-rag` does, to spot data ingested under old settings.
- **Option C:** wait until the capstone fit check exists and evaluate that instead.

**Recommended default:** A before wiring retrieval into `/ask`, with B added at the same time since it's a small change. Keep the golden set made-up, per `CLAUDE.md`.
