# 1. Embeddings and vector store for /ingest

Date: 2026-12-08
Status: Accepted

## Context

Session 2 of the course adds retrieval (RAG) to the Week 1 `/ask` service. The assignment
asks for `POST /ingest` to chunk text with `RecursiveCharacterTextSplitter`, embed every
chunk with OpenAI `text-embedding-3-small` and upsert it into a vector store, with Pinecone
named as the store.

Claude does all generation in this project, and Anthropic has no embeddings API. The API
runs on Render's free plan, whose disk is wiped on every redeploy and restart.

## Decision

1. **OpenAI `text-embedding-3-small` embeds every chunk and every query, in every store.**
   OpenAI is used for embeddings only, never for generation.
2. **The embedding model is a constant in `vector_store.py`, not a `.env` setting.**
   Vectors from two models can't be compared, so a change means a new index and
   ingesting everything again. It should take a code change, not a typo in `.env`.
3. **`VECTOR_STORE` picks the store:** `pinecone` on Render, so data survives redeploys,
   or `chroma` on local disk (the default), for working without a Pinecone account.
   Both share one embedder and one splitter.
4. **The app never creates the Pinecone index.** Create it once in the Pinecone console
   with dimension 1536 and metric cosine. `/health/vector-store` checks the dimension.
5. **Re-ingesting a `document_id` replaces it:** delete its chunks by a `document_id`
   metadata filter, then upsert. Embedding happens before the delete, so an OpenAI
   failure leaves the old version in place.

## Alternatives rejected

- **Local `all-MiniLM-L6-v2` embeddings (Chroma's built-in ONNX model).** These were the
  first version: no key, no cost per call, and text never left the server. Dropped
  because the assignment requires `text-embedding-3-small` for every chunk.
- **Chroma on Render.** The free plan's disk is wiped on every redeploy and restart, so
  ingested postings would vanish. A paid Render disk would fix that; Pinecone does it
  without changing the plan.
- **Creating the Pinecone index from code.** Pinecone SDK 10.x's create API is
  schema-based, and its own docs say `upsert` serves indexes created the classic
  dimension/metric way. Whether a schema-created index works with `upsert` was not
  verified, so creation stays a one-time manual step.
- **Finding a document's old chunks by ID prefix** (`index.list(prefix="<id>:")`).
  Pinecone only accepts ASCII prefixes, and a document ID might not be ASCII. The
  metadata filter has no such limit.

## Consequences

- `/ingest` always needs `OPENAI_API_KEY`, even with Chroma. Ingested text goes to OpenAI,
  so `CLAUDE.md` limits ingestion to job postings, never the profile or salary floor.
- Pinecone's vector counts lag writes by a few seconds, so a count read straight after an
  ingest can leave out its chunks.
- With `text-embedding-3-small`, relevant chunks often score only 0.3–0.6 cosine
  similarity. In a test on a sample handbook, a correct top match scored 0.37. A fixed
  similarity cutoff would drop correct answers; compare scores with each other instead.
