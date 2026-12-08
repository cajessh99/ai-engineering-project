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
4. **The app never creates the Pinecone index.** Create it once with the SDK (the command
   is in the README), with a schema holding one dense vector field of dimension 1536,
   metric cosine. When the store opens, it reads the schema, finds that field by type
   and rejects any other shape. `/health/vector-store` reports the reason.
5. **Re-ingesting a `document_id` replaces it:** upsert the new chunks (same IDs
   overwrite), then delete that document's chunks with a `chunk_index` past the new
   count. Embedding happens before any write, so an OpenAI failure leaves the old
   version in place.
6. **Pinecone reads and writes go through the documents API** (`index.documents`),
   amended 2026-12-08. See below.

## Amendment, 2026-12-08: Pinecone documents API

The first real Pinecone test failed every write. Pinecone now creates every index with a
document schema, from the console and from the SDK's `create_index(dimension=...)` alike,
and such an index rejects the classic `upsert` and `delete` calls. The console's
`text-embedding-3-small` preset is worse still: it makes an index that embeds text itself
(an `embed` string field) and has no vector field for the app to write to.

So the store now:

- **Uses the documents API** from SDK 10.3: `batch_upsert`, `delete` by filter, and
  `search` with a dense vector query. Each chunk is one document: `_id`, the vector, and
  `document_id`, `chunk_index`, `source`, `text` plus the caller's metadata as fields.
- **Upserts before it deletes.** Pinecone applies writes asynchronously, so a delete sent
  just before an upsert of the same IDs could land after it and wipe the new chunks.
- **Hashes non-ASCII document IDs** into the `_id`, which must be ASCII. The real
  `document_id` is still stored as a field.
- **Checks the schema when it opens,** so an index it can't write to fails
  `/health/vector-store` instead of passing it and failing every `/ingest`.

Letting Pinecone embed the text (the preset's index) was rejected: Chroma and Pinecone
would embed differently, and Pinecone would no longer use the app's own OpenAI embedding
step.

## Alternatives rejected

- **Local `all-MiniLM-L6-v2` embeddings (Chroma's built-in ONNX model).** These were the
  first version: no key, no cost per call, and text never left the server. Dropped
  because the assignment requires `text-embedding-3-small` for every chunk.
- **Chroma on Render.** The free plan's disk is wiped on every redeploy and restart, so
  ingested postings would vanish. A paid Render disk would fix that; Pinecone does it
  without changing the plan.
- **Creating the Pinecone index from app code.** Creation stays a one-time step outside
  the app, now run with the SDK rather than the console (see the amendment).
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
