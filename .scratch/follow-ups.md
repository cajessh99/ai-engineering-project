# Follow-up work

Kept here instead of GitHub Issues while nothing goes to GitHub. Every item starts as `needs-triage`: the owner decides when it's ready.

## Wire retrieval into POST /ask

**Status:** needs-triage
**Added:** 2026-12-08

The agreed next step after checking retrieval with `GET /debug/retrieve`. `/ask` should search the vector store for the question and add the matching chunks to the prompt sent to Claude. `vector_store.get_store().search(question, k)` already returns them with `document_id`, `chunk_index`, `source` and similarity. Decisions are in `docs/adr/0001-embeddings-and-vector-store.md`; QUESTIONS.md #3 asks whether to build a golden set first.

## Test the Pinecone store end to end

**Status:** needs-triage
**Added:** 2026-12-08

Only the error path has met real Pinecone (a fake key, correctly rejected). No real upsert, query or re-ingest has run against an index. Steps: create an index (dimension 1536, metric cosine), set `VECTOR_STORE=pinecone`, `PINECONE_API_KEY` and `PINECONE_INDEX_NAME` in `.env`, then check `/health/vector-store`, ingest a made-up posting twice, and query it with `/debug/retrieve`.

## Clear the local store before real postings go in

**Status:** needs-triage
**Added:** 2026-12-08

`chroma_db/` holds test data: two made-up postings and the course's Northwind handbook (`doc1_handbook`, 22 chunks). Delete the folder with the server stopped before ingesting real job postings, so they don't mix.
