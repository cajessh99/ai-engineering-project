# Follow-up work

Kept here instead of GitHub Issues while nothing goes to GitHub. Every item starts as `needs-triage`: the owner decides when it's ready.

## Remove the leftover test chunks from the live Pinecone index

**Status:** needs-triage
**Added:** 2026-12-09

Besides the six Northwind docs (65 chunks), the live index holds 3 chunks from earlier manual tests: `handbook` (one chunk whose text is `...`, source `unknown`) and `rag_document` (the course's `sample_rag_document.txt`, 2 chunks). They can show up in retrieval and get cited. There's no delete endpoint, so removing them means a delete in the Pinecone console or a one-off SDK call.

## Clear the local store before real postings go in

**Status:** needs-triage
**Added:** 2026-12-08

`chroma_db/` holds test data: two made-up postings and the course's Northwind handbook (`doc1_handbook`, 22 chunks). Delete the folder with the server stopped before ingesting real job postings, so they don't mix.

## Done

- **Wire retrieval into POST /ask:** done in 5a7707a (2026-12-08).
- **Test the Pinecone store end to end:** done. Upsert, query and filter were checked on the live index on 2026-12-08. On 2026-12-09 a re-ingest of all six Northwind docs replaced them in place with no duplicates (see `docs/proof-live.md`).
