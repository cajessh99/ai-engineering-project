# Follow-up work

Kept here instead of GitHub Issues while nothing goes to GitHub. Every item starts as `needs-triage`: the owner decides when it's ready.

## Remove the leftover test chunks from the live Pinecone index

**Status:** needs-triage
**Added:** 2026-12-09

Besides the six Northwind docs (65 chunks), the live index holds 3 chunks from earlier manual tests: `handbook` (one chunk whose text is `...`, source `unknown`) and `rag_document` (the course's `sample_rag_document.txt`, 2 chunks). They can show up in retrieval and get cited. There's no delete endpoint, so removing them means a delete in the Pinecone console or a one-off SDK call.

## Decide the default retrieval for /ask

**Status:** needs-triage
**Added:** 2026-12-09

`/ask` defaults to dense retrieval; hybrid and rerank are opt-in. On the Northwind set, hybrid + rerank measured best (hit@1 94%, hit@5 100%, MRR@5 0.953; see `docs/chunk-size-comparison.md`). Before making it the default, check how many rerank calls the Pinecone plan allows, and score answers as well as retrieval, since reranking pushed one single-sentence answer down to rank 5.

## Label eval questions with the answering chunk, not just the document

**Status:** needs-triage
**Added:** 2026-12-09

`eval_retrieval.py` counts a hit when any chunk of the expected document is retrieved. Live, "Can I take my work laptop home for personal use?" counted as a hit in every mode, yet `/ask` refused it, because the answer chunk (`doc3_security:8`, "Limited personal use is tolerated…") ranked 8th at best. Chunk labels depend on chunk size, so label the answer sentence (an `expected_text` snippet) and count a hit when a retrieved chunk contains it. Then rerun the dense, hybrid and rerank comparison.

## Check memory on Render

**Status:** needs-triage
**Added:** 2026-12-09

QUESTIONS.md #2 is still open. Hybrid search now holds every chunk in memory as well (68 chunks today, which is small). Look at the `ask-api` memory graph in the Render dashboard after a few hybrid requests.

## Clear the local store before real postings go in

**Status:** needs-triage
**Added:** 2026-12-08

`chroma_db/` holds test data: two made-up postings and the course's Northwind handbook (`doc1_handbook`, 22 chunks). Delete the folder with the server stopped before ingesting real job postings, so they don't mix.

## Done

- **Wire retrieval into POST /ask:** done in 5a7707a (2026-12-08).
- **Test the Pinecone store end to end:** done. Upsert, query and filter were checked on the live index on 2026-12-08. On 2026-12-09 a re-ingest of all six Northwind docs replaced them in place with no duplicates (see `docs/proof-live.md`).
