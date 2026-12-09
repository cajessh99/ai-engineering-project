# 2. Hybrid search with an in-app BM25 index

Date: 2026-12-09
Status: Accepted

## Context

The course's optional extensions include hybrid search: combine BM25 or keyword search with
embeddings. The chunk size comparison ([docs/chunk-size-comparison.md](../chunk-size-comparison.md))
showed what dense retrieval misses at the live setting (800/100). "What is the procedure for
reporting a workplace injury?" never retrieved the product doc's one-sentence answer
("People injuries follow site emergency procedures first..."), because the rest of that
chunk is about robots.

Pinecone can score BM25 itself (`TextQuery`), but only on a string field the index schema
declares with `full_text_search`. The live index's schema has a single dense vector field,
and a schema-based index's schema can't be changed after it's created. A keyword clause
also can't share one search with a dense vector clause, so even native hybrid search takes
two searches merged in the app.

## Decision

1. **BM25 runs in the app** (`hybrid.py`), over every chunk read from the store: Chroma's
   `get`, Pinecone's paginated filtered `fetch` (`all_chunks()` in both stores). There's no
   new dependency: the scoring is about 30 lines of standard Okapi BM25 (k1 1.5, b 0.75,
   Lucene's IDF).
2. **Reciprocal rank fusion (k = 60) merges the rankings.** Each list contributes
   `max(20, 4k)` candidates. RRF uses ranks only, so BM25 scores and cosine similarities
   don't need a common scale or a tuned weight.
3. **The keyword index is cached** and rebuilt on first use, after every `/ingest` in this
   process, and when it's more than 60 seconds old. The age limit covers Pinecone's delayed
   writes and writes from another process.
4. **Tokenizing is deliberately light:** lowercase, word characters plus `-` and `'` (so
   `WB-9` and `POL-207` stay whole), a short stopword list and plural folding. No stemming
   library.
5. **Hybrid is opt-in for now** (`"retrieval": "hybrid"` on `/ask`, `mode=hybrid` on
   `/debug/retrieve`). Dense stays the default until hybrid has been checked live on Render.

## Consequences

- Hybrid works on the current Pinecone index and on Chroma, so `eval_retrieval.py` can
  score it offline against dense. On the Northwind set it matched or beat dense at every
  chunk size and k, and fixed every dense miss.
- The whole corpus is held in memory and read once a minute while hybrid is in use. That's
  fine for hundreds or a few thousand chunks, like this project's postings and the Northwind
  docs (68 chunks), but it doesn't scale to a large corpus.
- A hybrid result that only BM25 found has no cosine similarity, so `similarity` can be
  `null` in `/debug/retrieve`.

## Alternatives considered

- **Native Pinecone BM25:** a new index whose `text` field is declared with
  `full_text_search`, then re-ingest and switch `PINECONE_INDEX_NAME` on Render. It scales
  better and keeps nothing in app memory. It's the path to take if the corpus outgrows the
  in-app index, but it needs a migration, and Chroma (local and eval) would still need its
  own keyword search.
- **`rank-bm25` package:** the same algorithm, plus a dependency and numpy arrays. That's
  not worth it for this corpus size.
- **Sparse vectors (e.g. SPLADE or Pinecone's sparse models):** better keyword matching on
  paraphrases, but it means another model, a sparse index and another provider in the
  request path.
