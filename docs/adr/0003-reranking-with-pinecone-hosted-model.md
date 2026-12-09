# 3. Reranking with Pinecone's hosted model

Date: 2026-12-09
Status: Accepted

## Context

The course's optional extensions include reranking: retrieve the top k, then reorder them
with a rerank model or API. Dense and hybrid retrieval both rank by signals computed
separately for the question and each chunk (vectors, word counts). A cross-encoder reranker
reads the question and the chunk together, so it can tell which chunk actually answers.

The constraints are the same as in ADR 0001:
- Claude does all generation.
- The API runs on Render's free plan (512 MB), so a local cross-encoder (PyTorch plus a
  model of about 500 MB) won't fit.
- Each new provider in the request path is one more key and one more place the data goes.

## Decision

1. **Use Pinecone's hosted `bge-reranker-v2-m3`** through `pc.inference.rerank` in the
   Pinecone SDK the app already uses. There's no new dependency and no new provider: the
   chunk texts already live in Pinecone. The model takes 1,024 tokens per question-and-chunk
   pair (an 800-character chunk is about 200) and up to 100 documents per call. Longer pairs
   are cut at the end (`truncate: END`) rather than rejected.
2. **Rerank a shortlist:** retrieve `max(20, 4k)` candidates by the chosen mode (dense or
   hybrid), rerank them all, and keep the top `k`. That's the same candidate count hybrid
   fusion uses.
3. **Opt-in:** `"rerank": true` on `/ask` and `rerank=true` on `/debug/retrieve`. It
   combines with either retrieval mode.
4. **A rerank failure falls back, it doesn't fail the request** (added 2026-12-09). If the
   key is missing or the rerank call fails (rate limit, quota, outage), the first `k`
   candidates are used in retrieval order, exactly what the request returns without rerank.
   The response says `"rerank": false` and gives the reason in `rerank_error`. Reranking
   improves ranking but isn't needed for a correct answer, so losing it shouldn't cost the
   user the answer.
5. **Only the question and chunk texts go to the reranker,** and logs record only that
   reranking ran. Profile data never reaches retrieval (CLAUDE.md), so it never reaches the
   reranker.

## Consequences

- On the Northwind set at 800/100, reranking raised hit@1 from 82% to 94% and MRR@5 from
  0.882 (dense) and 0.912 (hybrid) to 0.953 ([results](../chunk-size-comparison.md#reranking)).
- It can demote a chunk whose answer is a single sentence among unrelated text. The
  workplace-injury chunk fell from 2nd (hybrid) to 5th. Reranking judges whole chunks, so
  chunk size still matters.
- Every reranked question costs one Pinecone rerank call, billed against the plan's
  inference limits, plus that call's latency.
- The app now needs `PINECONE_API_KEY` for reranking even when `VECTOR_STORE=chroma`.

## Alternatives considered

- **`cohere-rerank-4-fast` (also hosted on Pinecone):** longer context, but billed as a
  partner model. The BGE model's 1,024 tokens already fits these chunks.
- **A local cross-encoder** (`sentence-transformers`, e.g. `ms-marco-MiniLM`): no per-call
  billing, but it would add PyTorch to the image and push the free Render instance past its
  memory.
- **Claude as the reranker** (score each candidate in a prompt): one more Claude call per
  question, slower and costlier than a dedicated model, for no clear gain at this size.
