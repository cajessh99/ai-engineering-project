"""Reranking: retrieve generously, then reorder with a cross-encoder and keep the best k.

Embedding search scores the question and each chunk separately, then compares
the two vectors. A reranker reads the question and a chunk together, so it can
judge whether the chunk actually answers the question, at the cost of one model
call per search. The usual pattern, used here: retrieve `hybrid.candidates(k)`
chunks (20 for k=5) by dense or hybrid search, rerank them, keep the top `k`.

The model is Pinecone's hosted `bge-reranker-v2-m3` (BAAI), called through the
Pinecone SDK the app already uses, so it needs PINECONE_API_KEY even when the
vector store is Chroma. Only the question and the chunk texts are sent, the
same data the Pinecone store already holds. Profile data never reaches retrieval
(see CLAUDE.md), so it never reaches the reranker either.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache

from vector_store import SearchHit, VectorStoreConfigError, VectorStoreError

RERANK_MODEL = "bge-reranker-v2-m3"
# The model's limits: 100 documents per request and 1024 tokens per question +
# chunk pair. An 800-character chunk is about 200 tokens; longer ones are cut
# at the end rather than rejected.
MAX_RERANK_DOCUMENTS = 100
RERANK_PARAMETERS = {"truncate": "END"}

# Scores each text's relevance to the query: one score per text, in input order.
Scorer = Callable[[str, list[str]], list[float]]


@contextmanager
def rerank_errors() -> Iterator[None]:
    """Turn Pinecone SDK errors from a rerank call into VectorStoreErrors with safe messages."""
    import pinecone

    try:
        yield
    except pinecone.UnauthorizedError as e:
        raise VectorStoreConfigError("Pinecone rejected the API key. Check PINECONE_API_KEY.") from e
    except (pinecone.NotFoundError, pinecone.ForbiddenError) as e:
        raise VectorStoreConfigError(
            f"The Pinecone project can't use the rerank model {RERANK_MODEL} ({type(e).__name__})."
        ) from e
    except pinecone.PineconeError as e:
        raise VectorStoreError(f"The Pinecone rerank request failed ({type(e).__name__}).") from e


class PineconeReranker:
    """Scores texts against a query with a Pinecone-hosted rerank model."""

    def __init__(self, inference, model: str = RERANK_MODEL):
        self.inference = inference
        self.model = model

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with rerank_errors():
            result = self.inference.rerank(
                model=self.model,
                query=query,
                documents=texts,
                return_documents=False,
                parameters=RERANK_PARAMETERS,
            )
        scores = [0.0] * len(texts)
        for ranked in result.data:
            scores[ranked.index] = ranked.score
        return scores


@cache
def get_reranker() -> PineconeReranker:
    """The app's reranker. A missing key isn't cached, so setting it and retrying works."""
    from pinecone import Pinecone

    api_key = (os.getenv("PINECONE_API_KEY") or "").strip()
    if not api_key:
        raise VectorStoreConfigError("Reranking uses Pinecone's hosted reranker, but PINECONE_API_KEY is not set.")
    return PineconeReranker(Pinecone(api_key=api_key).inference)


def rerank(hits: list[SearchHit], query: str, k: int, score: Scorer) -> list[SearchHit]:
    """The `k` hits the scorer rates most relevant to `query`, best first, each with its `rerank_score`.

    Only the first MAX_RERANK_DOCUMENTS hits are scored. Ties keep the
    retrieval order.
    """
    candidates = hits[:MAX_RERANK_DOCUMENTS]
    if not candidates:
        return []
    scores = score(query, [hit.text for hit in candidates])
    for hit, value in zip(candidates, scores):
        hit.rerank_score = round(float(value), 6)
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in order[:k]]
