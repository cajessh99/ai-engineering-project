"""Tests for reranking (rerank.py) and rerank=true on /debug/retrieve.

A fake stands in for Pinecone's inference API, and Chroma runs in memory with
the fake embedder from test_ingest, so these run offline. Postings are made up.
"""

from types import SimpleNamespace

import pinecone
import pytest
from fastapi.testclient import TestClient

import main
import rerank
from rerank import PineconeReranker
from test_ingest import no_claude, store  # noqa: F401  (fixtures)
from vector_store import SearchHit, VectorStoreConfigError, VectorStoreError

client = TestClient(main.app)


def hit(document_id, text):
    return SearchHit(document_id, 0, text, {"source": f"{document_id}.txt"}, 0.5)


def keyword_scorer(query, texts):
    """Scores a text by how many of the query's words it contains."""
    words = set(query.lower().split())
    return [float(len(words & set(t.lower().split()))) for t in texts]


# rerank()


def test_rerank_orders_by_score_keeps_k_and_records_scores():
    hits = [hit("a", "night shift"), hit("b", "remote ai pm"), hit("c", "remote pm")]

    top = rerank.rerank(hits, "remote ai pm", 2, keyword_scorer)

    assert [h.document_id for h in top] == ["b", "c"]
    assert [h.rerank_score for h in top] == [3.0, 2.0]
    assert top[0].similarity == 0.5  # the retrieval scores stay


def test_rerank_ties_keep_retrieval_order():
    hits = [hit("a", "x"), hit("b", "y"), hit("c", "z")]
    assert [h.document_id for h in rerank.rerank(hits, "q", 3, lambda q, t: [1.0] * len(t))] == ["a", "b", "c"]


def test_rerank_of_nothing_calls_no_model():
    def boom(query, texts):
        raise AssertionError("no texts, no call")

    assert rerank.rerank([], "q", 5, boom) == []


def test_rerank_scores_at_most_the_model_limit():
    seen = []
    hits = [hit(f"d{i}", "text") for i in range(rerank.MAX_RERANK_DOCUMENTS + 5)]
    rerank.rerank(hits, "q", 5, lambda q, texts: seen.append(len(texts)) or [0.0] * len(texts))
    assert seen == [rerank.MAX_RERANK_DOCUMENTS]


# PineconeReranker


class FakeInference:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        scores = keyword_scorer(kwargs["query"], kwargs["documents"])
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return SimpleNamespace(data=[SimpleNamespace(index=i, score=scores[i]) for i in ranked])


def test_pinecone_reranker_returns_scores_in_input_order():
    inference = FakeInference()

    scores = PineconeReranker(inference)("remote pm", ["night shift", "remote pm role", "pm"])

    assert scores == [0.0, 2.0, 1.0]
    call = inference.calls[0]
    assert call["model"] == "bge-reranker-v2-m3"
    assert call["return_documents"] is False
    assert call["parameters"] == {"truncate": "END"}


@pytest.mark.parametrize(
    "error, expected",
    [
        (pinecone.UnauthorizedError("bad key"), VectorStoreConfigError),
        (pinecone.NotFoundError("no model"), VectorStoreConfigError),
        (pinecone.PineconeError("boom"), VectorStoreError),
    ],
)
def test_pinecone_reranker_turns_sdk_errors_into_safe_errors(error, expected):
    with pytest.raises(expected) as info:
        PineconeReranker(FakeInference(error))("q", ["t"])
    assert "boom" not in str(info.value) and "bad key" not in str(info.value)


def test_get_reranker_needs_a_pinecone_key(monkeypatch):
    rerank.get_reranker.cache_clear()
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(VectorStoreConfigError, match="PINECONE_API_KEY"):
        rerank.get_reranker()


# /debug/retrieve?rerank=true


@pytest.fixture
def fake_reranker(monkeypatch):
    monkeypatch.setattr(rerank, "get_reranker", lambda: keyword_scorer)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_debug_retrieve_reranks_candidates(store, no_claude, fake_reranker, mode):
    main.get_keyword_cache.cache_clear()
    for i in range(6):
        store.add_document(f"filler-{i}", f"Warehouse role number {i} on the night shift", {"source": f"f{i}.txt"})
    store.add_document("acme", "Remote AI product manager", {"source": "acme.txt"})

    r = client.get("/debug/retrieve", params={"q": "remote ai product manager", "k": 2, "mode": mode, "rerank": "true"})

    assert r.status_code == 200
    body = r.json()
    assert body["rerank"] is True and body["rerank_model"] == "bge-reranker-v2-m3"
    assert body["retrieval"] == mode
    assert len(body["chunks"]) == 2
    assert body["chunks"][0]["document_id"] == "acme"
    assert body["chunks"][0]["rerank_score"] == 4.0


def test_debug_retrieve_falls_back_to_retrieval_order_when_rerank_fails(store, no_claude, monkeypatch):
    def failing(query, texts):
        raise VectorStoreError("The Pinecone rerank request failed (ServiceException).")

    monkeypatch.setattr(rerank, "get_reranker", lambda: failing)
    texts = [
        "AI product manager remote role",
        "Product manager role",
        "Manager of the warehouse",
        "Forklift operator night shift",
        "Compliance analyst",
    ]
    for i, text in enumerate(texts):
        store.add_document(f"p{i}", text, {"source": f"p{i}.txt"})
    plain = client.get("/debug/retrieve", params={"q": "AI product manager remote", "k": 2}).json()

    r = client.get("/debug/retrieve", params={"q": "AI product manager remote", "k": 2, "rerank": "true"})

    assert r.status_code == 200
    body = r.json()
    assert body["rerank"] is False and body["rerank_model"] is None
    assert body["rerank_error"] == "The Pinecone rerank request failed (ServiceException)."
    assert [c["document_id"] for c in body["chunks"]] == [c["document_id"] for c in plain["chunks"]]
    assert all(c["rerank_score"] is None for c in body["chunks"])


def test_hybrid_rerank_fallback_matches_hybrid_without_rerank(store, no_claude, monkeypatch):
    main.get_keyword_cache.cache_clear()

    def failing(query, texts):
        raise VectorStoreError("The Pinecone rerank request failed (ServiceException).")

    monkeypatch.setattr(rerank, "get_reranker", lambda: failing)
    for i in range(30):
        store.add_document(f"d{i}", f"posting {i} " + ("remote product manager " * (i % 4)) + f"word{i}", {"source": f"d{i}.txt"})
    params = {"q": "remote product manager", "mode": "hybrid"}

    plain = client.get("/debug/retrieve", params=params).json()
    fallback = client.get("/debug/retrieve", params={**params, "rerank": "true"}).json()

    assert fallback["rerank_error"]
    ids = lambda body: [(c["document_id"], c["chunk_index"]) for c in body["chunks"]]  # noqa: E731
    assert ids(fallback) == ids(plain)
