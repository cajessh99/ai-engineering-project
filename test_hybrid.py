"""Tests for hybrid retrieval (hybrid.py) and its use in /debug/retrieve, /ask and /ingest.

Chroma runs in memory with the fake bag-of-words embedder from test_ingest, and
a fake stands in for Claude, so these run offline. Postings are made up.
"""

import pytest
from fastapi.testclient import TestClient

import hybrid
import main
import vector_store
from hybrid import BM25Index, KeywordIndexCache, normalize, rrf_fuse, tokenize
from test_ingest import no_claude, store  # noqa: F401  (fixtures)
from vector_store import SearchHit

client = TestClient(main.app)


def hit(document_id, chunk_index=0, text="", distance=0.5, **metadata):
    return SearchHit(document_id, chunk_index, text, {"source": f"{document_id}.txt", **metadata}, distance)


@pytest.fixture(autouse=True)
def fresh_keyword_cache():
    """Each test starts with no keyword index loaded."""
    main.get_keyword_cache.cache_clear()
    yield
    main.get_keyword_cache.cache_clear()


# Tokenizing


def test_tokenize_lowercases_drops_stopwords_and_folds_plurals():
    assert tokenize("What is the procedure for reporting Injuries?") == ["procedure", "reporting", "injury"]
    assert tokenize("The company's devices") == ["company", "device"]


@pytest.mark.parametrize(
    "word, expected",
    [("policies", "policy"), ("devices", "device"), ("process", "process"), ("status", "status"),
     ("analysis", "analysis"), ("bus", "bus"), ("ties", "tie"), ("roles", "role")],
)
def test_normalize(word, expected):
    assert normalize(word) == expected


def test_tokenize_keeps_codes_and_hyphenated_terms():
    assert tokenize("POL-207 covers the WB-9") == ["pol-207", "cover", "wb-9"]


# BM25


@pytest.fixture
def corpus():
    return [
        hit("security", 0, "Report security incidents to the security team within one hour."),
        hit("product", 0, "Robot bump alerts. People injuries follow site emergency procedures first."),
        hit("handbook", 0, "Safety first. Our values and how we work together."),
        hit("handbook", 1, "Remote work is allowed three days a week.", team="people"),
    ]


def test_bm25_ranks_the_chunk_with_the_rare_query_word_first(corpus):
    results = BM25Index(corpus).search("What is the procedure for a workplace injury?", k=4)
    assert results[0][0].document_id == "product"
    assert results[0][1] > 0


def test_bm25_leaves_out_chunks_that_share_no_word(corpus):
    results = BM25Index(corpus).search("injury", k=4)
    assert [h.document_id for h, _ in results] == ["product"]


def test_bm25_applies_the_metadata_filter(corpus):
    index = BM25Index(corpus)
    assert [h.chunk_index for h, _ in index.search("work", 4, {"team": "people"})] == [1]
    assert index.search("injury", 4, {"document_id": "security"}) == []


def test_bm25_with_only_stopwords_or_no_chunks_finds_nothing(corpus):
    assert BM25Index(corpus).search("what is the", 4) == []
    assert BM25Index([]).search("injury", 4) == []


# Reciprocal rank fusion


def test_rrf_puts_a_chunk_both_rankings_found_first():
    dense = [hit("a", distance=0.1), hit("b", distance=0.2)]
    keyword = [(hit("b", distance=None), 3.0), (hit("c", distance=None), 1.0)]
    fused = rrf_fuse(dense, keyword, k=3)
    assert [h.document_id for h in fused] == ["b", "a", "c"]
    b, a, c = fused
    assert b.similarity == pytest.approx(0.8) and b.keyword_score == 3.0
    assert a.keyword_score is None
    assert c.distance is None and c.similarity is None and c.keyword_score == 1.0
    assert b.fused_score == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)


def test_rrf_returns_at_most_k_and_keeps_dense_order_on_ties():
    dense = [hit("a"), hit("b"), hit("c")]
    assert [h.document_id for h in rrf_fuse(dense, [], k=2)] == ["a", "b"]


# Keyword index cache


def test_keyword_cache_loads_once_until_invalidated_or_stale():
    loads = []
    now = [0.0]

    def load():
        loads.append(1)
        return [hit("a", text="alpha")]

    cache = KeywordIndexCache(load, ttl=60, clock=lambda: now[0])
    cache.get()
    cache.get()
    assert len(loads) == 1
    cache.invalidate()
    cache.get()
    assert len(loads) == 2
    now[0] = 61
    cache.get()
    assert len(loads) == 3


# hybrid_search against a real (in-memory) store


def test_hybrid_finds_a_keyword_match_that_dense_ranks_low(store):
    store.add_document("security", "Report incidents to the security team. Incidents include lost laptops.", {"source": "security.txt"})
    store.add_document("handbook", "Report incidents early. We value safety and openness in incidents.", {"source": "handbook.txt"})
    store.add_document("product", "Robot alerts and fleet stops. People injuries follow site procedures.", {"source": "product.txt"})

    index = BM25Index(store.all_chunks())
    results = hybrid.hybrid_search(store, index, "report incidents injuries", k=3)

    assert "product" in [h.document_id for h in results]
    product = next(h for h in results if h.document_id == "product")
    assert product.keyword_score > 0 and product.fused_score > 0


# API


def test_debug_retrieve_hybrid_reports_mode_and_scores(store, no_claude):
    store.add_document("acme-1", "AI product manager for an LLM evaluation platform", {"source": "acme.txt"})
    store.add_document("globex-2", "Warehouse forklift operator night shift", {"source": "globex.txt"})

    r = client.get("/debug/retrieve", params={"q": "forklift", "mode": "hybrid", "k": 2})

    assert r.status_code == 200
    body = r.json()
    assert body["retrieval"] == "hybrid"
    first = body["chunks"][0]
    assert first["document_id"] == "globex-2"
    assert first["keyword_score"] > 0 and first["fused_score"] > 0


def test_debug_retrieve_rejects_an_unknown_mode(store, no_claude):
    r = client.get("/debug/retrieve", params={"q": "forklift", "mode": "sparse"})
    assert r.status_code == 422


def test_ingest_refreshes_the_keyword_index(store, no_claude):
    client.post("/ingest", json={"document_id": "acme-1", "text": "AI product manager, remote", "metadata": {"source": "acme.txt"}})
    first = client.get("/debug/retrieve", params={"q": "forklift", "mode": "hybrid"}).json()["chunks"]
    assert all(c["keyword_score"] is None for c in first)

    client.post("/ingest", json={"document_id": "globex-2", "text": "Forklift operator, night shift", "metadata": {"source": "globex.txt"}})
    second = client.get("/debug/retrieve", params={"q": "forklift", "mode": "hybrid"}).json()["chunks"]
    assert second[0]["document_id"] == "globex-2" and second[0]["keyword_score"] > 0


def test_ask_rejects_an_unknown_retrieval_mode():
    r = client.post("/ask", json={"question": "Which roles are remote?", "retrieval": "sparse"})
    assert r.status_code == 422


def test_a_deeper_hybrid_search_at_the_same_depth_starts_with_the_shallow_one(store):
    for i in range(30):
        store.add_document(f"d{i}", f"posting {i} " + ("remote product manager " * (i % 4)) + f"word{i}", {"source": f"d{i}.txt"})
    index = BM25Index(store.all_chunks())

    top5 = hybrid.hybrid_search(store, index, "remote product manager", 5)
    top20 = hybrid.hybrid_search(store, index, "remote product manager", 20, depth=hybrid.candidates(5))

    assert [h.document_id for h in top20[:5]] == [h.document_id for h in top5]
