"""Tests for POST /ingest, chunking and the Chroma store.

Chroma runs in memory and a fake word-hashing embedder stands in for OpenAI's
text-embedding-3-small, so these tests run offline, cost nothing and need no
keys. Postings here are made up.
"""

import hashlib
import logging
import math
import uuid

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import main
import vector_store
from vector_store import ChromaVectorStore, VectorStoreConfigError, chunk_settings, chunk_text

client = TestClient(main.app)

DIMENSIONS = 64


def fake_embed(texts):
    """Bag-of-words vectors: texts sharing words point the same way.

    Returns numpy float32 arrays, so the stores are tested with the vector
    type Chroma's own embedders return as well as with plain lists.
    """
    vectors = []
    for text in texts:
        v = [0.0] * DIMENSIONS
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append(np.array([x / norm for x in v], dtype=np.float32))
    return vectors


@pytest.fixture
def store(monkeypatch):
    """An empty in-memory store, used by /ingest in place of the configured one."""
    chroma = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    # A fresh collection per test: in-memory clients share state within a process.
    s = ChromaVectorStore(vector_store.open_collection(chroma, f"test-{uuid.uuid4().hex}"), fake_embed)
    monkeypatch.setattr(vector_store, "get_store", lambda: s)
    return s


def words(n, word="word"):
    """n distinct words, e.g. "word0 word1 ..."."""
    return " ".join(f"{word}{i}" for i in range(n))


# chunk_text and chunk settings


def test_short_text_is_one_chunk():
    assert chunk_text("Senior AI product manager, remote.") == ["Senior AI product manager, remote."]


def test_blank_text_has_no_chunks():
    assert chunk_text("   \n ") == []


def test_chunks_respect_size_and_overlap_without_splitting_words():
    text = words(500)  # about 3,400 characters

    chunks = chunk_text(text, size=800, overlap=100)

    assert len(chunks) >= 5
    assert all(len(c) <= 800 for c in chunks)
    # Every word survives whole, and consecutive chunks share some words.
    assert set(text.split()) == {w for c in chunks for w in c.split()}
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_chunks_prefer_paragraph_breaks():
    first, second = "a" * 300, "b" * 300

    assert chunk_text(f"{first}\n\n{second}", size=400, overlap=50) == [first, second]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=5, overlap=5)


def test_chunk_settings_default_to_800_and_100(monkeypatch):
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)

    assert chunk_settings() == (800, 100)


def test_chunk_settings_come_from_env(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")

    assert chunk_settings() == (500, 50)


@pytest.mark.parametrize("size, overlap", [("big", "100"), ("100", "100"), ("100", "-1")])
def test_bad_chunk_settings_are_config_errors(monkeypatch, size, overlap):
    monkeypatch.setenv("CHUNK_SIZE", size)
    monkeypatch.setenv("CHUNK_OVERLAP", overlap)

    with pytest.raises(VectorStoreConfigError):
        chunk_settings()


# ChromaVectorStore


def test_search_finds_the_most_similar_document(store):
    store.add_document("p1", "AI product manager for an LLM evaluation platform", {"source": "acme.txt"})
    store.add_document("p2", "Warehouse forklift operator night shift", {"source": "globex.txt"})

    hits = store.search("product manager LLM platform", k=2)

    assert [h.document_id for h in hits] == ["p1", "p2"]
    assert hits[0].metadata == {"source": "acme.txt"}
    assert hits[0].chunk_index == 0
    assert hits[0].distance < hits[1].distance


def test_source_defaults_to_unknown(store):
    store.add_document("p1", "a posting")

    assert store.search("a posting")[0].metadata == {"source": "unknown"}


def test_search_on_empty_store_returns_nothing(store):
    assert store.search("anything") == []


def test_reingesting_replaces_old_chunks(store):
    store.add_document("p1", words(400))
    assert store.count() > 1

    store.add_document("p1", "now a short posting")

    assert store.count() == 1
    assert store.search("short posting")[0].text == "now a short posting"


def test_store_uses_its_chunk_settings(store):
    store.chunk_size, store.chunk_overlap = 200, 20

    assert store.add_document("p1", words(100)) == len(chunk_text(words(100), 200, 20))


# POST /ingest


def test_ingest_indexes_a_document(store):
    r = client.post(
        "/ingest",
        json={
            "document_id": "acme-1",
            "text": "AI product manager, remote, building LLM features.",
            "metadata": {"source": "acme-1.txt", "company": "Acme"},
        },
    )

    assert r.status_code == 200
    assert r.json() == {"document_id": "acme-1", "chunks_indexed": 1, "status": "indexed"}
    hit = store.search("AI product manager LLM")[0]
    assert (hit.document_id, hit.chunk_index) == ("acme-1", 0)
    assert hit.metadata == {"source": "acme-1.txt", "company": "Acme"}


def test_ingest_reports_every_chunk_of_a_long_document(store):
    text = words(500)

    r = client.post("/ingest", json={"document_id": "long-1", "text": text})

    assert r.json()["chunks_indexed"] == len(chunk_text(text)) > 1
    assert store.count() == r.json()["chunks_indexed"]


def test_ingest_same_id_twice_does_not_duplicate(store):
    body = {"document_id": "acme-1", "text": "AI product manager, remote."}
    client.post("/ingest", json=body)
    client.post("/ingest", json=body)

    assert store.count() == 1


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "request body is empty"),
        ({"json": {}}, "document_id and text are empty"),
        ({"json": {"document_id": "a"}}, "text is empty"),
        ({"json": {"document_id": "a", "text": "  \n "}}, "text is empty"),
        ({"json": {"document_id": " ", "text": "a posting"}}, "document_id is empty"),
    ],
    ids=["no-body", "empty-object", "no-text", "blank-text", "blank-id"],
)
def test_ingest_rejects_empty_input_with_400(store, kwargs, message):
    r = client.post("/ingest", **kwargs)

    assert r.status_code == 400
    assert message in r.json()["detail"]
    assert store.count() == 0


@pytest.mark.parametrize(
    "body",
    [
        {"document_id": "a", "text": "x" * (main.MAX_DOCUMENT_CHARS + 1)},
        {"document_id": "a" * (main.MAX_DOCUMENT_ID_CHARS + 1), "text": "t"},
        {"document_id": "a", "text": "t", "metadata": {"document_id": "other"}},
        {"document_id": "a", "text": "t", "metadata": {"text": "other"}},
        {"document_id": "a", "text": "t", "metadata": {"tags": ["x", "y"]}},
        {"document_id": "a", "text": 42},
    ],
    ids=["text-too-long", "id-too-long", "reserved-metadata", "reserved-text-metadata", "list-metadata", "text-not-string"],
)
def test_ingest_rejects_malformed_requests_with_422(store, body):
    r = client.post("/ingest", json=body)

    assert r.status_code == 422
    assert store.count() == 0


# GET /debug/retrieve


@pytest.fixture
def no_claude(monkeypatch):
    """Fail the test if anything tries to call Claude."""

    def refuse():
        raise AssertionError("/debug/retrieve must not call Claude")

    monkeypatch.setattr(main, "get_client", refuse)


def test_retrieve_returns_the_closest_chunks_first(store, no_claude):
    store.add_document("acme-1", "AI product manager for an LLM evaluation platform", {"source": "acme.txt", "company": "Acme"})
    store.add_document("globex-2", "Warehouse forklift operator night shift", {"source": "globex.txt"})

    r = client.get("/debug/retrieve", params={"q": "product manager LLM platform"})

    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "product manager LLM platform"
    assert body["backend"] == "chroma"
    assert body["embedding_model"] == "text-embedding-3-small"
    first, second = body["chunks"]
    assert first == {
        "document_id": "acme-1",
        "chunk_index": 0,
        "similarity": first["similarity"],
        "keyword_score": None,
        "fused_score": None,
        "rerank_score": None,
        "source": "acme.txt",
        "metadata": {"company": "Acme"},
        "text": "AI product manager for an LLM evaluation platform",
    }
    assert body["retrieval"] == "dense"
    assert body["rerank"] is False and body["rerank_model"] is None and body["rerank_error"] is None
    assert second["document_id"] == "globex-2"
    assert 1 >= first["similarity"] > second["similarity"]


def test_retrieve_returns_five_chunks_by_default(store, no_claude):
    for i in range(7):
        store.add_document(f"p{i}", f"posting number {i} for an AI PM role")

    assert len(client.get("/debug/retrieve", params={"q": "AI PM role"}).json()["chunks"]) == 5
    assert len(client.get("/debug/retrieve", params={"q": "AI PM role", "k": 2}).json()["chunks"]) == 2


def test_retrieve_on_an_empty_store_returns_no_chunks(store, no_claude):
    r = client.get("/debug/retrieve", params={"q": "anything"})

    assert r.status_code == 200
    assert r.json()["chunks"] == []


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "   "}], ids=["no-q", "empty-q", "blank-q"])
def test_retrieve_rejects_an_empty_question_with_400(store, params):
    r = client.get("/debug/retrieve", params=params)

    assert r.status_code == 400
    assert "q is empty" in r.json()["detail"]


@pytest.mark.parametrize("k", [0, 21, "many"])
def test_retrieve_rejects_a_bad_k_with_422(store, k):
    assert client.get("/debug/retrieve", params={"q": "AI PM", "k": k}).status_code == 422


def test_retrieve_reports_store_errors(monkeypatch):
    def broken_store():
        raise vector_store.VectorStoreConfigError("VECTOR_STORE is chroma, but OPENAI_API_KEY is not set.")

    monkeypatch.setattr(vector_store, "get_store", broken_store)

    r = client.get("/debug/retrieve", params={"q": "AI PM"})

    assert r.status_code == 500
    assert "OPENAI_API_KEY" in r.json()["detail"]


def test_access_log_drops_query_strings():
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 0, '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", "/debug/retrieve?q=private+question", "1.1", 200), None,
    )

    main.DropQueryStrings().filter(record)

    assert record.getMessage() == '127.0.0.1:5000 - "GET /debug/retrieve HTTP/1.1" 200'


# Metadata filtering (Chroma)


def test_chroma_filter_keeps_only_matching_chunks(store):
    store.add_document("security", "secrets credentials passwords rotate vault", {"source": "security.txt"})
    store.add_document("it-use", "secrets credentials git never commit", {"source": "it.txt", "team": "IT"})

    unfiltered = store.search("secrets credentials", k=5)
    filtered = store.search("secrets credentials", k=5, filter={"source": "it.txt"})
    both_keys = store.search("secrets", k=5, filter={"source": "it.txt", "team": "IT"})
    no_match = store.search("secrets", k=5, filter={"source": "missing.txt"})

    assert sorted(h.document_id for h in unfiltered) == ["it-use", "security"]
    assert [h.document_id for h in filtered] == ["it-use"]
    assert [h.document_id for h in both_keys] == ["it-use"]
    assert no_match == []


def test_store_filter_syntax():
    assert vector_store.store_filter(None) is None
    assert vector_store.store_filter({}) is None
    assert vector_store.store_filter({"source": "a.txt"}) == {"source": {"$eq": "a.txt"}}
    assert vector_store.store_filter({"b": 1, "a": True}) == {"$and": [{"a": {"$eq": True}}, {"b": {"$eq": 1}}]}


def test_chunk_text_cant_be_filtered_on():
    with pytest.raises(ValueError, match="text"):
        vector_store.store_filter({"text": "anything"})



def test_retrieve_filter_narrows_the_chunks(store, no_claude):
    store.add_document("security", "secrets credentials passwords rotate vault", {"source": "security.txt"})
    store.add_document("it-use", "secrets credentials git never commit", {"source": "it.txt"})

    before = client.get("/debug/retrieve", params={"q": "secrets credentials"}).json()
    after = client.get(
        "/debug/retrieve", params={"q": "secrets credentials", "filter": '{"source": "it.txt"}'}
    ).json()

    assert sorted(c["document_id"] for c in before["chunks"]) == ["it-use", "security"]
    assert [c["document_id"] for c in after["chunks"]] == ["it-use"]


@pytest.mark.parametrize("bad_filter", ["not json", '["a"]', '{"text": "x"}', '{"source": ["a", "b"]}'])
def test_retrieve_rejects_a_bad_filter_with_400(store, bad_filter):
    r = client.get("/debug/retrieve", params={"q": "secrets", "filter": bad_filter})

    assert r.status_code == 400
    assert "filter must be a JSON object" in r.json()["detail"]
