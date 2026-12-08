"""Tests for POST /ingest and the vector store.

Chroma runs in memory and a fake word-hashing embedder stands in for the
MiniLM model, so these tests run offline without downloading anything.
Postings here are made up.
"""

import hashlib
import math
import uuid

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import main
import vector_store
from vector_store import VectorStore, chunk_text

client = TestClient(main.app)

DIMENSIONS = 64


def fake_embed(texts):
    """Bag-of-words vectors: texts sharing words point the same way.

    Returns numpy float32 arrays, the same type the real MiniLM embedder returns.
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
    """An empty in-memory store, used by /ingest in place of the on-disk one."""
    chroma = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    # A fresh collection per test: in-memory clients share state within a process.
    s = VectorStore(vector_store.open_collection(chroma, f"test-{uuid.uuid4().hex}"), fake_embed)
    monkeypatch.setattr(vector_store, "get_store", lambda: s)
    return s


def words(n, word="word"):
    return " ".join(f"{word}{i}" for i in range(n))


# chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Senior AI product manager, remote.") == ["Senior AI product manager, remote."]


def test_empty_text_has_no_chunks():
    assert chunk_text("   \n ") == []


def test_chunks_overlap_and_cover_every_word():
    text = words(25)

    chunks = chunk_text(text, size=10, overlap=3)

    assert [len(c.split()) for c in chunks] == [10, 10, 10, 4]
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]
    assert chunks[-1].split()[-1] == "word24"


def test_text_exactly_one_window_long_is_one_chunk():
    assert len(chunk_text(words(10), size=10, overlap=3)) == 1


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=5, overlap=5)


# VectorStore


def test_search_finds_the_most_similar_document(store):
    store.add_document("p1", "AI product manager for an LLM evaluation platform", {"company": "Acme"})
    store.add_document("p2", "Warehouse forklift operator night shift", {"company": "Globex"})

    hits = store.search("product manager LLM platform", k=2)

    assert [h.doc_id for h in hits] == ["p1", "p2"]
    assert hits[0].metadata == {"company": "Acme"}
    assert hits[0].chunk_index == 0
    assert hits[0].distance < hits[1].distance


def test_search_on_empty_store_returns_nothing(store):
    assert store.search("anything") == []


def test_reingesting_replaces_old_chunks(store):
    store.add_document("p1", words(400))
    assert store.count() > 1

    store.add_document("p1", "now a short posting")

    assert store.count() == 1
    assert store.search("short posting")[0].text == "now a short posting"


# POST /ingest


def posting(id, text="AI product manager, remote, building LLM features.", **metadata):
    return {"id": id, "text": text, "metadata": metadata}


def test_ingest_stores_documents_and_reports_counts(store):
    r = client.post(
        "/ingest",
        json={"documents": [posting("acme-1", title="AI PM", remote=True), posting("globex-2", words(200))]},
    )

    assert r.status_code == 200
    body = r.json()
    assert body["documents"] == [{"id": "acme-1", "chunks": 1}, {"id": "globex-2", "chunks": 2}]
    assert body["chunks_added"] == 3
    assert body["total_chunks"] == 3
    assert isinstance(body["latency_ms"], int)
    assert store.search("AI product manager LLM")[0].metadata == {"title": "AI PM", "remote": True}


def test_ingest_same_id_twice_does_not_duplicate(store):
    client.post("/ingest", json={"documents": [posting("acme-1")]})
    r = client.post("/ingest", json={"documents": [posting("acme-1")]})

    assert r.json()["total_chunks"] == 1


@pytest.mark.parametrize(
    "body",
    [
        {"documents": []},
        {"documents": [posting("")]},
        {"documents": [posting("a", text="   ")]},
        {"documents": [posting("a", text="x" * (main.MAX_DOCUMENT_CHARS + 1))]},
        {"documents": [posting("a"), posting("a")]},
        {"documents": [posting("a", doc_id="other")]},
        {"documents": [{"id": "a", "text": "t", "metadata": {"tags": ["x", "y"]}}]},
        {"documents": [posting(str(i)) for i in range(main.MAX_INGEST_DOCUMENTS + 1)]},
    ],
    ids=["no-documents", "empty-id", "blank-text", "text-too-long", "duplicate-ids",
         "reserved-metadata", "list-metadata", "too-many-documents"],
)
def test_ingest_rejects_invalid_requests(store, body):
    r = client.post("/ingest", json=body)

    assert r.status_code == 422
    assert store.count() == 0
