"""Tests for the Pinecone store, the OpenAI embedder, backend selection and
GET /health/vector-store.

A fake Pinecone index and fake OpenAI client stand in for the real services,
so these tests run offline, cost nothing and need no keys. The fakes accept
the same arguments the pinecone 10.x and openai SDK calls take.
"""

import math
from types import SimpleNamespace

import httpx2
import openai
import pinecone
import pytest
from fastapi.testclient import TestClient

import main
import vector_store
from test_ingest import fake_embed, words
from vector_store import chunk_text
from vector_store import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    OpenAIEmbedder,
    PineconeVectorStore,
    VectorStoreConfigError,
    VectorStoreError,
)

client = TestClient(main.app)
NAMESPACE = "test-postings"


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1.0)


class FakeIndex:
    """In-memory stand-in for pinecone's Index, for the calls the store makes."""

    def __init__(self, dimension=EMBEDDING_DIMENSIONS):
        self.dimension = dimension
        self.namespaces: dict[str, dict[str, dict]] = {}
        self.upsert_calls = []
        self.error = None  # raised by every call when set

    def _fail(self):
        if self.error is not None:
            raise self.error

    def upsert(self, *, vectors, namespace="", batch_size=None, show_progress=True):
        self._fail()
        self.upsert_calls.append({"vectors": vectors, "namespace": namespace, "batch_size": batch_size})
        ns = self.namespaces.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = v

    def delete(self, *, filter, namespace=""):
        self._fail()
        if namespace not in self.namespaces:
            raise pinecone.NotFoundError("Namespace not found")
        document_id = filter["document_id"]["$eq"]
        ns = self.namespaces[namespace]
        for vid in [vid for vid, v in ns.items() if v["metadata"]["document_id"] == document_id]:
            del ns[vid]

    def query(self, *, top_k, vector, namespace="", include_metadata=False):
        self._fail()
        scored = sorted(
            (
                SimpleNamespace(id=v["id"], score=cosine(vector, v["values"]), metadata=dict(v["metadata"]))
                for v in self.namespaces.get(namespace, {}).values()
            ),
            key=lambda m: m.score,
            reverse=True,
        )
        return SimpleNamespace(matches=scored[:top_k])

    def describe_index_stats(self):
        self._fail()
        return SimpleNamespace(
            dimension=self.dimension,
            namespaces={ns: SimpleNamespace(vector_count=len(vs)) for ns, vs in self.namespaces.items()},
        )


@pytest.fixture
def index():
    return FakeIndex()


@pytest.fixture
def store(index):
    return PineconeVectorStore(index, fake_embed, NAMESPACE, "test-index")


@pytest.fixture
def clean_store_cache(monkeypatch):
    """Clear get_store's cache around a test that sets VECTOR_STORE and keys."""
    for name in ["VECTOR_STORE", "PINECONE_API_KEY", "PINECONE_INDEX_NAME", "PINECONE_NAMESPACE", "OPENAI_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    vector_store.get_store.cache_clear()
    yield
    vector_store.get_store.cache_clear()


# PineconeVectorStore


def test_search_finds_the_most_similar_document(store):
    store.add_document("p1", "AI product manager for an LLM evaluation platform", {"source": "acme.txt"})
    store.add_document("p2", "Warehouse forklift operator night shift", {"source": "globex.txt"})

    hits = store.search("product manager LLM platform", k=2)

    assert [h.document_id for h in hits] == ["p1", "p2"]
    assert hits[0].text == "AI product manager for an LLM evaluation platform"
    assert hits[0].metadata == {"source": "acme.txt"}
    assert hits[0].chunk_index == 0
    assert hits[0].distance < hits[1].distance


def test_upsert_sends_floats_ids_and_metadata_to_the_namespace(store, index):
    text = words(200)
    chunks = chunk_text(text)
    store.add_document("p1", text, {"source": "acme.txt", "title": "AI PM"})

    call = index.upsert_calls[0]
    assert call["namespace"] == NAMESPACE
    assert call["batch_size"] == vector_store.PINECONE_UPSERT_BATCH
    assert [v["id"] for v in call["vectors"]] == [f"p1:{i}" for i in range(len(chunks))]
    assert len(chunks) > 1
    first = call["vectors"][0]
    assert all(type(x) is float for x in first["values"])  # not numpy floats
    assert first["metadata"] == {
        "title": "AI PM",
        "source": "acme.txt",
        "document_id": "p1",
        "chunk_index": 0,
        "text": chunks[0],
    }


def test_source_defaults_to_unknown(store, index):
    store.add_document("p1", "a posting")

    assert index.upsert_calls[0]["vectors"][0]["metadata"]["source"] == "unknown"


def test_reingesting_replaces_old_chunks(store):
    store.add_document("p1", words(400))
    store.add_document("p2", "another posting")
    assert store.count() > 2

    store.add_document("p1", "now a short posting")

    assert store.count() == 2
    assert sorted(h.document_id for h in store.search("short posting")) == ["p1", "p2"]


def test_embedding_failure_keeps_the_old_version(index):
    store = PineconeVectorStore(index, fake_embed, NAMESPACE)
    store.add_document("p1", "the original posting")

    def broken_embed(texts):
        raise VectorStoreError("The OpenAI embeddings request failed (APIConnectionError).")

    store.embed = broken_embed
    with pytest.raises(VectorStoreError):
        store.add_document("p1", "a new version")

    assert store.count() == 1


def test_count_is_zero_before_anything_is_stored(store):
    assert store.count() == 0


@pytest.mark.parametrize(
    "error, expected_type, message",
    [
        (pinecone.UnauthorizedError(), VectorStoreConfigError, "PINECONE_API_KEY"),
        (pinecone.NotFoundError(), VectorStoreConfigError, "PINECONE_INDEX_NAME"),
        (pinecone.PineconeConnectionError("connection reset"), VectorStoreError, "PineconeConnectionError"),
    ],
)
def test_pinecone_errors_become_safe_messages(store, index, error, expected_type, message):
    index.error = error

    with pytest.raises(expected_type) as caught:
        store.search("anything")

    assert type(caught.value) is expected_type
    assert message in str(caught.value)


def test_check_reports_the_index(store):
    store.add_document("p1", "a posting")

    result = store.check()

    assert result["backend"] == "pinecone"
    assert result["index"] == "test-index"
    assert result["namespace"] == NAMESPACE
    assert result["dimension"] == EMBEDDING_DIMENSIONS
    assert result["embedding_model"] == EMBEDDING_MODEL
    assert result["chunks"] == 1


def test_check_rejects_an_index_of_the_wrong_dimension():
    store = PineconeVectorStore(FakeIndex(dimension=384), fake_embed, NAMESPACE)

    with pytest.raises(VectorStoreConfigError, match="dimension 384"):
        store.check()


# OpenAIEmbedder


class FakeEmbeddings:
    def __init__(self):
        self.calls = []
        self.error = None

    def create(self, *, model, input):
        if self.error is not None:
            raise self.error
        self.calls.append({"model": model, "input": input})
        # Returned out of order, to check the embedder sorts by index.
        data = [SimpleNamespace(index=i, embedding=[float(i), 1.0]) for i in range(len(input))]
        return SimpleNamespace(data=list(reversed(data)))


@pytest.fixture
def embeddings():
    return FakeEmbeddings()


def test_embedder_returns_vectors_in_input_order(embeddings):
    embed = OpenAIEmbedder(SimpleNamespace(embeddings=embeddings))

    assert embed(["a", "b", "c"]) == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]


def test_ingest_and_search_use_the_same_embedding_model(embeddings, index):
    store = PineconeVectorStore(index, OpenAIEmbedder(SimpleNamespace(embeddings=embeddings)), NAMESPACE)

    store.add_document("p1", "a posting")
    store.search("a query")

    assert [c["model"] for c in embeddings.calls] == [EMBEDDING_MODEL, EMBEDDING_MODEL]
    assert EMBEDDING_MODEL == "text-embedding-3-small"


def test_embedder_reports_a_bad_openai_key(embeddings):
    request = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
    embeddings.error = openai.AuthenticationError("bad key", response=httpx2.Response(401, request=request), body=None)

    with pytest.raises(VectorStoreConfigError, match="OPENAI_API_KEY"):
        OpenAIEmbedder(SimpleNamespace(embeddings=embeddings))(["a"])


# Backend selection and GET /health/vector-store


def test_pinecone_without_keys_names_the_missing_settings(clean_store_cache, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "postings")

    result = vector_store.check_vector_store()

    assert result["status"] == "error"
    assert result["backend"] == "pinecone"
    assert "PINECONE_API_KEY" in result["detail"]
    assert "OPENAI_API_KEY" in result["detail"]
    assert "PINECONE_INDEX_NAME" not in result["detail"]


def test_unknown_backend_is_a_config_error(clean_store_cache, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "faiss")

    with pytest.raises(VectorStoreConfigError, match="'faiss'"):
        vector_store.get_store()


def test_pinecone_backend_connects_with_env_settings(clean_store_cache, monkeypatch, index):
    monkeypatch.setenv("VECTOR_STORE", "Pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pc-test-key")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "postings-index")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    opened = {}

    class FakePinecone:
        def __init__(self, api_key):
            opened["api_key"] = api_key

        def index(self, name):
            opened["name"] = name
            return index

    monkeypatch.setattr(pinecone, "Pinecone", FakePinecone)

    store = vector_store.get_store()

    assert opened == {"api_key": "pc-test-key", "name": "postings-index"}
    assert isinstance(store, PineconeVectorStore)
    assert store.namespace == vector_store.DEFAULT_PINECONE_NAMESPACE
    assert store.embed.model == EMBEDDING_MODEL


def test_health_endpoint_reports_a_reachable_store(monkeypatch, store):
    monkeypatch.setattr(vector_store, "get_store", lambda: store)

    r = client.get("/health/vector-store")

    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend"] == "pinecone"
    assert body["dimension"] == EMBEDDING_DIMENSIONS


def test_health_endpoint_returns_503_without_leaking_keys(clean_store_cache, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pc-secret-value")

    r = client.get("/health/vector-store")

    assert r.status_code == 503
    assert r.json()["status"] == "error"
    assert "pc-secret-value" not in r.text


@pytest.mark.parametrize(
    "error, status",
    [
        (VectorStoreConfigError("OpenAI rejected the API key. Check OPENAI_API_KEY."), 500),
        (VectorStoreError("The Pinecone request failed (PineconeConnectionError)."), 502),
    ],
)
def test_ingest_turns_store_errors_into_http_errors(monkeypatch, store, error, status):
    monkeypatch.setattr(vector_store, "get_store", lambda: store)

    def failing_embed(texts):
        raise error

    store.embed = failing_embed

    r = client.post("/ingest", json={"document_id": "p1", "text": "a posting"})

    assert r.status_code == status
    assert r.json()["detail"] == str(error)


def test_chroma_also_needs_an_openai_key(clean_store_cache):
    result = vector_store.check_vector_store()

    assert result["status"] == "error"
    assert result["backend"] == "chroma"
    assert "OPENAI_API_KEY" in result["detail"]
