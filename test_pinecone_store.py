"""Tests for the Pinecone store, the OpenAI embedder, backend selection and
GET /health/vector-store.

A fake Pinecone index (its documents API) and a fake OpenAI client stand in
for the real services, so these tests run offline, cost nothing and need no
keys. The fakes accept the same arguments the pinecone 10.x and openai SDK
calls take.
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


class FakeDocument:
    """A search match, like pinecone's Document: id, score and to_dict()."""

    def __init__(self, fields, score):
        self.fields = dict(fields)
        self.id = fields["_id"]
        self.score = score

    def to_dict(self):
        return {**self.fields, "_score": self.score}


def matches(document, condition):
    """Evaluate the subset of Pinecone's filter language the store uses: $and, $eq, $gte."""
    if "$and" in condition:
        return all(matches(document, c) for c in condition["$and"])
    (field, ops), = condition.items()
    value = document.get(field)
    for op, expected in ops.items():
        if op == "$eq" and value != expected:
            return False
        if op == "$gte" and not (value is not None and value >= expected):
            return False
    return True


class FakeDocuments:
    """In-memory stand-in for pinecone's index.documents (the documents API)."""

    def __init__(self, index):
        self.index = index
        self.upsert_calls = []
        self.log = []  # ("upsert" | "delete", namespace), in call order
        self.fail_items = False  # batch_upsert reports every item as failed

    def batch_upsert(self, *, namespace, documents, batch_size=50, show_progress=True):
        self.index._fail()
        self.upsert_calls.append({"documents": documents, "namespace": namespace, "batch_size": batch_size})
        self.log.append(("upsert", namespace))
        if self.fail_items:
            error = pinecone.PineconeError("rejected")
            return SimpleNamespace(
                failed_item_count=len(documents), errors=[SimpleNamespace(error=error)]
            )
        ns = self.index.namespaces.setdefault(namespace, {})
        for d in documents:
            ns[d["_id"]] = dict(d)
        return SimpleNamespace(failed_item_count=0, errors=[])

    def delete(self, *, namespace, filter):
        self.index._fail()
        self.log.append(("delete", namespace))
        if namespace not in self.index.namespaces:
            raise pinecone.NotFoundError("Namespace not found")
        ns = self.index.namespaces[namespace]
        for doc_id in [i for i, d in ns.items() if matches(d, filter)]:
            del ns[doc_id]

    def search(self, *, namespace, score_by, top_k, include_fields=None, filter=None):
        self.index._fail()
        self.last_search_filter = filter
        # Like Pinecone, a namespace that doesn't exist yet has no matches rather than an error.
        (clause,) = score_by
        scored = sorted(
            (
                FakeDocument(d, cosine(clause.values, d[clause.field]))
                for d in self.index.namespaces.get(namespace, {}).values()
                if filter is None or matches(d, filter)
            ),
            key=lambda m: m.score,
            reverse=True,
        )
        return SimpleNamespace(matches=scored[:top_k])

    def fetch(self, *, namespace, filter, include_fields=None, pagination_token=None):
        """A filtered fetch, FETCH_PAGE_SIZE documents per page, like pinecone's paginated fetch."""
        self.index._fail()
        self.fetch_calls = getattr(self, "fetch_calls", 0) + 1
        if namespace not in self.index.namespaces:
            raise pinecone.NotFoundError("Namespace not found")
        found = sorted((i, d) for i, d in self.index.namespaces[namespace].items() if matches(d, filter))
        start = int(pagination_token or 0)
        page = found[start : start + FETCH_PAGE_SIZE]
        more = start + FETCH_PAGE_SIZE < len(found)
        return SimpleNamespace(
            documents={i: FakeDocument(d, 0.0) for i, d in page},
            pagination=SimpleNamespace(next=str(start + FETCH_PAGE_SIZE)) if more else None,
        )


FETCH_PAGE_SIZE = 2


class FakeIndex:
    """In-memory stand-in for a schema-based pinecone Index, for the calls the store makes."""

    def __init__(self):
        self.namespaces: dict[str, dict[str, dict]] = {}
        self.error = None  # raised by every call when set
        self.documents = FakeDocuments(self)

    def _fail(self):
        if self.error is not None:
            raise self.error

    def describe_index_stats(self):
        self._fail()
        return SimpleNamespace(
            namespaces={ns: SimpleNamespace(vector_count=len(ds)) for ns, ds in self.namespaces.items()},
        )


def schema(**fields):
    return {"fields": fields}


DENSE = {"type": "dense_vector", "dimension": EMBEDDING_DIMENSIONS, "metric": "cosine"}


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


def test_upsert_sends_documents_with_floats_ids_and_fields_to_the_namespace(store, index):
    text = words(200)
    chunks = chunk_text(text)
    store.add_document("p1", text, {"source": "acme.txt", "title": "AI PM"})

    call = index.documents.upsert_calls[0]
    assert call["namespace"] == NAMESPACE
    assert call["batch_size"] == vector_store.PINECONE_UPSERT_BATCH
    assert [d["_id"] for d in call["documents"]] == [f"p1:{i}" for i in range(len(chunks))]
    assert len(chunks) > 1
    first = dict(call["documents"][0])
    vector = first.pop(vector_store.DEFAULT_PINECONE_VECTOR_FIELD)
    assert all(type(x) is float for x in vector)  # not numpy floats
    assert first == {
        "_id": "p1:0",
        "title": "AI PM",
        "source": "acme.txt",
        "document_id": "p1",
        "chunk_index": 0,
        "text": chunks[0],
    }


def test_upsert_uses_the_schemas_vector_field(index):
    store = PineconeVectorStore(index, fake_embed, NAMESPACE, vector_field="dense")
    store.add_document("p1", "AI product manager")

    assert "dense" in index.documents.upsert_calls[0]["documents"][0]
    assert [h.document_id for h in store.search("product manager")] == ["p1"]


def test_non_ascii_document_ids_get_a_stable_ascii_id(store, index):
    store.add_document("café-pm", "a posting")
    store.add_document("café-pm", "a posting, edited")

    (doc,) = index.namespaces[NAMESPACE].values()
    assert doc["_id"].isascii() and doc["_id"].endswith(":0")
    assert doc["document_id"] == "café-pm"
    assert store.search("posting")[0].document_id == "café-pm"


def test_new_chunks_are_upserted_before_old_ones_are_deleted(store, index):
    store.add_document("p1", "a posting")

    assert index.documents.log == [("upsert", NAMESPACE), ("delete", NAMESPACE)]


def test_rejected_upsert_is_an_error_and_deletes_nothing(store, index):
    store.add_document("p1", words(400))
    before = store.count()
    index.documents.fail_items = True

    with pytest.raises(VectorStoreError, match="rejected"):
        store.add_document("p1", "now a short posting")

    assert store.count() == before


def test_source_defaults_to_unknown(store, index):
    store.add_document("p1", "a posting")

    assert index.documents.upsert_calls[0]["documents"][0]["source"] == "unknown"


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


def test_search_before_anything_is_stored_returns_nothing(store):
    assert store.search("anything") == []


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


# The index schema


def test_vector_field_is_found_in_the_schema():
    assert vector_store.pinecone_vector_field(schema(embedding=DENSE, title={"type": "string"})) == "embedding"


def test_vector_field_accepts_the_sdks_schema_object():
    from pinecone.models.indexes.schema import DenseVectorField, IndexSchema

    s = IndexSchema(fields={"values": DenseVectorField(dimension=EMBEDDING_DIMENSIONS, metric="cosine")})

    assert vector_store.pinecone_vector_field(s) == "values"


@pytest.mark.parametrize(
    "fields, message",
    [
        ({}, "0 dense vector fields"),
        ({"a": DENSE, "b": DENSE}, "2 dense vector fields"),
        ({"v": {**DENSE, "dimension": 384}}, "dimension 384"),
        ({"v": {**DENSE, "metric": "dotproduct"}}, "metric dotproduct"),
        ({"v": DENSE, "body": {"type": "string", "embed": {"model": "llama-text-embed-v2"}}}, "embeds text itself"),
        ({"body": {"type": "semantic_text"}}, "embeds text itself"),
    ],
    ids=["no-vector", "two-vectors", "wrong-dimension", "wrong-metric", "embedded-string", "semantic-text"],
)
def test_vector_field_rejects_schemas_this_app_cant_use(fields, message):
    with pytest.raises(VectorStoreConfigError, match=message):
        vector_store.pinecone_vector_field(schema(**fields))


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

        def describe_index(self, name):
            opened["described"] = name
            return SimpleNamespace(schema=schema(my_vector=DENSE))

        def index(self, name):
            opened["name"] = name
            return index

    monkeypatch.setattr(pinecone, "Pinecone", FakePinecone)

    store = vector_store.get_store()

    assert opened == {"api_key": "pc-test-key", "described": "postings-index", "name": "postings-index"}
    assert isinstance(store, PineconeVectorStore)
    assert store.namespace == vector_store.DEFAULT_PINECONE_NAMESPACE
    assert store.vector_field == "my_vector"
    assert store.embed.model == EMBEDDING_MODEL


def test_pinecone_backend_rejects_an_unusable_schema_at_startup(clean_store_cache, monkeypatch):
    for name, value in [("VECTOR_STORE", "pinecone"), ("PINECONE_API_KEY", "k"), ("PINECONE_INDEX_NAME", "i"), ("OPENAI_API_KEY", "k")]:
        monkeypatch.setenv(name, value)

    class FakePinecone:
        def __init__(self, api_key):
            pass

        def describe_index(self, name):
            return SimpleNamespace(schema=schema(v={**DENSE, "dimension": 384}))

    monkeypatch.setattr(pinecone, "Pinecone", FakePinecone)

    result = vector_store.check_vector_store()

    assert result["status"] == "error"
    assert "dimension 384" in result["detail"]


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


# Metadata filtering


def add_two_policies(store):
    """Two documents about the same topic, so an unfiltered search finds both."""
    store.add_document("security", "secrets credentials passwords rotate vault", {"source": "security.txt"})
    store.add_document("it-use", "secrets credentials git never commit", {"source": "it.txt", "team": "IT"})


def test_unfiltered_search_mixes_documents(store):
    add_two_policies(store)

    assert sorted(h.document_id for h in store.search("secrets credentials", k=5)) == ["it-use", "security"]


def test_filter_keeps_only_matching_chunks(store, index):
    add_two_policies(store)

    hits = store.search("secrets credentials", k=5, filter={"source": "it.txt"})

    assert [h.document_id for h in hits] == ["it-use"]
    assert index.documents.last_search_filter == {"source": {"$eq": "it.txt"}}


def test_several_filter_keys_must_all_match(store, index):
    add_two_policies(store)

    hits = store.search("secrets", filter={"source": "it.txt", "team": "IT"})

    assert [h.document_id for h in hits] == ["it-use"]
    assert index.documents.last_search_filter == {
        "$and": [{"source": {"$eq": "it.txt"}}, {"team": {"$eq": "IT"}}]
    }
    assert store.search("secrets", filter={"source": "it.txt", "team": "Security"}) == []


# all_chunks: the corpus for hybrid search's keyword index


def test_all_chunks_reads_every_page_without_vectors(store, index):
    store.add_document("p1", "AI product manager for an LLM evaluation platform", {"source": "acme.txt", "team": "ml"})
    store.add_document("p2", "Warehouse forklift operator night shift", {"source": "globex.txt"})
    store.add_document("p3", "Data analyst for compliance reporting", {"source": "initech.txt"})

    chunks = store.all_chunks()

    assert index.documents.fetch_calls == 2  # 3 chunks at 2 per page
    assert sorted(c.document_id for c in chunks) == ["p1", "p2", "p3"]
    p1 = next(c for c in chunks if c.document_id == "p1")
    assert p1.text == "AI product manager for an LLM evaluation platform"
    assert p1.metadata == {"source": "acme.txt", "team": "ml"}  # no vector, _id or _score
    assert p1.distance is None and p1.similarity is None


def test_all_chunks_of_an_empty_namespace_is_empty(store):
    assert store.all_chunks() == []
