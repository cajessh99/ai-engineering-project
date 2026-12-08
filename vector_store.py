"""Vector store for job postings: chunk, embed, store and search.

Text is split with LangChain's RecursiveCharacterTextSplitter and every chunk
is embedded with OpenAI's text-embedding-3-small, at ingest and query time
alike. The vectors go to one of two stores, chosen with VECTOR_STORE in .env:

- "pinecone": a hosted Pinecone index. Data lives outside the server, so it
  survives Render redeploys.
- "chroma" (the default): a Chroma collection on local disk, for working
  without a Pinecone account.

Ingested text is sent to OpenAI to be embedded, so only job postings belong
here, never the owner's profile or salary floor (see CLAUDE.md).
"""

import os
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Where Chroma keeps its files (gitignored), unless CHROMA_DIR in .env says otherwise.
DEFAULT_CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "postings"
DEFAULT_PINECONE_NAMESPACE = "postings"

# Used for every embedding, at ingest and query time. Kept in code, not .env:
# vectors from different models can't be compared, so changing it means
# re-ingesting everything into an index of the new model's dimension.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
OPENAI_TIMEOUT_SECONDS = 30.0
OPENAI_MAX_RETRIES = 2
PINECONE_UPSERT_BATCH = 100

# Chunk size and overlap in characters; CHUNK_SIZE and CHUNK_OVERLAP in .env override them.
# The overlap keeps a sentence that straddles a boundary findable from both sides.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

# Stored with every chunk when the caller gives no metadata["source"].
DEFAULT_SOURCE = "unknown"
# Metadata keys the store sets on every chunk, so callers can't use them.
# Pinecone keeps no separate document text, so the chunk goes in "text".
RESERVED_METADATA_KEYS = frozenset({"document_id", "chunk_index", "text"})

# Returns one vector per text (lists or numpy arrays).
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]
Metadata = dict[str, str | int | float | bool]


class VectorStoreError(Exception):
    """A failure whose message is safe to return to the caller."""

    status_code = 502


class VectorStoreConfigError(VectorStoreError):
    """Missing or wrong settings: a key, an index name, the index's dimension, chunk sizes."""

    status_code = 500


def chunk_text(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of at most `size` characters, overlapping by up to `overlap`.

    RecursiveCharacterTextSplitter splits on paragraphs first, then lines,
    then words, so chunks break at natural boundaries where they can.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(text)


def chunk_settings() -> tuple[int, int]:
    """CHUNK_SIZE and CHUNK_OVERLAP from .env, or the defaults."""
    try:
        size = int(os.getenv("CHUNK_SIZE") or DEFAULT_CHUNK_SIZE)
        overlap = int(os.getenv("CHUNK_OVERLAP") or DEFAULT_CHUNK_OVERLAP)
    except ValueError as e:
        raise VectorStoreConfigError("CHUNK_SIZE and CHUNK_OVERLAP must be whole numbers.") from e
    if not 0 <= overlap < size:
        raise VectorStoreConfigError("CHUNK_OVERLAP must be at least 0 and smaller than CHUNK_SIZE.")
    return size, overlap


def check_metadata(metadata: Metadata) -> None:
    reserved = RESERVED_METADATA_KEYS & metadata.keys()
    if reserved:
        raise ValueError(f"metadata keys {sorted(reserved)} are reserved")


def chunk_metadata(document_id: str, chunk_index: int, metadata: Metadata) -> Metadata:
    """The caller's metadata plus document_id, chunk_index and source."""
    return {**metadata, "document_id": document_id, "chunk_index": chunk_index, "source": metadata.get("source", DEFAULT_SOURCE)}


@dataclass
class SearchHit:
    document_id: str
    chunk_index: int
    text: str
    metadata: Metadata  # includes "source"
    distance: float  # cosine distance: 0 is identical, larger is less similar

    @property
    def similarity(self) -> float:
        """Cosine similarity: 1 is identical, 0 unrelated."""
        return 1 - self.distance


class OpenAIEmbedder:
    """Embeds texts with one OpenAI model, for both documents and queries."""

    def __init__(self, client, model: str = EMBEDDING_MODEL):
        self.client = client
        self.model = model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        import openai

        try:
            response = self.client.embeddings.create(model=self.model, input=texts)
        except openai.AuthenticationError as e:
            raise VectorStoreConfigError("OpenAI rejected the API key. Check OPENAI_API_KEY.") from e
        except openai.RateLimitError as e:
            raise VectorStoreError("Rate limited by the OpenAI API. Try again shortly.") from e
        except openai.APIError as e:
            raise VectorStoreError(f"The OpenAI embeddings request failed ({type(e).__name__}).") from e
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class ChromaVectorStore:
    """Job-posting chunks in one Chroma collection, with embeddings made by `embed`."""

    backend = "chroma"

    def __init__(
        self, collection, embed: Embedder, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    ):
        self.collection = collection
        self.embed = embed
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def add_document(self, document_id: str, text: str, metadata: Metadata | None = None) -> int:
        """Chunk, embed and store one document, replacing any earlier version of it.

        Returns the number of chunks stored.
        """
        metadata = metadata or {}
        check_metadata(metadata)
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        # Embed before deleting, so an OpenAI failure leaves the old version in place.
        vectors = self.embed(chunks) if chunks else []
        # A shorter new version would otherwise leave old chunks behind.
        self.collection.delete(where={"document_id": document_id})
        if not chunks:
            return 0
        self.collection.add(
            ids=[f"{document_id}:{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=vectors,
            metadatas=[chunk_metadata(document_id, i, metadata) for i in range(len(chunks))],
        )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """The `k` chunks closest to `query`, nearest first."""
        if self.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.embed([query]),
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            meta = dict(meta)
            document_id = meta.pop("document_id")
            chunk_index = meta.pop("chunk_index")
            hits.append(SearchHit(document_id, chunk_index, text, meta, distance))
        return hits

    def count(self) -> int:
        """Chunks stored across all documents."""
        return self.collection.count()

    def check(self) -> dict:
        """Confirm the collection answers, and describe it."""
        started = time.perf_counter()
        count = self.count()
        return {
            "backend": self.backend,
            "collection": self.collection.name,
            "embedding_model": EMBEDDING_MODEL,
            "chunks": count,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }


@contextmanager
def pinecone_errors() -> Iterator[None]:
    """Turn Pinecone SDK errors into VectorStoreErrors with safe messages."""
    import pinecone

    try:
        yield
    except pinecone.UnauthorizedError as e:
        raise VectorStoreConfigError("Pinecone rejected the API key. Check PINECONE_API_KEY.") from e
    except pinecone.NotFoundError as e:
        raise VectorStoreConfigError(
            "Pinecone index not found. Check PINECONE_INDEX_NAME, or create the index "
            f"(dimension {EMBEDDING_DIMENSIONS}, metric cosine)."
        ) from e
    except pinecone.PineconeError as e:
        raise VectorStoreError(f"The Pinecone request failed ({type(e).__name__}).") from e


class PineconeVectorStore:
    """Job-posting chunks in one namespace of a Pinecone index."""

    backend = "pinecone"

    def __init__(
        self,
        index,
        embed: Embedder,
        namespace: str = DEFAULT_PINECONE_NAMESPACE,
        index_name: str = "",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.index = index
        self.embed = embed
        self.namespace = namespace
        self.index_name = index_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def add_document(self, document_id: str, text: str, metadata: Metadata | None = None) -> int:
        """Chunk, embed and store one document, replacing any earlier version of it.

        Returns the number of chunks stored.
        """
        import pinecone

        metadata = metadata or {}
        check_metadata(metadata)
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        # Embed before deleting, so an OpenAI failure leaves the old version in place.
        vectors = self.embed(chunks) if chunks else []
        with pinecone_errors():
            try:
                # A shorter new version would otherwise leave old chunks behind.
                self.index.delete(filter={"document_id": {"$eq": document_id}}, namespace=self.namespace)
            except pinecone.NotFoundError:
                pass  # the namespace doesn't exist until the first upsert
            if not chunks:
                return 0
            self.index.upsert(
                vectors=[
                    {
                        "id": f"{document_id}:{i}",
                        "values": [float(x) for x in vector],
                        "metadata": {**chunk_metadata(document_id, i, metadata), "text": chunk},
                    }
                    for i, (chunk, vector) in enumerate(zip(chunks, vectors))
                ],
                namespace=self.namespace,
                batch_size=PINECONE_UPSERT_BATCH,
                show_progress=False,
            )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """The `k` chunks closest to `query`, nearest first."""
        vector = [float(x) for x in self.embed([query])[0]]
        with pinecone_errors():
            result = self.index.query(top_k=k, vector=vector, namespace=self.namespace, include_metadata=True)
        hits = []
        for match in result.matches:
            meta = dict(match.metadata or {})
            document_id = meta.pop("document_id")
            chunk_index = int(meta.pop("chunk_index"))
            text = meta.pop("text")
            # The index uses cosine similarity (1 is identical); report distance like Chroma.
            hits.append(SearchHit(document_id, chunk_index, text, meta, 1 - match.score))
        return hits

    def stats(self):
        with pinecone_errors():
            return self.index.describe_index_stats()

    def count(self) -> int:
        """Chunks stored in this namespace. Pinecone's counts lag writes by a few seconds."""
        summary = self.stats().namespaces.get(self.namespace)
        return summary.vector_count if summary else 0

    def check(self) -> dict:
        """Confirm the index answers and has the embedding model's dimension, and describe it.

        Calls Pinecone only, not OpenAI, so it costs nothing.
        """
        started = time.perf_counter()
        stats = self.stats()
        if stats.dimension != EMBEDDING_DIMENSIONS:
            raise VectorStoreConfigError(
                f"The Pinecone index has dimension {stats.dimension}, but {EMBEDDING_MODEL} "
                f"makes vectors of {EMBEDDING_DIMENSIONS}. Create an index with dimension {EMBEDDING_DIMENSIONS}."
            )
        summary = stats.namespaces.get(self.namespace)
        return {
            "backend": self.backend,
            "index": self.index_name,
            "namespace": self.namespace,
            "dimension": stats.dimension,
            "embedding_model": EMBEDDING_MODEL,
            "chunks": summary.vector_count if summary else 0,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }


VectorStore = ChromaVectorStore | PineconeVectorStore


def open_collection(client, name: str = COLLECTION_NAME):
    # No embedding function on the collection: ChromaVectorStore passes its own
    # embeddings, so tests can swap in a fake embedder.
    return client.get_or_create_collection(name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})


def backend_name() -> str:
    return (os.getenv("VECTOR_STORE") or "chroma").strip().lower()


def require_env(*names: str) -> dict[str, str]:
    values = {name: (os.getenv(name) or "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise VectorStoreConfigError(f"VECTOR_STORE is {backend_name()}, but {', '.join(missing)} is not set.")
    return values


def open_embedder(api_key: str) -> OpenAIEmbedder:
    import openai

    return OpenAIEmbedder(openai.OpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT_SECONDS, max_retries=OPENAI_MAX_RETRIES))


def open_pinecone_store() -> PineconeVectorStore:
    from pinecone import Pinecone

    env = require_env("PINECONE_API_KEY", "PINECONE_INDEX_NAME", "OPENAI_API_KEY")
    size, overlap = chunk_settings()
    index_name = env["PINECONE_INDEX_NAME"]
    with pinecone_errors():
        # Looks up the index's host, so a wrong key or name fails here.
        index = Pinecone(api_key=env["PINECONE_API_KEY"]).index(name=index_name)
    namespace = (os.getenv("PINECONE_NAMESPACE") or "").strip() or DEFAULT_PINECONE_NAMESPACE
    store = PineconeVectorStore(index, open_embedder(env["OPENAI_API_KEY"]), namespace, index_name, size, overlap)
    store.check()  # fail now, not on the first upsert, if the dimension is wrong
    return store


def open_chroma_store() -> ChromaVectorStore:
    import chromadb
    from chromadb.config import Settings

    env = require_env("OPENAI_API_KEY")
    size, overlap = chunk_settings()
    path = os.getenv("CHROMA_DIR") or DEFAULT_CHROMA_DIR
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    return ChromaVectorStore(open_collection(client), open_embedder(env["OPENAI_API_KEY"]), size, overlap)


@cache
def get_store() -> VectorStore:
    """The app's store, chosen by VECTOR_STORE. Settings are read here, after .env loads.

    A failure isn't cached, so the next call tries again.
    """
    backend = backend_name()
    if backend == "pinecone":
        return open_pinecone_store()
    if backend == "chroma":
        return open_chroma_store()
    raise VectorStoreConfigError(f"VECTOR_STORE must be 'pinecone' or 'chroma', not {backend!r}.")


def check_vector_store() -> dict:
    """Health/debug check: connect to the configured store and report on it.

    Returns {"status": "ok", ...details} or {"status": "error", "detail": ...}.
    Never includes keys.
    """
    try:
        return {"status": "ok", **get_store().check()}
    except VectorStoreError as e:
        return {"status": "error", "backend": backend_name(), "detail": str(e)}
