"""Vector store for job postings: chunk, embed locally, store and search in Chroma.

Embeddings come from Chroma's bundled all-MiniLM-L6-v2 model, which runs on
this machine (ONNX, CPU). Anthropic has no embeddings API, and a local model
needs no extra key, costs nothing per call and keeps posting text on the server.
The model (about 80 MB) downloads on first use.
"""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import chromadb
from chromadb.config import Settings

# Where Chroma keeps its files (gitignored), unless CHROMA_DIR in .env says otherwise.
DEFAULT_CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "postings"
# MiniLM reads at most 256 word pieces, so chunks stay under ~200 words;
# the overlap keeps a sentence that straddles a boundary findable from both sides.
CHUNK_WORDS = 150
CHUNK_OVERLAP_WORDS = 30

# Metadata keys the store sets on every chunk, so callers can't use them.
RESERVED_METADATA_KEYS = frozenset({"doc_id", "chunk_index"})

# Returns one vector per text, as Chroma accepts them (lists or numpy arrays).
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]
Metadata = dict[str, str | int | float | bool]


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    """Split text into windows of `size` words, each sharing `overlap` words with the last."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    # Stop once a window reaches the end, so the last chunk isn't just overlap.
    return [" ".join(words[start : start + size]) for start in range(0, max(len(words) - overlap, 1), step)]


@dataclass
class SearchHit:
    doc_id: str
    chunk_index: int
    text: str
    metadata: Metadata
    distance: float  # cosine distance: 0 is identical, larger is less similar


class VectorStore:
    """Job-posting chunks in one Chroma collection, with embeddings made by `embed`."""

    def __init__(self, collection, embed: Embedder):
        self.collection = collection
        self.embed = embed

    def add_document(self, doc_id: str, text: str, metadata: Metadata | None = None) -> int:
        """Chunk, embed and store one document, replacing any earlier version of it.

        Returns the number of chunks stored.
        """
        metadata = metadata or {}
        reserved = RESERVED_METADATA_KEYS & metadata.keys()
        if reserved:
            raise ValueError(f"metadata keys {sorted(reserved)} are reserved")
        chunks = chunk_text(text)
        # Delete first: a shorter new version would otherwise leave old chunks behind.
        self.collection.delete(where={"doc_id": doc_id})
        if not chunks:
            return 0
        self.collection.add(
            ids=[f"{doc_id}:{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=self.embed(chunks),
            metadatas=[{**metadata, "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))],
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
            doc_id = meta.pop("doc_id")
            chunk_index = meta.pop("chunk_index")
            hits.append(SearchHit(doc_id, chunk_index, text, meta, distance))
        return hits

    def count(self) -> int:
        """Chunks stored across all documents."""
        return self.collection.count()


def open_collection(client, name: str = COLLECTION_NAME):
    # No embedding function on the collection: VectorStore passes its own
    # embeddings, so tests can swap in a fake embedder.
    return client.get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


@cache
def get_store() -> VectorStore:
    """The app's store, on disk in CHROMA_DIR, using the local MiniLM embedder."""
    # Read here, not at import, so it sees .env after main.py loads it.
    path = os.getenv("CHROMA_DIR") or DEFAULT_CHROMA_DIR
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    return VectorStore(open_collection(client), ONNXMiniLM_L6_V2())
