"""Hybrid retrieval: BM25 keyword search fused with embedding search.

Embeddings match meaning; BM25 matches the words themselves, which helps with
exact terms (product codes, policy numbers, "injuries") that a long chunk's
embedding can dilute. `hybrid_search` runs both, then merges the two rankings
with reciprocal rank fusion (RRF): each chunk scores sum(1 / (RRF_K + rank))
over the rankings it appears in, so a chunk near the top of either list ranks
well, and one near the top of both ranks best. RRF uses only ranks, so BM25
scores and cosine similarities never need to be put on one scale.

The BM25 index is built in memory from every chunk in the store (see
`KeywordIndexCache`). That suits a corpus of hundreds or a few thousand chunks,
such as this project's postings. A much larger one would want the store's own
keyword search instead: Pinecone offers BM25 on a field declared with
`full_text_search`, which needs an index created with that schema.
"""

import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable

from vector_store import SearchFilter, SearchHit

# Standard BM25 parameters: k1 caps how much repeating a term helps, b how much
# long chunks are penalized.
BM25_K1 = 1.5
BM25_B = 0.75
# The usual RRF constant: larger values flatten the gap between ranks.
RRF_K = 60
# Each ranking contributes this many candidates (at least), before fusion picks the top k.
MIN_CANDIDATES = 20
CANDIDATES_PER_RESULT = 4
# How long a loaded keyword index is trusted. Pinecone applies writes a few
# seconds late and another process may write too, so the index is reloaded
# after this even without an /ingest here.
KEYWORD_INDEX_TTL_SECONDS = 60.0

MODES = ("dense", "hybrid")

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before being but by can could did do does
    for from had has have how i if in into is it its may me might must my no not of on or our out over
    shall should so than that the their them then there these they this to under up us was we were what
    when where which while who why will with would you your""".split()
)
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def normalize(word: str) -> str:
    """Fold common plurals, so "injuries" matches "injury" and "devices" matches "device"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercased words, without stopwords or possessive 's, plurals folded."""
    words = (w.removesuffix("'s") for w in WORD.findall(text.lower()))
    return [normalize(w) for w in words if w not in STOPWORDS]


def matches(hit: SearchHit, filter: SearchFilter | None) -> bool:
    """Whether a chunk passes an exact-match metadata filter, as the stores apply it."""
    if not filter:
        return True
    fields = {**hit.metadata, "document_id": hit.document_id, "chunk_index": hit.chunk_index}
    return all(key in fields and fields[key] == value for key, value in filter.items())


class BM25Index:
    """Okapi BM25 over a fixed list of chunks."""

    def __init__(self, chunks: list[SearchHit], k1: float = BM25_K1, b: float = BM25_B):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if chunks else 0.0
        document_frequency = Counter(term for tc in self.term_counts for term in tc)
        n = len(chunks)
        # Lucene's IDF: always positive, even for a term in most chunks.
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def score(self, query_terms: list[str], i: int) -> float:
        tc, length = self.term_counts[i], self.lengths[i]
        total = 0.0
        for term in query_terms:
            freq = tc.get(term, 0)
            if freq:
                norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
                total += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return total

    def search(self, query: str, k: int, filter: SearchFilter | None = None) -> list[tuple[SearchHit, float]]:
        """The `k` best-scoring chunks matching `filter`, best first. Chunks sharing no term are left out."""
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        scored = [
            (chunk, s)
            for i, chunk in enumerate(self.chunks)
            if matches(chunk, filter) and (s := self.score(terms, i)) > 0
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class KeywordIndexCache:
    """One BM25 index of the whole store, reloaded when stale.

    `load` returns every chunk in the store. The index is rebuilt on first use,
    after `invalidate()` (called after /ingest), and once it is older than
    `ttl` seconds. Thread-safe: /ask and /ingest run in worker threads.
    """

    def __init__(self, load: Callable[[], list[SearchHit]], ttl: float = KEYWORD_INDEX_TTL_SECONDS, clock=time.monotonic):
        self.load = load
        self.ttl = ttl
        self.clock = clock
        self.lock = threading.Lock()
        self.index: BM25Index | None = None
        self.loaded_at = 0.0

    def invalidate(self) -> None:
        with self.lock:
            self.index = None

    def get(self) -> BM25Index:
        with self.lock:
            if self.index is None or self.clock() - self.loaded_at > self.ttl:
                self.index = BM25Index(self.load())
                self.loaded_at = self.clock()
            return self.index


def candidates(k: int) -> int:
    return max(MIN_CANDIDATES, k * CANDIDATES_PER_RESULT)


def chunk_key(hit: SearchHit) -> tuple[str, int]:
    return hit.document_id, hit.chunk_index


def rrf_fuse(dense: list[SearchHit], keyword: list[tuple[SearchHit, float]], k: int) -> list[SearchHit]:
    """Merge the two rankings by reciprocal rank fusion and return the top `k`.

    Each returned hit keeps its dense distance when the dense search found it
    (None when only BM25 did) and carries its `keyword_score` (None when BM25
    didn't match it) and `fused_score`. Ties keep the dense order.
    """
    fused: dict[tuple[str, int], SearchHit] = {}
    scores: Counter = Counter()
    for rank, hit in enumerate(dense, start=1):
        fused[chunk_key(hit)] = hit
        scores[chunk_key(hit)] += 1 / (RRF_K + rank)
    for rank, (hit, keyword_score) in enumerate(keyword, start=1):
        key = chunk_key(hit)
        if key in fused:
            fused[key].keyword_score = keyword_score
        else:
            fused[key] = SearchHit(hit.document_id, hit.chunk_index, hit.text, dict(hit.metadata), None, keyword_score)
        scores[key] += 1 / (RRF_K + rank)
    order = sorted(fused, key=lambda key: scores[key], reverse=True)  # stable: dense order breaks ties
    top = [fused[key] for key in order[:k]]
    for hit in top:
        hit.fused_score = round(scores[chunk_key(hit)], 6)
    return top


def hybrid_search(
    store,
    keyword_index: BM25Index,
    query: str,
    k: int,
    filter: SearchFilter | None = None,
    depth: int | None = None,
) -> list[SearchHit]:
    """The top `k` chunks for `query` by fused embedding and BM25 rankings, among those matching `filter`.

    Each ranking contributes `depth` candidates (default `candidates(k)`). The
    fused order depends on that depth, so to get more results that start with
    exactly the top `k'` of a smaller search, pass that search's depth:
    `hybrid_search(..., k=20, depth=candidates(5))` begins with `hybrid_search(..., k=5)`.
    Reranking relies on this, so its fallback matches a search without rerank.
    """
    n = max(k, depth if depth is not None else candidates(k))
    dense = store.search(query, n, filter)
    keyword = keyword_index.search(query, n, filter)
    return rrf_fuse(dense, keyword, k)
