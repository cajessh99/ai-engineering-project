"""Score retrieval alone at several chunk sizes and retrieval modes: hit rate@k and MRR.

For each chunk setting it builds a throwaway in-memory Chroma index of the
documents in `--docs`, chunked by the app's own `chunk_text` and embedded with
the app's model (OpenAI text-embedding-3-small), then asks every question in
`--questions` and checks whether the expected document comes back:

    hit rate@k  share of questions whose expected document is in the top k chunks
    MRR@k       mean of 1/rank of the first chunk from that document (0 if absent)

Questions are a JSON list of {"question": ..., "expected_source": "<file name>"}.
Nothing is written to Pinecone or chroma_db/, and no Claude call is made. Each
question is embedded once and reused across settings, so a run costs a fraction
of a cent.

    python eval_retrieval.py --docs path/to/northwind-sample-docs
    python eval_retrieval.py --docs ... --settings 800:100 300:50 1500:200 -k 1 3 5 --out evals/results/run.json
    python eval_retrieval.py --docs ... --modes dense hybrid
    python eval_retrieval.py --docs ... --modes dense hybrid dense+rerank hybrid+rerank --settings 800:100

Only sample documents and job postings belong here, never profile.md.
"""

import argparse
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import hybrid
import rerank
import vector_store
from ingest_folder import IngestError, find_files
from vector_store import ChromaVectorStore, Embedder

DEFAULT_SETTINGS = ["800:100", "300:50"]
DEFAULT_KS = [1, 3, 5]
DEFAULT_MODES = ["dense"]
DEFAULT_QUESTIONS = Path(__file__).parent / "evals" / "northwind_questions.json"


@dataclass(frozen=True)
class ChunkSetting:
    size: int
    overlap: int

    @property
    def label(self) -> str:
        return f"{self.size}/{self.overlap}"


@dataclass
class Case:
    question: str
    expected_source: str


@dataclass
class QuestionResult:
    question: str
    expected_source: str
    rank: int | None  # 1-based rank of the first chunk from expected_source, None if not in the top max(k)
    retrieved_sources: list[str]


@dataclass
class SettingResult:
    mode: str  # retrieval mode: dense or hybrid
    chunk_size: int
    chunk_overlap: int
    chunks: int
    avg_chunk_chars: int
    scores: dict[str, dict[str, float]]  # "k=5" -> {"hit_rate": ..., "mrr": ...}
    questions: list[QuestionResult] = field(default_factory=list)


def parse_setting(text: str) -> ChunkSetting:
    size, sep, overlap = text.partition(":")
    try:
        setting = ChunkSetting(int(size), int(overlap) if sep else 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"chunk setting must look like 800:100, got {text!r}") from None
    if setting.size <= 0 or not 0 <= setting.overlap < setting.size:
        raise argparse.ArgumentTypeError(f"{text!r}: size must be positive and overlap in [0, size)")
    return setting


def load_cases(path: Path) -> list[Case]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Case(item["question"], item["expected_source"]) for item in raw]


class CachingEmbedder:
    """Wraps an embedder so a text is only embedded once per run (the questions repeat per setting)."""

    def __init__(self, embed: Embedder):
        self.embed = embed
        self.cache: dict[str, Sequence[float]] = {}
        self.texts_embedded = 0

    def __call__(self, texts: list[str]) -> list[Sequence[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            for text, vector in zip(missing, self.embed(missing)):
                self.cache[text] = vector
            self.texts_embedded += len(missing)
        return [self.cache[t] for t in texts]


def build_store(docs: list[Path], setting: ChunkSetting, embed: Embedder) -> ChromaVectorStore:
    """An in-memory store holding `docs`, chunked at `setting`, the way /ingest stores them."""
    import chromadb
    from chromadb.config import Settings

    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    # A unique name: EphemeralClient instances in one process share their collections.
    collection = vector_store.open_collection(client, f"eval-{setting.size}-{setting.overlap}-{uuid.uuid4().hex[:8]}")
    store = ChromaVectorStore(collection, embed, setting.size, setting.overlap)
    for path in docs:
        store.add_document(path.stem, path.read_text(encoding="utf-8"), {"source": path.name})
    return store


def first_rank(sources: list[str], expected: str) -> int | None:
    return sources.index(expected) + 1 if expected in sources else None


def score(results: list[QuestionResult], k: int) -> dict[str, float]:
    ranks = [r.rank if r.rank is not None and r.rank <= k else None for r in results]
    n = len(results) or 1
    return {
        "hit_rate": round(sum(rank is not None for rank in ranks) / n, 4),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / n, 4),
    }


# Returns the ranked sources for one question.
Searcher = Callable[[str, int], list[str]]


# The API's retrieval options: dense or hybrid, each with or without reranking.
MODES = [*hybrid.MODES, *(f"{mode}+rerank" for mode in hybrid.MODES)]


def searcher(store: ChromaVectorStore, mode: str, scorer: rerank.Scorer | None = None) -> Searcher:
    """Ranked sources for a question, retrieved the way the API does for `mode`.

    "<mode>+rerank" retrieves `hybrid.candidates(k)` chunks by <mode>, then keeps
    the `k` that `scorer` (Pinecone's rerank model by default) rates highest.
    """
    base, _, suffix = mode.partition("+")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if base == "hybrid":
        keyword_index = hybrid.BM25Index(store.all_chunks())
        retrieve = lambda question, n: hybrid.hybrid_search(store, keyword_index, question, n)  # noqa: E731
    else:
        retrieve = store.search
    if suffix == "rerank":
        scorer = scorer or rerank.get_reranker()

        def search(question: str, k: int) -> list[str]:
            n = hybrid.candidates(k)
            # The same candidates /ask reranks: hybrid at the depth of a k search.
            pool = (
                hybrid.hybrid_search(store, keyword_index, question, n, depth=n)
                if base == "hybrid"
                else store.search(question, n)
            )
            hits = rerank.rerank(pool, question, k, scorer)
            return [hit.metadata["source"] for hit in hits]

        return search
    return lambda question, k: [hit.metadata["source"] for hit in retrieve(question, k)]


def evaluate_setting(
    docs: list[Path], cases: list[Case], setting: ChunkSetting, ks: list[int], embed: Embedder,
    modes: list[str] = DEFAULT_MODES, scorer: rerank.Scorer | None = None,
) -> list[SettingResult]:
    """One result per mode, all from one index built at `setting`."""
    store = build_store(docs, setting, embed)
    return [evaluate_mode(store, cases, setting, ks, mode, scorer) for mode in modes]


def evaluate_mode(
    store: ChromaVectorStore, cases: list[Case], setting: ChunkSetting, ks: list[int], mode: str,
    scorer: rerank.Scorer | None = None,
) -> SettingResult:
    stored = store.collection.get(include=["documents"])["documents"]
    search = searcher(store, mode, scorer)
    k_max = max(ks)
    questions = []
    for case in cases:
        sources = search(case.question, k_max)
        questions.append(QuestionResult(case.question, case.expected_source, first_rank(sources, case.expected_source), sources))
    return SettingResult(
        mode=mode,
        chunk_size=setting.size,
        chunk_overlap=setting.overlap,
        chunks=len(stored),
        avg_chunk_chars=round(sum(map(len, stored)) / len(stored)) if stored else 0,
        scores={f"k={k}": score(questions, k) for k in ks},
        questions=questions,
    )


def results_table(results: list[SettingResult], ks: list[int]) -> str:
    """A Markdown table: one row per setting, hit rate and MRR at each k."""
    header = "| mode | chunk size/overlap | chunks | avg chars | " + " | ".join(f"hit@{k} | MRR@{k}" for k in ks) + " |"
    divider = "|" + "---|" * (4 + 2 * len(ks))
    rows = []
    for r in results:
        cells = [r.mode, f"{r.chunk_size}/{r.chunk_overlap}", str(r.chunks), str(r.avg_chunk_chars)]
        for k in ks:
            s = r.scores[f"k={k}"]
            cells += [f"{s['hit_rate']:.0%}", f"{s['mrr']:.3f}"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def misses(result: SettingResult, k: int) -> list[QuestionResult]:
    return [q for q in result.questions if q.rank is None or q.rank > k]


def main(argv: list[str] | None = None, embed: Embedder | None = None, scorer: rerank.Scorer | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval at several chunk sizes (hit rate@k, MRR).")
    parser.add_argument("--docs", type=Path, required=True, help="Folder of .txt/.md documents to index.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="JSON list of question/expected_source.")
    parser.add_argument("--settings", nargs="+", type=parse_setting, default=[parse_setting(s) for s in DEFAULT_SETTINGS],
                        metavar="SIZE:OVERLAP", help=f"Chunk settings to compare (default {' '.join(DEFAULT_SETTINGS)}).")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES,
                        help="Retrieval modes to compare (default dense). The +rerank modes call "
                             "Pinecone's rerank model once per question and need PINECONE_API_KEY.")
    parser.add_argument("-k", nargs="+", type=int, default=DEFAULT_KS, help=f"Cutoffs to score at (default {DEFAULT_KS}).")
    parser.add_argument("--out", type=Path, help="Also save the scores and per-question ranks as JSON.")
    args = parser.parse_args(argv)

    if any(k < 1 for k in args.k):
        parser.error("-k values must be at least 1")
    ks = sorted(set(args.k))
    try:
        docs = find_files(args.docs, ["*.txt", "*.md"])
    except IngestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not docs:
        print(f"error: no .txt or .md files in {args.docs}", file=sys.stderr)
        return 2
    cases = load_cases(args.questions)
    known = {p.name for p in docs}
    unknown = sorted({c.expected_source for c in cases} - known)
    if unknown:
        print(f"error: expected_source not among the documents: {unknown}", file=sys.stderr)
        return 2

    needs_reranker = scorer is None and any(m.endswith("+rerank") for m in args.modes)
    if embed is None or needs_reranker:
        from dotenv import load_dotenv

        load_dotenv()  # OPENAI_API_KEY, and PINECONE_API_KEY for the rerank model
    if embed is None:
        try:
            embed = vector_store.open_embedder(vector_store.require_env("OPENAI_API_KEY")["OPENAI_API_KEY"])
        except vector_store.VectorStoreError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    caching = CachingEmbedder(embed)

    print(f"{len(docs)} documents, {len(cases)} questions, model {vector_store.EMBEDDING_MODEL}\n")
    try:
        results = [r for s in args.settings for r in evaluate_setting(docs, cases, s, ks, caching, args.modes, scorer)]
    except vector_store.VectorStoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(results_table(results, ks))

    k_report = max(ks)
    for r in results:
        missed = misses(r, k_report)
        if missed:
            print(f"\nMissed by {r.mode} at {r.chunk_size}/{r.chunk_overlap}, k={k_report}:")
            for q in missed:
                print(f"  - {q.question}  (expected {q.expected_source}, got {q.retrieved_sources[:k_report]})")
    print(f"\nTexts embedded: {caching.texts_embedded}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": vector_store.EMBEDDING_MODEL,
            "documents": sorted(known),
            "questions_file": args.questions.name,
            "ks": ks,
            "results": [asdict(r) for r in results],
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
