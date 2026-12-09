"""Score retrieval alone at several chunk sizes and retrieval modes: hit rate@k and MRR.

For each chunk setting it builds a throwaway in-memory Chroma index of the
documents in `--docs`, chunked by the app's own `chunk_text` and embedded with
the app's model (OpenAI text-embedding-3-small), then asks every question in
`--questions` and scores what comes back at two levels:

    document level  a hit when any chunk of the expected document is in the top k
    answer level    a hit when a top-k chunk contains the answer itself (expected_text)

    hit rate@k  share of questions with a hit in the top k
    MRR@k       mean of 1/rank of the first hit (0 if none in the top k)

The answer level is the one that matters for /ask: Claude can only answer from a
chunk that holds the answer, and a different chunk of the right document doesn't
help. The document level is kept to compare with earlier runs.

Questions are a JSON list of

    {"question": "...", "expected_source": "<file name>",
     "expected_text": "<a short verbatim snippet of the answer>" or ["<snippet>", "<alternative>"],
     "coverage": "full" or "partial"}

`expected_text` matches ignoring case and whitespace (documents wrap lines
mid-sentence), and each snippet must appear in its `expected_source`, or the run
stops. A question without `expected_text` counts only at the document level.
`coverage: partial` marks a question the documents answer only in part; it is
reported, not scored differently.

Nothing is written to Pinecone or chroma_db/, and no Claude call is made. Each
question is embedded once and reused across settings, so a run costs a fraction
of a cent (rerank modes add one Pinecone rerank call per question).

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
from vector_store import ChromaVectorStore, Embedder, SearchHit

DEFAULT_SETTINGS = ["800:100", "300:50"]
DEFAULT_KS = [1, 3, 5]
DEFAULT_MODES = ["dense"]
DEFAULT_QUESTIONS = Path(__file__).parent / "evals" / "northwind_questions.json"
LEVELS = ("document", "answer")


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
    expected_text: list[str] = field(default_factory=list)  # any one of these snippets is the answer
    coverage: str = "full"


@dataclass
class QuestionResult:
    question: str
    expected_source: str
    rank: int | None  # 1-based rank of the first chunk from expected_source, None if not in the top max(k)
    retrieved_sources: list[str]
    # 1-based rank of the first chunk containing expected_text; None if none in the top max(k) or unlabeled.
    answer_rank: int | None = None
    retrieved_chunks: list[str] = field(default_factory=list)  # "document_id:chunk_index", best first
    labeled: bool = False  # has expected_text, so it counts at the answer level


@dataclass
class SettingResult:
    mode: str  # retrieval mode: dense, hybrid, dense+rerank or hybrid+rerank
    chunk_size: int
    chunk_overlap: int
    chunks: int
    avg_chunk_chars: int
    # "k=5" -> {"hit_rate", "mrr"} (document level) and {"answer_hit_rate", "answer_mrr"}
    scores: dict[str, dict[str, float]]
    questions: list[QuestionResult] = field(default_factory=list)
    # Questions whose answer snippet no single chunk contains at this setting (split across chunks).
    answer_split: list[str] = field(default_factory=list)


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
    cases = []
    for item in raw:
        expected = item.get("expected_text") or []
        if isinstance(expected, str):
            expected = [expected]
        cases.append(Case(item["question"], item["expected_source"], list(expected), item.get("coverage", "full")))
    return cases


def normalize(text: str) -> str:
    """Lowercased, with every run of whitespace as one space: documents wrap lines mid-sentence."""
    return " ".join(text.split()).lower()


def contains_answer(text: str, snippets: list[str]) -> bool:
    flat = normalize(text)
    return any(normalize(snippet) in flat for snippet in snippets)


def check_labels(docs: list[Path], cases: list[Case]) -> list[str]:
    """Problems with the answer labels: a snippet that isn't in its expected document."""
    texts = {path.name: normalize(path.read_text(encoding="utf-8")) for path in docs}
    problems = []
    for case in cases:
        for snippet in case.expected_text:
            if normalize(snippet) not in texts.get(case.expected_source, ""):
                problems.append(f"{case.question!r}: {snippet!r} is not in {case.expected_source}")
    return problems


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


def first_answer_rank(hits: list[SearchHit], case: Case) -> int | None:
    """Rank of the first hit from the expected document that contains the answer snippet."""
    if not case.expected_text:
        return None
    for rank, hit in enumerate(hits, start=1):
        if hit.metadata.get("source") == case.expected_source and contains_answer(hit.text, case.expected_text):
            return rank
    return None


def rank_scores(ranks: list[int | None], k: int, n: int) -> tuple[float, float]:
    within = [rank for rank in ranks if rank is not None and rank <= k]
    n = n or 1
    return round(len(within) / n, 4), round(sum(1 / rank for rank in within) / n, 4)


def score(results: list[QuestionResult], k: int) -> dict[str, float]:
    hit_rate, mrr = rank_scores([r.rank for r in results], k, len(results))
    labeled = [r for r in results if r.labeled]
    answer_hit_rate, answer_mrr = rank_scores([r.answer_rank for r in labeled], k, len(labeled))
    return {"hit_rate": hit_rate, "mrr": mrr, "answer_hit_rate": answer_hit_rate, "answer_mrr": answer_mrr}


def split_answers(stored: list[str], cases: list[Case]) -> list[str]:
    """Labeled questions whose answer no single stored chunk contains."""
    flat = [normalize(text) for text in stored]
    return [
        case.question
        for case in cases
        if case.expected_text and not any(normalize(s) in chunk for s in case.expected_text for chunk in flat)
    ]


# Returns the top hits for one question.
Searcher = Callable[[str, int], list[SearchHit]]


# The API's retrieval options: dense or hybrid, each with or without reranking.
MODES = [*hybrid.MODES, *(f"{mode}+rerank" for mode in hybrid.MODES)]


def searcher(store: ChromaVectorStore, mode: str, scorer: rerank.Scorer | None = None) -> Searcher:
    """The top hits for a question, retrieved the way the API does for `mode`.

    "<mode>+rerank" retrieves `hybrid.candidates(k)` chunks by <mode>, then keeps
    the `k` that `scorer` (Pinecone's rerank model by default) rates highest.
    """
    base, _, suffix = mode.partition("+")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    keyword_index = hybrid.BM25Index(store.all_chunks()) if base == "hybrid" else None
    if suffix == "rerank":
        scorer = scorer or rerank.get_reranker()

        def search(question: str, k: int) -> list[SearchHit]:
            n = hybrid.candidates(k)
            # The same candidates /ask reranks: hybrid at the depth of a k search.
            pool = (
                hybrid.hybrid_search(store, keyword_index, question, n, depth=n)
                if keyword_index is not None
                else store.search(question, n)
            )
            return rerank.rerank(pool, question, k, scorer)

        return search
    if keyword_index is not None:
        return lambda question, k: hybrid.hybrid_search(store, keyword_index, question, k)
    return store.search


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
        hits = search(case.question, k_max)
        sources = [hit.metadata["source"] for hit in hits]
        questions.append(
            QuestionResult(
                question=case.question,
                expected_source=case.expected_source,
                rank=first_rank(sources, case.expected_source),
                retrieved_sources=sources,
                answer_rank=first_answer_rank(hits, case),
                retrieved_chunks=[f"{hit.document_id}:{hit.chunk_index}" for hit in hits],
                labeled=bool(case.expected_text),
            )
        )
    return SettingResult(
        mode=mode,
        chunk_size=setting.size,
        chunk_overlap=setting.overlap,
        chunks=len(stored),
        avg_chunk_chars=round(sum(map(len, stored)) / len(stored)) if stored else 0,
        scores={f"k={k}": score(questions, k) for k in ks},
        questions=questions,
        answer_split=split_answers(stored, cases),
    )


def results_table(results: list[SettingResult], ks: list[int], level: str = "document") -> str:
    """A Markdown table: one row per mode and setting, hit rate and MRR at each k, at `level`."""
    hit_key, mrr_key = ("hit_rate", "mrr") if level == "document" else ("answer_hit_rate", "answer_mrr")
    header = "| mode | chunk size/overlap | chunks | avg chars | " + " | ".join(f"hit@{k} | MRR@{k}" for k in ks) + " |"
    divider = "|" + "---|" * (4 + 2 * len(ks))
    rows = []
    for r in results:
        cells = [r.mode, f"{r.chunk_size}/{r.chunk_overlap}", str(r.chunks), str(r.avg_chunk_chars)]
        for k in ks:
            s = r.scores[f"k={k}"]
            cells += [f"{s[hit_key]:.0%}", f"{s[mrr_key]:.3f}"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def misses(result: SettingResult, k: int, level: str = "document") -> list[QuestionResult]:
    if level == "answer":
        return [q for q in result.questions if q.labeled and (q.answer_rank is None or q.answer_rank > k)]
    return [q for q in result.questions if q.rank is None or q.rank > k]


def main(argv: list[str] | None = None, embed: Embedder | None = None, scorer: rerank.Scorer | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval at several chunk sizes (hit rate@k, MRR).")
    parser.add_argument("--docs", type=Path, required=True, help="Folder of .txt/.md documents to index.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS,
                        help="JSON list of question, expected_source and expected_text.")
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
    problems = check_labels(docs, cases)
    if problems:
        print("error: answer labels that don't match their documents:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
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

    labeled = sum(bool(c.expected_text) for c in cases)
    partial = sum(c.coverage == "partial" for c in cases)
    print(f"{len(docs)} documents, {len(cases)} questions ({labeled} with answer labels, {partial} partly answered "
          f"by the docs), model {vector_store.EMBEDDING_MODEL}\n")
    try:
        results = [r for s in args.settings for r in evaluate_setting(docs, cases, s, ks, caching, args.modes, scorer)]
    except vector_store.VectorStoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("Document level (any chunk of the expected document):\n")
    print(results_table(results, ks, "document"))
    if labeled:
        print("\nAnswer level (a chunk containing the answer):\n")
        print(results_table(results, ks, "answer"))

    k_report = max(ks)
    level = "answer" if labeled else "document"
    reported_splits = set()
    for r in results:
        setting = (r.chunk_size, r.chunk_overlap)
        if r.answer_split and setting not in reported_splits:
            reported_splits.add(setting)
            print(f"\nAt {r.chunk_size}/{r.chunk_overlap}, no single chunk holds the whole answer to:")
            for question in r.answer_split:
                print(f"  - {question}")
        missed = misses(r, k_report, level)
        if missed:
            print(f"\nMissed at the {level} level by {r.mode} at {r.chunk_size}/{r.chunk_overlap}, k={k_report}:")
            for q in missed:
                where = (
                    f"document retrieved at rank {q.rank}, but not the answer chunk"
                    if q.rank and level == "answer"
                    else "document not retrieved"
                )
                print(f"  - {q.question}  ({where}; got {q.retrieved_chunks[:k_report]})")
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
