"""Batch ingest: send every matching file in a folder to POST /ingest.

Each file becomes one document. Its `document_id` is the file name without the
extension and its `source` is the file name, so `doc1_handbook.txt` is stored as
`doc1_handbook`. Ingesting a folder again replaces those documents instead of
duplicating them.

It goes through the API rather than writing to the vector store directly, so
FastAPI stays the one place that chunks, embeds and stores, and the same command
works against a local server or the live Render URL:

    python ingest_folder.py path/to/docs                       # local server
    python ingest_folder.py path/to/docs --api https://ask-api-tyer.onrender.com
    python ingest_folder.py path/to/docs --glob "*.md" --dry-run

Only job postings and sample documents belong in the store: `profile.md` and
`.env` files are always skipped, whatever the pattern (see CLAUDE.md).
Uses only the standard library, so it needs no extra packages.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_API = "http://127.0.0.1:8000"
DEFAULT_GLOBS = ["*.txt", "*.md"]
# Render's free plan sleeps when idle; the first request can take close to a minute.
DEFAULT_TIMEOUT_S = 120
# Personal data never goes to /ingest, even if a pattern matches it.
NEVER_INGEST = {"profile.md", ".env"}
SKIPPED_BY_DEFAULT = {"readme.md"}

# Sends one /ingest request body and returns the parsed JSON response.
Poster = Callable[[dict], dict]


class IngestError(Exception):
    """A file /ingest rejected or couldn't be reached for."""


@dataclass
class FileResult:
    path: Path
    document_id: str
    chunks: int | None = None
    error: str | None = None
    seconds: float = 0.0


def find_files(folder: Path, globs: list[str], include_readme: bool = False) -> list[Path]:
    """Files in `folder` (not subfolders) matching any glob, sorted by name, minus excluded ones."""
    if not folder.is_dir():
        raise IngestError(f"{folder} is not a folder.")
    skipped = NEVER_INGEST | (set() if include_readme else SKIPPED_BY_DEFAULT)
    found = {path for pattern in globs for path in folder.glob(pattern) if path.is_file()}
    return sorted(
        (path for path in found if path.name.lower() not in skipped and not path.name.startswith(".env")),
        key=lambda path: path.name,
    )


def request_body(path: Path, extra_metadata: dict[str, str] | None = None) -> dict:
    text = path.read_text(encoding="utf-8")
    return {
        "document_id": path.stem,
        "text": text,
        "metadata": {**(extra_metadata or {}), "source": path.name},
    }


def http_poster(api: str, timeout: float = DEFAULT_TIMEOUT_S) -> Poster:
    """A Poster that sends the body to `{api}/ingest`."""
    url = api.rstrip("/") + "/ingest"

    def post(body: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise IngestError(f"HTTP {e.code}: {api_detail(e)}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            reason = getattr(e, "reason", e)
            raise IngestError(f"could not reach {url}: {reason}") from e

    return post


def api_detail(error: urllib.error.HTTPError) -> str:
    """FastAPI's `detail` message from an error response, or the raw body."""
    raw = error.read().decode("utf-8", errors="replace")
    try:
        detail = json.loads(raw).get("detail", raw)
    except (json.JSONDecodeError, AttributeError):
        detail = raw
    return detail if isinstance(detail, str) else json.dumps(detail)


def ingest_files(paths: list[Path], post: Poster, extra_metadata: dict[str, str] | None = None) -> list[FileResult]:
    """Ingest each file in turn. A failure is recorded and the rest still run."""
    results = []
    for path in paths:
        result = FileResult(path=path, document_id=path.stem)
        started = time.perf_counter()
        try:
            response = post(request_body(path, extra_metadata))
            result.chunks = int(response["chunks_indexed"])
        except (IngestError, OSError, UnicodeDecodeError, KeyError, ValueError) as e:
            result.error = str(e) or type(e).__name__
        result.seconds = time.perf_counter() - started
        results.append(result)
    return results


def parse_metadata(pairs: list[str]) -> dict[str, str]:
    """`["tag=policy", "company=Northwind"]` -> `{"tag": "policy", "company": "Northwind"}`."""
    metadata = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise IngestError(f"--meta expects key=value, got {pair!r}.")
        if key.strip() == "source":
            raise IngestError("--meta can't set source: it is always the file name.")
        metadata[key.strip()] = value.strip()
    return metadata


def main(argv: list[str] | None = None, post: Poster | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send every matching file in a folder to POST /ingest.")
    parser.add_argument("folder", type=Path, help="Folder of documents (subfolders are not searched).")
    parser.add_argument("--api", default=DEFAULT_API, help=f"API base URL (default {DEFAULT_API}).")
    parser.add_argument(
        "--glob",
        action="append",
        help="File pattern; repeat for more. Default: *.txt and *.md.",
    )
    parser.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Metadata stored with every chunk, e.g. --meta tag=policy. Repeat for more.",
    )
    parser.add_argument("--include-readme", action="store_true", help="Also ingest README.md (skipped by default).")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Seconds to wait per file.")
    parser.add_argument("--dry-run", action="store_true", help="List the files and document IDs, send nothing.")
    args = parser.parse_args(argv)

    try:
        metadata = parse_metadata(args.meta)
        paths = find_files(args.folder, args.glob or DEFAULT_GLOBS, args.include_readme)
    except IngestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not paths:
        print(f"No files in {args.folder} match {args.glob or DEFAULT_GLOBS}.", file=sys.stderr)
        return 2

    if args.dry_run:
        for path in paths:
            print(f"{path.stem:<32} {path.name}")
        print(f"{len(paths)} files would be sent to {args.api.rstrip('/')}/ingest")
        return 0

    print(f"Ingesting {len(paths)} files into {args.api.rstrip('/')}/ingest")
    results = ingest_files(paths, post or http_poster(args.api, args.timeout), metadata)
    for r in results:
        outcome = f"{r.chunks} chunks" if r.error is None else f"FAILED: {r.error}"
        print(f"  {r.document_id:<32} {outcome:<12} {r.seconds:5.1f}s")

    failed = [r for r in results if r.error is not None]
    total_chunks = sum(r.chunks or 0 for r in results)
    print(f"{len(results) - len(failed)} of {len(results)} files indexed, {total_chunks} chunks.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
