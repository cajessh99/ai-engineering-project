import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import cache
from typing import Annotated, Literal

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError, model_validator

import hybrid
import rerank as reranking
import vector_store
from costs import estimate_cost_usd, usage_summary

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional FRONTEND_ORIGINS) from .env

# Haiku is the fastest, lowest-cost Claude model; see MODEL_CHOICE.md.
MODEL = "claude-haiku-5-5"
# Streaming avoids HTTP timeouts, so the model gets room for long answers.
MAX_TOKENS = 64000
EFFORT = "medium"
MAX_QUESTION_CHARS = 4000
# Limits on the earlier turns a chat sends back with each question.
MAX_HISTORY_TURNS = 100
MAX_TURN_CHARS = 100_000
MAX_HISTORY_CHARS = 400_000
# With streaming this is the longest wait between chunks, not for the whole answer.
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2
# Browser origins allowed to call the API (comma-separated in .env to override).
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in (os.getenv("FRONTEND_ORIGINS") or "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

# A JSON answer that fails validation is asked for again this many times.
VALIDATION_RETRIES = 1
# force_bad's first attempt drops the JSON schema and adds this instruction,
# so the answer comes back malformed and the guardrail has something to catch.
BAD_OUTPUT_INSTRUCTION = (
    "Reply with ONLY a JSON object with the keys answer, confidence and sources_needed. "
    "Set confidence to the string 'very high'."
)

# Limits on one POST /ingest call.
MAX_DOCUMENT_CHARS = 100_000
MAX_DOCUMENT_ID_CHARS = 200
# Chunks GET /debug/retrieve returns by default, and at most.
DEFAULT_RETRIEVE_K = 5
# Most metadata conditions one filter may hold.
MAX_FILTER_KEYS = 10
MAX_RETRIEVE_K = 20

# Chunks /ask retrieves for each question and puts in the prompt.
ASK_RETRIEVE_K = 5
# What Claude must say when the retrieved chunks don't answer the question.
# Fixed wording, so evals can count refusals by matching it.
INSUFFICIENT_CONTEXT_ANSWER = "I don't have enough information to answer that."
# The grounding prompt: sent as the last user turn in place of the bare question.
# Partial answers get their own rule: with only "answer or refuse", Claude flipped
# between the two from run to run on questions the context answers in part.
GROUNDING_TEMPLATE = """Answer using ONLY the context below. Do not use outside knowledge.
If the context answers only part of the question, answer that part, cite it, and say
plainly what the context doesn't cover.
If nothing in the context answers any part of the question, say exactly:
"{insufficient}"
Cite the document_id of each chunk you used.
End every answer with a last line listing the chunks you used:
Sources: <document_id>:<chunk>, <document_id>:<chunk>
If you used no chunks, end with:
Sources: none

Context:
{retrieved_chunks}

Question: {question}"""
# A "Sources:" line Claude wrote at the end of a JSON answer (with any Markdown bold),
# replaced by one built from the answer's `sources` field.
SOURCES_LINE = re.compile(r"^\W*sources\W*:", re.IGNORECASE)
# Shown as the context when retrieval finds nothing, so Claude says it can't answer.
NO_CHUNKS_CONTEXT = "(No chunks were retrieved.)"

# Stop reasons that mean the answer was cut off before Claude finished it.
TRUNCATED_STOP_REASONS = {"max_tokens", "model_context_window_exceeded"}

# Uvicorn's logger, so these lines show up in the server output.
# Log request metadata only (model, tokens, timing, cost), never prompt text.
logger = logging.getLogger("uvicorn.error")


class DropQueryStrings(logging.Filter):
    """Strip query strings from uvicorn's access log lines.

    GET /debug/retrieve takes the question as ?q=..., and the access log
    would otherwise record it in full.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn's access record args: (client, method, path, http_version, status)
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            record.args = (*args[:2], args[2].split("?", 1)[0], *args[3:])
        return True


logging.getLogger("uvicorn.access").addFilter(DropQueryStrings())

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


RetrievalMode = Literal["dense", "hybrid"]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(min_length=1, max_length=MAX_TURN_CHARS)]


class AskRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS),
    ]
    # Earlier turns of the conversation, oldest first: user, assistant, user, ...
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    # False: one JSON answer. True: the answer streamed as server-sent events (the chat UI).
    stream: bool = False
    # Guardrail demo: the first attempt asks Claude for output that breaks the
    # schema, so validation rejects it and the retry returns a valid answer.
    force_bad: bool = False
    # Optional: retrieve only chunks whose metadata matches every key, such as
    # {"source": "doc3_security.txt"} or {"company": "Acme"}.
    filter: vector_store.SearchFilter = Field(default_factory=dict, max_length=MAX_FILTER_KEYS)
    # "dense": embedding search only. "hybrid": embedding search fused with BM25
    # keyword search, which catches exact terms a long chunk's embedding dilutes.
    retrieval: RetrievalMode = "dense"
    # Retrieve more candidates, then reorder them with a rerank model and keep the best.
    rerank: bool = False

    @model_validator(mode="after")
    def check_history(self):
        vector_store.check_filter(self.filter)
        if self.force_bad and self.stream:
            raise ValueError("force_bad works only for JSON answers, not with stream")
        for i, turn in enumerate(self.history):
            expected = "user" if i % 2 == 0 else "assistant"
            if turn.role != expected:
                raise ValueError(f"history[{i}] must have role '{expected}'")
        if self.history and self.history[-1].role != "assistant":
            raise ValueError("history must end with an assistant turn")
        if sum(len(t.content) for t in self.history) > MAX_HISTORY_CHARS:
            raise ValueError(f"history is longer than {MAX_HISTORY_CHARS} characters")
        return self

    def messages(self, context: str, extra_instruction: str | None = None) -> list[dict]:
        """History, then the question wrapped in the grounding prompt with `context`."""
        prompt = grounding_prompt(self.question, context)
        if extra_instruction is not None:
            prompt = f"{prompt}\n\n{extra_instruction}"
        return [t.model_dump() for t in self.history] + [{"role": "user", "content": prompt}]


class StructuredAnswer(BaseModel):
    """An answer to the user's question."""  # Sent to Claude as part of the schema.

    answer: str = Field(
        description=(
            "The answer to the question, in Markdown. When the question asks for a list, tips or "
            "the steps of a process, or when numbering makes the answer clearer, use a numbered list "
            "with each item on its own line (1., 2., 3.). Otherwise write plain paragraphs. "
            "Leave out the Sources line: list the chunks in `sources` instead."
        )
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="How confident you are that the answer is correct and complete."
    )
    sources_needed: bool = Field(
        description="True if the answer makes claims a reader should check against an authoritative source."
    )
    sources: list[str] = Field(
        description=(
            "The document_id:chunk of each context chunk the answer used, e.g. 'handbook:4'. "
            "Empty when the answer used none, such as when the context doesn't contain the answer."
        )
    )

    @model_validator(mode="after")
    def end_with_sources_line(self):
        """Make the answer end with exactly one "Sources: ..." line, built from `sources`.

        The schema guarantees `sources` is present, so every JSON answer gets
        the line even when Claude leaves it out of the text; one Claude wrote
        itself is replaced, so it never appears twice. A chunk Claude listed
        more than once is kept once, in its first position.
        """
        self.sources = list(dict.fromkeys(self.sources))
        lines = self.answer.rstrip().splitlines()
        while lines and (not lines[-1].strip() or SOURCES_LINE.match(lines[-1])):
            lines.pop()
        self.answer = "\n".join(lines + ["", sources_line(self.sources)]).lstrip("\n")
        return self


def sources_line(sources: list[str]) -> str:
    """"Sources: a:1, b:2", or "Sources: none" when the list is empty."""
    return f"Sources: {', '.join(sources) if sources else 'none'}"


# Constrains JSON /ask answers to StructuredAnswer's fields. Validated
# here after the stop reason is checked, since a declined or cut-off answer
# isn't valid JSON.
STRUCTURED_FORMAT = {"type": "json_schema", "schema": anthropic.transform_schema(StructuredAnswer)}


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int


class AnswerStats(BaseModel):
    model: str = Field(description="The model that produced the answer.")
    tokens_used: int = Field(description="All tokens the answer used: input (cached or not) plus output.")
    usage: Usage
    latency_ms: int = Field(description="Time from receiving the request to the complete answer.")
    cost_usd: float | None = Field(description="Estimated cost in US dollars; null if a model's price is unknown.")


class AskResponse(AnswerStats):
    answer: StructuredAnswer
    retrieved_chunk_ids: list[str] = Field(
        description="IDs (document_id:chunk_index) of the chunks put in the prompt, best match first."
    )
    retrieval: RetrievalMode = Field(description="How the chunks were retrieved: dense or hybrid.")
    rerank: bool = Field(description="Whether the retrieved chunks were reordered by the rerank model.")
    rerank_error: str | None = Field(
        description="Why reranking was asked for but not applied, so the chunks are in retrieval order; else null."
    )
    attempts: int = Field(description="Calls to Claude it took to get a valid answer (tokens and cost cover all of them).")
    validation_errors: list[str] = Field(
        description="Why each rejected attempt failed validation; empty when the first answer was valid."
    )
    invalid_citations: list[str] = Field(
        description="Chunk IDs Claude cited that weren't among the retrieved chunks; removed from `sources`."
    )


class IngestRequest(BaseModel):
    # Both default to "", so a missing or empty field gets the endpoint's clear
    # 400 error instead of a generic validation error.
    # Stable ID, such as the posting's URL or a filename. Ingesting the same ID again replaces it.
    document_id: Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_DOCUMENT_ID_CHARS)] = ""
    text: Annotated[str, StringConstraints(max_length=MAX_DOCUMENT_CHARS)] = ""
    # Stored with every chunk, e.g. {"source": "acme-ai-pm.txt", "company": "Acme"}.
    # "source" defaults to "unknown".
    metadata: vector_store.Metadata = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_metadata(self):
        reserved = vector_store.RESERVED_METADATA_KEYS & self.metadata.keys()
        if reserved:
            raise ValueError(f"metadata keys {sorted(reserved)} are reserved")
        return self


class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int = Field(description="Chunks the document was split into, embedded and stored.")
    status: Literal["indexed"]


class RetrievedChunk(BaseModel):
    document_id: str
    chunk_index: int
    similarity: float | None = Field(
        description="Cosine similarity to the question: 1 is identical, 0 unrelated. "
        "Null for a hybrid result that only keyword search found."
    )
    keyword_score: float | None = Field(
        default=None, description="Hybrid only: the BM25 keyword score, null when no question word matched."
    )
    fused_score: float | None = Field(
        default=None, description="Hybrid only: the reciprocal-rank-fusion score the chunks are ordered by."
    )
    rerank_score: float | None = Field(
        default=None, description="With rerank only: the rerank model's relevance score, which sets the final order."
    )
    source: str
    metadata: vector_store.Metadata = Field(description="The rest of the chunk's metadata, besides source.")
    text: str


class RetrieveResponse(BaseModel):
    query: str
    backend: str = Field(description="The vector store searched: pinecone or chroma.")
    embedding_model: str
    retrieval: RetrievalMode = Field(description="How the chunks were retrieved: dense or hybrid.")
    rerank: bool = Field(description="Whether the chunks were reordered by the rerank model.")
    rerank_model: str | None = Field(description="The rerank model used, or null without rerank.")
    rerank_error: str | None = Field(
        description="Why reranking was asked for but not applied, so the chunks are in retrieval order; else null."
    )
    chunks: list[RetrievedChunk] = Field(description="The best-matching chunks, best first.")
    latency_ms: int


def chunk_id(hit: vector_store.SearchHit) -> str:
    """The chunk's ID in the vector store: document_id:chunk_index."""
    return f"{hit.document_id}:{hit.chunk_index}"


def format_chunks(hits: list[vector_store.SearchHit]) -> str:
    """Retrieved chunks as prompt context, each headed by its document_id."""
    if not hits:
        return NO_CHUNKS_CONTEXT
    return "\n\n".join(
        f"[document_id: {hit.document_id} | chunk {hit.chunk_index}]\n{hit.text}" for hit in hits
    )


def grounding_prompt(question: str, context: str) -> str:
    return GROUNDING_TEMPLATE.format(
        insufficient=INSUFFICIENT_CONTEXT_ANSWER, retrieved_chunks=context, question=question
    )


@cache
def get_keyword_cache() -> hybrid.KeywordIndexCache:
    """The BM25 index of every stored chunk, for hybrid retrieval. Loaded on first use."""
    return hybrid.KeywordIndexCache(lambda: vector_store.get_store().all_chunks())


@dataclass
class Retrieved:
    store: vector_store.VectorStore
    hits: list[vector_store.SearchHit]
    rerank_requested: bool = False
    # Why reranking was asked for but not applied (a safe message), or None.
    rerank_error: str | None = None

    @property
    def reranked(self) -> bool:
        return self.rerank_requested and self.rerank_error is None


def search_store(
    question: str, k: int, filter: vector_store.SearchFilter | None, mode: RetrievalMode, rerank_hits: bool = False
) -> Retrieved:
    """The `k` best chunks for `question` by `mode`. Blocks: call from a worker thread.

    With `rerank_hits`, `hybrid.candidates(k)` chunks are retrieved and the
    rerank model picks the best `k` of them. If reranking fails for any reason
    (no key, rate limit, quota, Pinecone down), the first `k` candidates are
    used in retrieval order, which is what the same request without rerank
    returns, and `rerank_error` says why. Retrieval errors still fail the request.
    """
    store = vector_store.get_store()
    n = hybrid.candidates(k) if rerank_hits else k
    if mode == "hybrid":
        # depth=candidates(k): the fused list then starts with exactly the rerank-off top k.
        hits = hybrid.hybrid_search(store, get_keyword_cache().get(), question, n, filter or None, depth=hybrid.candidates(k))
    else:
        hits = store.search(question, n, filter or None)
    if not rerank_hits:
        return Retrieved(store, hits)
    try:
        return Retrieved(store, reranking.rerank(hits, question, k, reranking.get_reranker()), rerank_requested=True)
    except vector_store.VectorStoreError as e:
        # The error type and message only: the message is written to be safe to return.
        logger.warning("rerank failed, using retrieval order: %s (cause: %s)", e, type(e.__cause__).__name__)
        for hit in hits:
            hit.rerank_score = None
        return Retrieved(store, hits[:k], rerank_error=str(e), rerank_requested=True)


async def retrieve(
    question: str,
    k: int = ASK_RETRIEVE_K,
    filter: vector_store.SearchFilter | None = None,
    mode: RetrievalMode = "dense",
    rerank_hits: bool = False,
) -> Retrieved:
    """Return the `k` best chunks for the question matching `filter`, by `mode`.

    Store errors become HTTP errors. Runs in a worker thread: the OpenAI and
    store clients block.
    """
    started = time.perf_counter()
    try:
        retrieved = await run_in_threadpool(search_store, question, k, filter, mode, rerank_hits)
    except vector_store.VectorStoreError as e:
        logger.error("/ask retrieval failed: %s (cause: %s)", e, type(e.__cause__).__name__)
        raise HTTPException(e.status_code, str(e)) from e
    # Mode, counts, filter keys and timing only, never the question, filter values or chunk text.
    logger.info(
        "/ask retrieval mode=%s rerank=%s rerank_fallback=%s k=%d filter_keys=%s hits=%d latency_ms=%d",
        mode,
        rerank_hits,
        retrieved.rerank_error is not None,
        k,
        sorted(filter or {}),
        len(retrieved.hits),
        round((time.perf_counter() - started) * 1000),
    )
    return retrieved


@cache
def get_client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=MAX_RETRIES)


def require_credentials() -> None:
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        raise HTTPException(
            500,
            "No Anthropic credentials found. Set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) "
            "in .env (see .env.example).",
        )


async def open_stream(stack: AsyncExitStack, messages: list[dict], output_format: dict | None = None):
    """Start a Claude stream, turning request errors into HTTP errors.

    The SDK sends the request when the stream is entered, so errors such as a
    bad key, a rate limit or an outage surface here, before any response.
    `output_format` constrains the answer to a JSON schema.
    """
    output_config = {"effort": EFFORT}
    if output_format is not None:
        output_config["format"] = output_format
    try:
        return await stack.enter_async_context(
            get_client().beta.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                output_config=output_config,
                messages=messages,
            )
        )
    except anthropic.AuthenticationError as e:
        logger.error("Anthropic authentication failed: %s", e)
        raise HTTPException(500, "Invalid Anthropic API key. Check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.RateLimitError as e:
        logger.warning("Rate limited by the Anthropic API: %s", e)
        raise HTTPException(429, "Rate limited by the Anthropic API. Try again shortly.") from e
    except anthropic.APIStatusError as e:
        # Questions are validated before this, so a remaining API error is
        # upstream or a server misconfiguration. Log the details; don't send them out.
        logger.error("Anthropic API error %s: %s", e.status_code, e)
        raise HTTPException(502, f"The Anthropic API returned an error ({e.status_code}).") from e
    except anthropic.APIConnectionError as e:
        logger.error("Could not reach the Anthropic API: %s", e)
        raise HTTPException(502, "Could not reach the Anthropic API.") from e


def answer_stats(endpoint: str, finals: list, started: float) -> dict:
    """Model, token counts, latency and estimated cost of a finished answer, logged as well.

    `finals` holds every message the answer took (more than one after a
    validation retry); tokens and cost are summed, and `model` is the last one's.
    """
    usages = [usage_summary(f.usage) for f in finals]
    usage = {key: sum(u[key] for u in usages) for key in usages[0]}
    costs_usd = [estimate_cost_usd(f.usage, f.model) for f in finals]
    final = finals[-1]
    stats = {
        "model": final.model,
        "tokens_used": sum(usage.values()),
        "usage": usage,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "cost_usd": None if None in costs_usd else round(sum(costs_usd), 6),
    }
    logger.info(
        "%s model=%s stop_reason=%s attempts=%d input_tokens=%d output_tokens=%d latency_ms=%d cost_usd=%s",
        endpoint,
        stats["model"],
        final.stop_reason,
        len(finals),
        stats["usage"]["input_tokens"],
        stats["usage"]["output_tokens"],
        stats["latency_ms"],
        stats["cost_usd"],
    )
    return stats


def sse(event: dict) -> str:
    """Format one server-sent event."""
    return f"data: {json.dumps(event)}\n\n"


async def stream_answer(
    stack: AsyncExitStack,
    stream,
    started: float,
    chunk_ids: list[str],
    retrieval: RetrievalMode = "dense",
    reranked: bool = False,
    rerank_error: str | None = None,
) -> AsyncIterator[str]:
    """Relay Claude's text as SSE events, ending with a `done` or `error` event."""
    async with stack:  # closes the Anthropic stream, also when the client disconnects
        sent_text = False
        try:
            async for text in stream.text_stream:
                if text:
                    sent_text = True
                    yield sse({"type": "text", "text": text})
            final = await stream.get_final_message()
        except anthropic.APIStatusError as e:
            logger.error("Anthropic API error mid-stream %s: %s", e.status_code, e)
            yield sse({"type": "error", "message": f"The Anthropic API returned an error ({e.status_code})."})
            return
        except anthropic.APIError as e:
            logger.error("Anthropic stream failed: %s", type(e).__name__)
            yield sse({"type": "error", "message": "The connection to the Anthropic API was lost."})
            return

        stats = answer_stats("/ask stream", [final], started)
        if final.stop_reason == "refusal":
            yield sse({"type": "error", "message": "The model declined to answer this question."})
        elif final.stop_reason in TRUNCATED_STOP_REASONS:
            yield sse({"type": "error", "message": "The answer was cut off before it finished."})
        elif not sent_text:
            yield sse({"type": "error", "message": "Claude returned no text."})
        else:
            yield sse(
                {
                    "type": "done",
                    **stats,
                    "retrieved_chunk_ids": chunk_ids,
                    "retrieval": retrieval,
                    "rerank": reranked,
                    "rerank_error": rerank_error,
                }
            )


@app.get("/")
def hello():
    """Return a hello-world greeting."""
    return {"message": "Hello, world!"}


@app.get("/health")
def health():
    """Report that the server is running."""
    return {"status": "ok"}


@app.get("/health/vector-store")
def health_vector_store():
    """Connect to the configured vector store (Pinecone or Chroma) and report on it.

    200 with the index, namespace, dimension and chunk count when it's
    reachable and set up right; 503 with the reason when it isn't. Calls only
    the store, not OpenAI, so it costs nothing.
    """
    result = vector_store.check_vector_store()
    if result["status"] != "ok":
        logger.warning("/health/vector-store backend=%s failed", result["backend"])
        return JSONResponse(result, status_code=503)
    logger.info("/health/vector-store backend=%s latency_ms=%d", result["backend"], result["latency_ms"])
    return result


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "JSON, or events when `stream` is true"}},
)
async def ask(body: AskRequest):
    """Answer a question from the ingested job postings, with Claude.

    The question is embedded and the ASK_RETRIEVE_K (5) closest chunks are
    retrieved from the vector store. They go to Claude inside the grounding
    prompt (GROUNDING_TEMPLATE): answer only from them, cite each chunk's
    document_id, say INSUFFICIENT_CONTEXT_ANSWER when they don't answer
    the question, and end with a "Sources:" line. In JSON answers the line is
    built from the schema's required `sources` field, so it's always there. `retrieved_chunk_ids` lists the chunks used. Only the
    question is embedded, not the history.

    By default the response is JSON: a structured `answer` (Claude's output is
    constrained to the `StructuredAnswer` schema, then validated against it),
    plus `tokens_used`, `cost_usd`, `model`, `usage` and `latency_ms`.

    With `"stream": true` the answer streams as server-sent events instead:
    `{"type": "text", "text": ...}` for each chunk, then `{"type": "done", ...}`
    with the same usage and cost fields and `retrieved_chunk_ids`, or `{"type": "error", "message": ...}`
    if the answer fails after streaming has begun. Failures before the answer
    starts come back as ordinary HTTP errors either way.
    """
    require_credentials()
    started = time.perf_counter()
    retrieved = await retrieve(body.question, filter=body.filter, mode=body.retrieval, rerank_hits=body.rerank)
    hits = retrieved.hits
    context = format_chunks(hits)
    chunk_ids = [chunk_id(hit) for hit in hits]
    if body.stream:
        return await stream_response(body, context, chunk_ids, started, retrieved)
    return await json_response(body, context, chunk_ids, started, retrieved)


async def stream_response(
    body: AskRequest, context: str, chunk_ids: list[str], started: float, retrieved: Retrieved
) -> StreamingResponse:
    stack = AsyncExitStack()
    stream = await open_stream(stack, body.messages(context))
    return StreamingResponse(
        stream_answer(stack, stream, started, chunk_ids, body.retrieval, retrieved.reranked, retrieved.rerank_error),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def final_message(messages: list[dict], output_format: dict | None):
    """One complete Claude message, with API errors turned into HTTP errors."""
    async with AsyncExitStack() as stack:
        stream = await open_stream(stack, messages, output_format=output_format)
        try:
            return await stream.get_final_message()
        except anthropic.APIStatusError as e:
            logger.error("Anthropic API error mid-stream %s: %s", e.status_code, e)
            raise HTTPException(502, f"The Anthropic API returned an error ({e.status_code}).") from e
        except anthropic.APIError as e:
            logger.error("Anthropic stream failed: %s", type(e).__name__)
            raise HTTPException(502, "The connection to the Anthropic API was lost.") from e


def keep_retrieved_citations(answer: StructuredAnswer, chunk_ids: list[str]) -> tuple[StructuredAnswer, list[str]]:
    """The answer citing only chunks it was given, and the citations dropped.

    Claude sometimes cites a chunk ID that wasn't in the context (a wrong
    document or chunk number). Those are removed from `sources`, and the
    Sources line is rebuilt from what's left.
    """
    retrieved = set(chunk_ids)
    invalid = [source for source in answer.sources if source not in retrieved]
    if not invalid:
        return answer, []
    logger.warning("/ask dropped %d citation(s) of chunks that weren't retrieved", len(invalid))
    kept = [source for source in answer.sources if source in retrieved]
    return StructuredAnswer.model_validate({**answer.model_dump(), "sources": kept}), invalid


def describe_errors(e: ValidationError) -> list[str]:
    """Readable validation errors, such as "confidence: Input should be 'low', 'medium' or 'high'"."""
    return [
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" if err["loc"] else err["msg"]
        for err in e.errors(include_url=False)
    ]


async def json_response(
    body: AskRequest, context: str, chunk_ids: list[str], started: float, retrieved: Retrieved
) -> dict:
    """Ask for a structured answer and validate it, retrying once if it's malformed.

    Validation is the guardrail: an answer that doesn't match StructuredAnswer
    never reaches the caller. With `force_bad`, the first attempt is asked for
    a malformed answer on purpose, to show the guardrail catching it.
    """
    finals = []
    validation_errors: list[str] = []
    answer = None
    for attempt in range(1 + VALIDATION_RETRIES):
        sabotage = body.force_bad and attempt == 0
        final = await final_message(
            body.messages(context, BAD_OUTPUT_INSTRUCTION if sabotage else None),
            None if sabotage else STRUCTURED_FORMAT,
        )
        finals.append(final)
        if final.stop_reason == "refusal":
            answer_stats("/ask json", finals, started)
            raise HTTPException(422, "The model declined to answer this question.")
        if final.stop_reason in TRUNCATED_STOP_REASONS:
            answer_stats("/ask json", finals, started)
            raise HTTPException(502, "The answer was cut off before it finished.")
        text = "".join(block.text for block in final.content if block.type == "text")
        try:
            answer = StructuredAnswer.model_validate_json(text)
            break
        except ValidationError as e:
            logger.warning("/ask attempt %d failed validation (%d errors)", attempt + 1, e.error_count())
            validation_errors.extend(f"attempt {attempt + 1}: {msg}" for msg in describe_errors(e))

    stats = answer_stats("/ask json", finals, started)
    if answer is None:
        raise HTTPException(502, "Claude's answer didn't match the expected format, even after a retry.")
    answer, invalid_citations = keep_retrieved_citations(answer, chunk_ids)
    return {
        "answer": answer,
        **stats,
        "attempts": len(finals),
        "validation_errors": validation_errors,
        "invalid_citations": invalid_citations,
        "retrieved_chunk_ids": chunk_ids,
        "retrieval": body.retrieval,
        "rerank": retrieved.reranked,
        "rerank_error": retrieved.rerank_error,
    }


# Example (Git Bash; use curl.exe and escape the inner quotes in PowerShell):
#
#   curl -s -X POST http://127.0.0.1:8000/ingest \
#     -H "Content-Type: application/json" \
#     -d '{"document_id": "example-1",
#          "text": "AI Product Manager. Own the roadmap for LLM features. Remote.",
#          "metadata": {"source": "example-1.txt"}}'
#
#   {"document_id": "example-1", "chunks_indexed": 1, "status": "indexed"}
#
# An empty body, document_id or text returns 400 with a message saying which.
@app.post(
    "/ingest",
    response_model=IngestResponse,
    responses={400: {"description": "Empty input: no body, or a blank document_id or text"}},
)
def ingest(body: IngestRequest | None = None):
    """Chunk, embed and store one document (a job posting) in the vector store.

    The text is split with RecursiveCharacterTextSplitter (CHUNK_SIZE and
    CHUNK_OVERLAP characters, 800 and 100 by default), each chunk is embedded
    with OpenAI text-embedding-3-small, and the chunks are upserted with
    `document_id`, `chunk_index` and `source` metadata into the store
    VECTOR_STORE names (Pinecone or Chroma). Ingesting a `document_id` again
    replaces that document's chunks. No call goes to Claude.
    """
    # A plain `def`: FastAPI runs it in a worker thread, so embedding and
    # store calls don't block /ask requests on the event loop.
    started = time.perf_counter()
    missing = [] if body is None else [name for name in ("document_id", "text") if not getattr(body, name).strip()]
    if body is None or missing:
        problem = "The request body is empty" if body is None else f"{' and '.join(missing)} {'are' if len(missing) > 1 else 'is'} empty"
        raise HTTPException(
            400,
            f"{problem}. Send JSON with a non-empty document_id and text, such as "
            '{"document_id": "posting-1", "text": "..."}.',
        )
    try:
        chunks_indexed = vector_store.get_store().add_document(body.document_id, body.text, body.metadata)
    except vector_store.VectorStoreError as e:
        # The message is written to be safe to return; the cause may not be.
        logger.error("/ingest failed: %s (cause: %s)", e, type(e.__cause__).__name__)
        raise HTTPException(e.status_code, str(e)) from e
    # Hybrid search's keyword index reloads on its next use. (Pinecone applies
    # writes a few seconds late; the index's TTL picks up anything that missed.)
    get_keyword_cache().invalidate()
    # Counts and timing only, never document text.
    logger.info(
        "/ingest chars=%d chunks_indexed=%d latency_ms=%d",
        len(body.text),
        chunks_indexed,
        round((time.perf_counter() - started) * 1000),
    )
    return {"document_id": body.document_id, "chunks_indexed": chunks_indexed, "status": "indexed"}


# Example (Git Bash):
#
#   curl -s "http://127.0.0.1:8000/debug/retrieve?q=remote+AI+PM+roles&k=5" | python -m json.tool
#
# PowerShell: curl.exe -s "http://127.0.0.1:8000/debug/retrieve?q=remote+AI+PM+roles"
#
# With a filter (Git Bash):
#   curl -s -G http://127.0.0.1:8000/debug/retrieve --data-urlencode "q=secrets" \
#     --data-urlencode 'filter={"source": "doc5_it_acceptable_use.txt"}'


class FilterParam(BaseModel):
    filter: vector_store.SearchFilter = Field(max_length=MAX_FILTER_KEYS)


def parse_filter(raw: str) -> vector_store.SearchFilter:
    """The `filter` query parameter, a JSON object such as {"source": "a.txt"}; {} when absent."""
    if not raw.strip():
        return {}
    try:
        parsed = FilterParam.model_validate_json(f'{{"filter": {raw}}}').filter
        vector_store.check_filter(parsed)
    except (ValidationError, ValueError) as e:
        raise HTTPException(
            400,
            'filter must be a JSON object of metadata keys and string, number or boolean values, '
            'such as {"source": "doc3_security.txt"}, and can\'t use "text".',
        ) from e
    return parsed
@app.get(
    "/debug/retrieve",
    response_model=RetrieveResponse,
    responses={400: {"description": "Empty question, or a filter that isn't a JSON object of metadata values"}},
)
def debug_retrieve(
    q: Annotated[str, Query(max_length=MAX_QUESTION_CHARS, description="The question to retrieve chunks for.")] = "",
    k: Annotated[int, Query(ge=1, le=MAX_RETRIEVE_K, description="How many chunks to return.")] = DEFAULT_RETRIEVE_K,
    filter: Annotated[
        str,
        Query(
            max_length=MAX_DOCUMENT_ID_CHARS * MAX_FILTER_KEYS,
            description='Optional metadata filter as JSON, e.g. {"source": "doc3_security.txt"}.',
        ),
    ] = "",
    mode: Annotated[
        RetrievalMode, Query(description="dense: embeddings only. hybrid: embeddings fused with BM25 keyword search.")
    ] = "dense",
    rerank: Annotated[
        bool, Query(description="Retrieve more candidates, then keep the k the rerank model scores highest.")
    ] = False,
):
    """Show which chunks retrieval finds for a question, without calling Claude.

    Embeds `q` with the same model /ingest uses (text-embedding-3-small) and
    returns the `k` closest chunks from the vector store, most similar first,
    with their similarity, document_id, chunk_index, source and text. Use it
    to check retrieval before it feeds /ask. Costs one embeddings call.
    With `mode=hybrid`, chunks are ranked by embedding and BM25 keyword search
    fused together, and each carries its keyword_score and fused_score.
    With `rerank=true`, more candidates are retrieved and Pinecone's hosted
    rerank model picks and orders the best `k`; each carries its rerank_score.
    """
    started = time.perf_counter()
    question = q.strip()
    if not question:
        raise HTTPException(400, "q is empty. Pass a question, such as /debug/retrieve?q=remote+AI+PM+roles.")
    search_filter = parse_filter(filter)
    try:
        retrieved = search_store(question, k, search_filter, mode, rerank)
        store, hits = retrieved.store, retrieved.hits
    except vector_store.VectorStoreError as e:
        logger.error("/debug/retrieve failed: %s (cause: %s)", e, type(e.__cause__).__name__)
        raise HTTPException(e.status_code, str(e)) from e
    latency_ms = round((time.perf_counter() - started) * 1000)
    # Counts and timing only, never the question or chunk text.
    logger.info(
        "/debug/retrieve mode=%s rerank=%s rerank_fallback=%s k=%d filter_keys=%s hits=%d latency_ms=%d",
        mode,
        rerank,
        retrieved.rerank_error is not None,
        k,
        sorted(search_filter),
        len(hits),
        latency_ms,
    )
    chunks = []
    for hit in hits:
        metadata = dict(hit.metadata)
        source = str(metadata.pop("source", vector_store.DEFAULT_SOURCE))
        chunks.append(
            RetrievedChunk(
                document_id=hit.document_id,
                chunk_index=hit.chunk_index,
                similarity=None if hit.similarity is None else round(hit.similarity, 4),
                keyword_score=None if hit.keyword_score is None else round(hit.keyword_score, 4),
                fused_score=hit.fused_score,
                rerank_score=hit.rerank_score,
                source=source,
                metadata=metadata,
                text=hit.text,
            )
        )
    return {
        "query": question,
        "backend": store.backend,
        "embedding_model": vector_store.EMBEDDING_MODEL,
        "retrieval": mode,
        "rerank": retrieved.reranked,
        "rerank_model": reranking.RERANK_MODEL if retrieved.reranked else None,
        "rerank_error": retrieved.rerank_error,
        "chunks": chunks,
        "latency_ms": latency_ms,
    }
