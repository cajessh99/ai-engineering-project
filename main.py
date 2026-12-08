import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from functools import cache
from typing import Annotated, Literal

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError, model_validator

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
MAX_INGEST_DOCUMENTS = 100
MAX_DOCUMENT_CHARS = 100_000
MAX_DOC_ID_CHARS = 200

# Stop reasons that mean the answer was cut off before Claude finished it.
TRUNCATED_STOP_REASONS = {"max_tokens", "model_context_window_exceeded"}

# Uvicorn's logger, so these lines show up in the server output.
# Log request metadata only (model, tokens, timing, cost), never prompt text.
logger = logging.getLogger("uvicorn.error")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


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

    @model_validator(mode="after")
    def check_history(self):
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

    def messages(self, extra_instruction: str | None = None) -> list[dict]:
        question = self.question if extra_instruction is None else f"{self.question}\n\n{extra_instruction}"
        return [t.model_dump() for t in self.history] + [{"role": "user", "content": question}]


class StructuredAnswer(BaseModel):
    """An answer to the user's question."""  # Sent to Claude as part of the schema.

    answer: str = Field(
        description=(
            "The answer to the question, in Markdown. When the question asks for a list, tips or "
            "the steps of a process, or when numbering makes the answer clearer, use a numbered list "
            "with each item on its own line (1., 2., 3.). Otherwise write plain paragraphs."
        )
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="How confident you are that the answer is correct and complete."
    )
    sources_needed: bool = Field(
        description="True if the answer makes claims a reader should check against an authoritative source."
    )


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
    attempts: int = Field(description="Calls to Claude it took to get a valid answer (tokens and cost cover all of them).")
    validation_errors: list[str] = Field(
        description="Why each rejected attempt failed validation; empty when the first answer was valid."
    )


class IngestDocument(BaseModel):
    # Stable ID, such as the posting's ID or URL. Ingesting the same ID again replaces it.
    id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DOC_ID_CHARS)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DOCUMENT_CHARS)]
    # Stored with every chunk, e.g. title, company, location, url.
    metadata: vector_store.Metadata = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_metadata(self):
        reserved = vector_store.RESERVED_METADATA_KEYS & self.metadata.keys()
        if reserved:
            raise ValueError(f"metadata keys {sorted(reserved)} are reserved")
        return self


class IngestRequest(BaseModel):
    documents: list[IngestDocument] = Field(min_length=1, max_length=MAX_INGEST_DOCUMENTS)

    @model_validator(mode="after")
    def check_unique_ids(self):
        ids = [d.id for d in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("document ids must be unique within one request")
        return self


class IngestedDocument(BaseModel):
    id: str
    chunks: int = Field(description="Chunks this document was split into and stored as.")


class IngestResponse(BaseModel):
    documents: list[IngestedDocument]
    chunks_added: int = Field(description="Chunks stored by this request.")
    total_chunks: int = Field(description="Chunks in the store after this request, across all documents.")
    latency_ms: int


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


async def stream_answer(stack: AsyncExitStack, stream, started: float) -> AsyncIterator[str]:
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
            yield sse({"type": "done", **stats})


@app.get("/")
def hello():
    """Return a hello-world greeting."""
    return {"message": "Hello, world!"}


@app.get("/health")
def health():
    """Report that the server is running."""
    return {"status": "ok"}


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "JSON, or events when `stream` is true"}},
)
async def ask(body: AskRequest):
    """Answer a question with Claude.

    By default the response is JSON: a structured `answer` (Claude's output is
    constrained to the `StructuredAnswer` schema, then validated against it),
    plus `tokens_used`, `cost_usd`, `model`, `usage` and `latency_ms`.

    With `"stream": true` the answer streams as server-sent events instead:
    `{"type": "text", "text": ...}` for each chunk, then `{"type": "done", ...}`
    with the same usage and cost fields, or `{"type": "error", "message": ...}`
    if the answer fails after streaming has begun. Failures before the answer
    starts come back as ordinary HTTP errors either way.
    """
    require_credentials()
    started = time.perf_counter()
    if body.stream:
        return await stream_response(body, started)
    return await json_response(body, started)


async def stream_response(body: AskRequest, started: float) -> StreamingResponse:
    stack = AsyncExitStack()
    stream = await open_stream(stack, body.messages())
    return StreamingResponse(
        stream_answer(stack, stream, started),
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


def describe_errors(e: ValidationError) -> list[str]:
    """Readable validation errors, such as "confidence: Input should be 'low', 'medium' or 'high'"."""
    return [
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" if err["loc"] else err["msg"]
        for err in e.errors(include_url=False)
    ]


async def json_response(body: AskRequest, started: float) -> dict:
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
            body.messages(BAD_OUTPUT_INSTRUCTION if sabotage else None),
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
    return {"answer": answer, **stats, "attempts": len(finals), "validation_errors": validation_errors}


@app.post("/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest):
    """Chunk, embed and store documents (job postings) in the vector store.

    Each document is split into overlapping chunks, embedded with a local model
    and saved with its metadata. Re-ingesting an `id` replaces that document's
    chunks. No call goes to Claude, so ingesting costs nothing.
    """
    # A plain `def`: FastAPI runs it in a worker thread, so CPU-bound
    # embedding doesn't block /ask requests on the event loop.
    started = time.perf_counter()
    store = vector_store.get_store()
    results = [
        IngestedDocument(id=doc.id, chunks=store.add_document(doc.id, doc.text, doc.metadata))
        for doc in body.documents
    ]
    chunks_added = sum(r.chunks for r in results)
    total_chunks = store.count()
    latency_ms = round((time.perf_counter() - started) * 1000)
    # Counts and timing only, never document text.
    logger.info(
        "/ingest documents=%d chunks_added=%d total_chunks=%d latency_ms=%d",
        len(results),
        chunks_added,
        total_chunks,
        latency_ms,
    )
    return {"documents": results, "chunks_added": chunks_added, "total_chunks": total_chunks, "latency_ms": latency_ms}
