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

from costs import estimate_cost_usd, usage_summary

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional FRONTEND_ORIGINS) from .env

MODEL = "claude-sonnet-5-5"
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

    @model_validator(mode="after")
    def check_history(self):
        for i, turn in enumerate(self.history):
            expected = "user" if i % 2 == 0 else "assistant"
            if turn.role != expected:
                raise ValueError(f"history[{i}] must have role '{expected}'")
        if self.history and self.history[-1].role != "assistant":
            raise ValueError("history must end with an assistant turn")
        if sum(len(t.content) for t in self.history) > MAX_HISTORY_CHARS:
            raise ValueError(f"history is longer than {MAX_HISTORY_CHARS} characters")
        return self

    def messages(self) -> list[dict]:
        return [t.model_dump() for t in self.history] + [{"role": "user", "content": self.question}]


class StructuredAnswer(BaseModel):
    """An answer to the user's question."""  # Sent to Claude as part of the schema.

    answer: str = Field(description="The answer to the question, in plain prose.")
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
    model: str = Field(description="The model that produced the answer (a fallback model if one took over).")
    tokens_used: int = Field(description="All tokens the answer used: input (cached or not) plus output.")
    usage: Usage
    latency_ms: int = Field(description="Time from receiving the request to the complete answer.")
    cost_usd: float | None = Field(description="Estimated cost in US dollars; null if a model's price is unknown.")


class AskResponse(AnswerStats):
    answer: StructuredAnswer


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
                # If the model declines on safety grounds, the API retries on a
                # fallback model within the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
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


def answer_stats(endpoint: str, final, started: float) -> dict:
    """Model, token counts, latency and estimated cost of a finished answer, logged as well."""
    usage = usage_summary(final.usage)
    stats = {
        "model": final.model,
        "tokens_used": sum(usage.values()),
        "usage": usage,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "cost_usd": estimate_cost_usd(final.usage, final.model),
    }
    logger.info(
        "%s model=%s stop_reason=%s input_tokens=%d output_tokens=%d latency_ms=%d cost_usd=%s",
        endpoint,
        stats["model"],
        final.stop_reason,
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
    """Relay Claude's text as SSE events, ending with a `done` or `error` event.

    If the requested model declines partway and a fallback model takes over,
    the fallback continues from the text already sent, so every text delta is
    passed through as-is.
    """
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

        stats = answer_stats("/ask stream", final, started)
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


async def json_response(body: AskRequest, started: float) -> dict:
    async with AsyncExitStack() as stack:
        stream = await open_stream(stack, body.messages(), output_format=STRUCTURED_FORMAT)
        try:
            final = await stream.get_final_message()
        except anthropic.APIStatusError as e:
            logger.error("Anthropic API error mid-stream %s: %s", e.status_code, e)
            raise HTTPException(502, f"The Anthropic API returned an error ({e.status_code}).") from e
        except anthropic.APIError as e:
            logger.error("Anthropic stream failed: %s", type(e).__name__)
            raise HTTPException(502, "The connection to the Anthropic API was lost.") from e

    stats = answer_stats("/ask json", final, started)
    if final.stop_reason == "refusal":
        raise HTTPException(422, "The model declined to answer this question.")
    if final.stop_reason in TRUNCATED_STOP_REASONS:
        raise HTTPException(502, "The answer was cut off before it finished.")
    text = "".join(block.text for block in final.content if block.type == "text")
    try:
        answer = StructuredAnswer.model_validate_json(text)
    except ValidationError as e:
        logger.error("/ask JSON output failed validation (%d errors)", e.error_count())
        raise HTTPException(502, "Claude's answer didn't match the expected format.") from e
    return {"answer": answer, **stats}
