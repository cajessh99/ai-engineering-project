"""Tests for /ask (JSON and streaming, with retrieval) and cost estimates.

The Claude API and the vector store are replaced with fakes, so these tests
run offline and cost nothing. Postings here are made up.
"""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

import costs
import main
import vector_store

client = TestClient(main.app)

API_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class FakeStream:
    """Stands in for the SDK's async message stream."""

    def __init__(self, chunks, stop_reason, error_after=None, final_text=None, usage=None, model=main.MODEL):
        self.chunks = chunks
        self.stop_reason = stop_reason
        self.error_after = error_after
        self.final_text = "".join(chunks) if final_text is None else final_text
        self.usage = usage
        self.model = model
        self.closed = False
        self.text_stream = self._text()

    async def _text(self):
        for chunk in self.chunks:
            yield chunk
        if self.error_after is not None:
            raise self.error_after

    async def get_final_message(self):
        # /ask/structured reads only the final message, so an error set with
        # no chunks is raised here instead of from text_stream.
        if self.error_after is not None and not self.chunks:
            raise self.error_after
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            model=self.model,
            usage=self.usage,
            content=[SimpleNamespace(type="text", text=self.final_text)],
        )


class FakeStreamManager:
    def __init__(self, stream, open_error):
        self.stream = stream
        self.open_error = open_error

    async def __aenter__(self):
        if self.open_error is not None:
            raise self.open_error
        return self.stream

    async def __aexit__(self, *exc):
        self.stream.closed = True


class FakeMessages:
    def __init__(self):
        self.calls = []
        self.chunks = ["FastAPI is ", "a Python web framework."]
        self.stop_reason = "end_turn"
        self.open_error = None
        self.error_after = None
        self.final_text = None
        self.model = main.MODEL
        self.usage = SimpleNamespace(
            input_tokens=1_000, output_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        self.last_stream = None
        # Answers for successive calls, used before final_text (for retries).
        self.final_texts = []

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        final_text = self.final_texts.pop(0) if self.final_texts else self.final_text
        self.last_stream = FakeStream(
            self.chunks, self.stop_reason, self.error_after, final_text, self.usage, self.model
        )
        return FakeStreamManager(self.last_stream, self.open_error)


class FakeStore:
    """Stands in for the vector store: returns `hits` for any question and records the searches."""

    backend = "fake"

    def __init__(self):
        self.searches = []
        self.filters = []
        self.error = None
        self.hits = [
            vector_store.SearchHit(
                "acme-ai-pm", 0, "Acme seeks an AI Product Manager. Fully remote.", {"source": "acme.txt"}, 0.4
            ),
            vector_store.SearchHit(
                "globex-pm", 2, "Globex pays $100k-$120k for this PM role.", {"source": "globex.txt"}, 0.5
            ),
        ]

    def search(self, query, k=5, filter=None):
        self.searches.append((query, k))
        self.filters.append(filter)
        if self.error is not None:
            raise self.error
        return self.hits[:k]


@pytest.fixture(autouse=True)
def fake_store(monkeypatch):
    """Every /ask test retrieves from this fake instead of the configured store."""
    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_store", lambda: store)
    return store


def grounded(question, store):
    """The prompt /ask sends for `question` when `store` returns its hits."""
    return main.grounding_prompt(question, main.format_chunks(store.hits))


def events(response):
    """Parse an SSE response body into a list of event dicts."""
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def answer_text(evts):
    return "".join(e["text"] for e in evts if e["type"] == "text")


@pytest.fixture
def fake_claude(monkeypatch):
    """Point main.get_client at a fake and return its messages object."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    messages = FakeMessages()
    fake = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    monkeypatch.setattr(main, "get_client", lambda: fake)
    return messages


def test_ask_streams_claudes_answer(fake_claude, fake_store):
    r = client.post("/ask", json={"stream": True, "question": "What is FastAPI?"})

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    evts = events(r)
    assert [e["type"] for e in evts] == ["text", "text", "done"]
    assert answer_text(evts) == "FastAPI is a Python web framework."
    sent = fake_claude.calls[0]
    assert sent["model"] == main.MODEL
    assert "fallbacks" not in sent  # Haiku has no server-side fallback
    assert sent["messages"] == [{"role": "user", "content": grounded("What is FastAPI?", fake_store)}]
    assert fake_claude.last_stream.closed


def test_ask_sends_history_before_question(fake_claude, fake_store):
    history = [
        {"role": "user", "content": "My name is Sam."},
        {"role": "assistant", "content": "Hi Sam!"},
    ]

    r = client.post("/ask", json={"stream": True, "question": "What's my name?", "history": history})

    assert r.status_code == 200
    assert fake_claude.calls[0]["messages"] == history + [
        {"role": "user", "content": grounded("What's my name?", fake_store)}
    ]


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "assistant", "content": "hi"}],
        [{"role": "user", "content": "hi"}],
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "b"}],
        [{"role": "system", "content": "a"}, {"role": "assistant", "content": "b"}],
        [
            {"role": "user", "content": "x" * main.MAX_TURN_CHARS},
            {"role": "assistant", "content": "x" * main.MAX_TURN_CHARS},
        ]
        * (main.MAX_HISTORY_CHARS // (2 * main.MAX_TURN_CHARS) + 1),
    ],
    ids=["starts-with-assistant", "ends-with-user", "not-alternating", "empty-turn", "bad-role", "too-long"],
)
def test_ask_rejects_invalid_history(fake_claude, history):
    r = client.post("/ask", json={"stream": True, "question": "hi", "history": history})

    assert r.status_code == 422
    assert fake_claude.calls == []


def test_ask_refusal_ends_with_error_event(fake_claude):
    fake_claude.chunks = []
    fake_claude.stop_reason = "refusal"

    evts = events(client.post("/ask", json={"stream": True, "question": "something declined"}))

    assert evts[-1]["type"] == "error"
    assert "declined" in evts[-1]["message"]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   \n\t "},
        {"question": "x" * (main.MAX_QUESTION_CHARS + 1)},
        {},
    ],
    ids=["empty", "whitespace", "too-long", "missing"],
)
def test_ask_rejects_invalid_question(fake_claude, body):
    r = client.post("/ask", json={"stream": True, **body})

    assert r.status_code == 422
    assert fake_claude.calls == []


def test_ask_without_api_key_returns_500(fake_claude, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    r = client.post("/ask", json={"stream": True, "question": "hi"})

    assert r.status_code == 500
    assert "ANTHROPIC_API_KEY" in r.json()["detail"]
    assert fake_claude.calls == []


def test_ask_strips_surrounding_whitespace(fake_claude, fake_store):
    client.post("/ask", json={"stream": True, "question": "  What is FastAPI?\n"})

    assert fake_store.searches == [("What is FastAPI?", main.ASK_RETRIEVE_K)]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
def test_ask_cut_off_answer_keeps_partial_text_then_errors(fake_claude, stop_reason):
    fake_claude.chunks = ["A partial ans"]
    fake_claude.stop_reason = stop_reason

    evts = events(client.post("/ask", json={"stream": True, "question": "Write a long guide"}))

    assert answer_text(evts) == "A partial ans"
    assert evts[-1]["type"] == "error"
    assert "cut off" in evts[-1]["message"]


def test_ask_empty_answer_ends_with_error_event(fake_claude):
    fake_claude.chunks = []

    evts = events(client.post("/ask", json={"stream": True, "question": "hi"}))

    assert evts == [{"type": "error", "message": "Claude returned no text."}]


def test_ask_api_error_before_stream_returns_502_without_leaking_details(fake_claude):
    fake_claude.open_error = anthropic.InternalServerError(
        "secret internal detail",
        response=httpx2.Response(500, request=API_REQUEST),
        body=None,
    )

    r = client.post("/ask", json={"stream": True, "question": "hi"})

    assert r.status_code == 502
    assert "500" in r.json()["detail"]
    assert "secret internal detail" not in r.json()["detail"]


def test_ask_api_error_mid_stream_sends_error_event_without_leaking_details(fake_claude):
    fake_claude.error_after = anthropic.InternalServerError(
        "secret internal detail",
        response=httpx2.Response(529, request=API_REQUEST),
        body=None,
    )

    r = client.post("/ask", json={"stream": True, "question": "hi"})

    evts = events(r)
    assert r.status_code == 200
    assert evts[-1]["type"] == "error"
    assert "529" in evts[-1]["message"]
    assert "secret internal detail" not in r.text
    assert fake_claude.last_stream.closed


def test_ask_connection_error_returns_502(fake_claude):
    fake_claude.open_error = anthropic.APIConnectionError(request=API_REQUEST)

    r = client.post("/ask", json={"stream": True, "question": "hi"})

    assert r.status_code == 502
    assert "Could not reach" in r.json()["detail"]


def test_ask_rate_limit_returns_429(fake_claude):
    fake_claude.open_error = anthropic.RateLimitError(
        "slow down", response=httpx2.Response(429, request=API_REQUEST), body=None
    )

    r = client.post("/ask", json={"stream": True, "question": "hi"})

    assert r.status_code == 429


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:3000"])
def test_cors_allows_frontend_dev_server(origin):
    r = client.options(
        "/ask",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin


def test_cors_rejects_other_origins():
    r = client.options(
        "/ask",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )

    assert "access-control-allow-origin" not in r.headers


def test_client_has_short_timeout(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    main.get_client.cache_clear()
    try:
        assert main.get_client().timeout == main.REQUEST_TIMEOUT_SECONDS
    finally:
        main.get_client.cache_clear()


# ---------- Usage and cost reporting ----------


def test_ask_done_event_reports_model_usage_latency_and_cost(fake_claude):
    evts = events(client.post("/ask", json={"stream": True, "question": "What is FastAPI?"}))

    done = evts[-1]
    assert done["type"] == "done"
    assert done["model"] == main.MODEL
    assert done["usage"] == {
        "input_tokens": 1_000,
        "output_tokens": 500,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    assert done["tokens_used"] == 1_500
    assert isinstance(done["latency_ms"], int) and done["latency_ms"] >= 0
    # 1,000 input tokens at $4/M + 500 output tokens at $20/M
    assert done["cost_usd"] == pytest.approx(0.00035)  # 1000 in x $0.10 + 500 out x $0.50 per million


def test_ask_streaming_sends_no_output_format(fake_claude):
    client.post("/ask", json={"stream": True, "question": "hi"})

    assert fake_claude.calls[0]["output_config"] == {"effort": main.EFFORT}


def test_cost_includes_cache_reads_and_writes():
    usage = SimpleNamespace(
        input_tokens=0, output_tokens=0, cache_creation_input_tokens=1_000_000, cache_read_input_tokens=1_000_000
    )

    # Cache writes at 1.25 x $4, cache reads at $0.20 (per million tokens)
    assert costs.estimate_cost_usd(usage, "claude-opus-5-5") == pytest.approx(5.20)


def test_haiku_charges_the_long_prompt_rate_above_100k_tokens():
    short = SimpleNamespace(input_tokens=100_000, output_tokens=1_000)
    long = SimpleNamespace(input_tokens=90_000, cache_read_input_tokens=20_000, output_tokens=1_000)

    # Up to 100K prompt tokens: $0.10 in, $0.50 out per million
    assert costs.estimate_cost_usd(short, "claude-haiku-5-5") == pytest.approx(0.0105)
    # Above it, every token moves to $0.50 in, $0.05 cache read, $2.50 out
    assert costs.estimate_cost_usd(long, "claude-haiku-5-5") == pytest.approx(0.0485)


def test_cost_prices_each_model_when_a_fallback_took_over():
    usage = SimpleNamespace(
        input_tokens=2_000_000,
        output_tokens=1_000_000,
        iterations=[
            SimpleNamespace(type="message", model="claude-opus-5-5", input_tokens=1_000_000, output_tokens=0),
            SimpleNamespace(
                type="fallback_message", model="claude-opus-4-8", input_tokens=1_000_000, output_tokens=1_000_000
            ),
        ],
    )

    # $4 on Opus 5.5, then $5 + $25 on Opus 4.8
    assert costs.estimate_cost_usd(usage, "claude-opus-4-8") == pytest.approx(34.0)


def test_cost_is_unknown_for_unpriced_model():
    usage = SimpleNamespace(input_tokens=10, output_tokens=10)

    assert costs.estimate_cost_usd(usage, "some-future-model") is None


# ---------- /ask JSON (the default) ----------

STRUCTURED = {
    "answer": "Acme's AI PM role is fully remote [acme-ai-pm].\n\nSources: acme-ai-pm:0",
    "confidence": "high",
    "sources_needed": False,
    "sources": ["acme-ai-pm:0"],
}


def test_json_returns_validated_answer_and_stats(fake_claude):
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "What is FastAPI?"})

    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == STRUCTURED
    assert body["model"] == main.MODEL
    assert body["tokens_used"] == 1_500
    assert body["usage"]["output_tokens"] == 500
    assert body["cost_usd"] == pytest.approx(0.00035)  # 1000 in x $0.10 + 500 out x $0.50 per million
    sent = fake_claude.calls[0]
    assert sent["output_config"]["effort"] == main.EFFORT
    assert sent["output_config"]["format"]["type"] == "json_schema"
    schema = sent["output_config"]["format"]["schema"]
    assert set(schema["required"]) == {"answer", "confidence", "sources_needed", "sources"}
    assert schema["additionalProperties"] is False
    assert fake_claude.last_stream.closed


def test_json_sends_history_before_question(fake_claude, fake_store):
    fake_claude.final_text = json.dumps(STRUCTURED)
    history = [{"role": "user", "content": "My name is Sam."}, {"role": "assistant", "content": "Hi Sam!"}]

    client.post("/ask", json={"question": "What's my name?", "history": history})

    assert fake_claude.calls[0]["messages"] == history + [
        {"role": "user", "content": grounded("What's my name?", fake_store)}
    ]


@pytest.mark.parametrize(
    "final_text",
    ['{"answer": "x"}', '{"answer": "x", "confidence": "certain", "sources_needed": false}', "not json"],
    ids=["missing-fields", "bad-enum", "not-json"],
)
def test_json_rejects_output_that_fails_validation(fake_claude, final_text):
    fake_claude.final_text = final_text

    r = client.post("/ask", json={"question": "hi"})

    assert r.status_code == 502
    assert "expected format" in r.json()["detail"]
    assert len(fake_claude.calls) == 2  # the first answer and one retry


def test_json_retries_once_after_a_malformed_answer(fake_claude):
    fake_claude.final_texts = ['{"answer": "x", "confidence": "certain", "sources_needed": false, "sources": []}']
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "hi"})

    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == STRUCTURED
    assert body["attempts"] == 2
    assert body["validation_errors"] == ["attempt 1: confidence: Input should be 'low', 'medium' or 'high'"]
    # Tokens and cost cover both calls.
    assert body["tokens_used"] == 3_000
    assert body["cost_usd"] == pytest.approx(0.0007)


def test_json_valid_first_answer_takes_one_attempt(fake_claude):
    fake_claude.final_text = json.dumps(STRUCTURED)

    body = client.post("/ask", json={"question": "hi"}).json()

    assert body["attempts"] == 1
    assert body["validation_errors"] == []
    assert len(fake_claude.calls) == 1


def test_force_bad_first_attempt_drops_the_schema_and_asks_for_bad_output(fake_claude, fake_store):
    fake_claude.final_texts = ['{"answer": "x", "confidence": "very high", "sources_needed": false, "sources": []}']
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "What is RAG?", "force_bad": True})

    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == STRUCTURED
    assert body["attempts"] == 2
    assert body["validation_errors"][0].startswith("attempt 1: confidence:")
    bad, good = fake_claude.calls
    assert "format" not in bad["output_config"]
    assert bad["messages"][-1]["content"] == grounded("What is RAG?", fake_store) + "\n\n" + main.BAD_OUTPUT_INSTRUCTION
    assert good["output_config"]["format"]["type"] == "json_schema"
    assert good["messages"][-1]["content"] == grounded("What is RAG?", fake_store)


def test_force_bad_is_rejected_with_stream(fake_claude):
    r = client.post("/ask", json={"question": "hi", "stream": True, "force_bad": True})

    assert r.status_code == 422
    assert fake_claude.calls == []


def test_json_refusal_returns_422(fake_claude):
    fake_claude.stop_reason = "refusal"
    fake_claude.final_text = "I can not help with that."

    r = client.post("/ask", json={"question": "something declined"})

    assert r.status_code == 422
    assert "declined" in r.json()["detail"]


def test_json_cut_off_answer_returns_502(fake_claude):
    fake_claude.stop_reason = "max_tokens"
    fake_claude.final_text = '{"answer": "A partial'

    r = client.post("/ask", json={"question": "hi"})

    assert r.status_code == 502
    assert "cut off" in r.json()["detail"]


def test_json_api_error_before_answer_returns_502_without_leaking_details(fake_claude):
    fake_claude.open_error = anthropic.InternalServerError(
        "secret internal detail", response=httpx2.Response(500, request=API_REQUEST), body=None
    )

    r = client.post("/ask", json={"question": "hi"})

    assert r.status_code == 502
    assert "secret internal detail" not in r.text


def test_json_api_error_mid_answer_returns_502(fake_claude):
    fake_claude.chunks = []
    fake_claude.error_after = anthropic.InternalServerError(
        "secret internal detail", response=httpx2.Response(529, request=API_REQUEST), body=None
    )

    r = client.post("/ask", json={"question": "hi"})

    assert r.status_code == 502
    assert "529" in r.json()["detail"]
    assert "secret internal detail" not in r.text
    assert fake_claude.last_stream.closed


def test_json_rejects_invalid_question(fake_claude):
    r = client.post("/ask", json={"question": " "})

    assert r.status_code == 422
    assert fake_claude.calls == []


def test_json_is_the_default_and_stream_is_opt_in(fake_claude):
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "hi"})

    assert r.headers["content-type"].startswith("application/json")
    assert "format" in fake_claude.calls[0]["output_config"]


def test_json_rejects_non_boolean_stream(fake_claude):
    r = client.post("/ask", json={"question": "hi", "stream": "maybe"})

    assert r.status_code == 422


# ---------- Retrieval (RAG) ----------


def test_ask_retrieves_five_chunks_for_the_question(fake_claude, fake_store):
    fake_claude.final_text = json.dumps(STRUCTURED)

    client.post("/ask", json={"question": "  Which roles are remote?  "})

    assert fake_store.searches == [("Which roles are remote?", 5)]


def test_grounding_prompt_holds_rules_chunks_and_question(fake_claude, fake_store):
    fake_claude.final_text = json.dumps(STRUCTURED)

    client.post("/ask", json={"question": "Which roles are remote?"})

    prompt = fake_claude.calls[0]["messages"][-1]["content"]
    assert prompt.startswith("Answer using ONLY the context below.")
    assert f'"{main.INSUFFICIENT_CONTEXT_ANSWER}"' in prompt
    assert "Cite the document_id of each chunk you used." in prompt
    assert "[document_id: acme-ai-pm | chunk 0]\nAcme seeks an AI Product Manager. Fully remote." in prompt
    assert "[document_id: globex-pm | chunk 2]\nGlobex pays" in prompt
    # The chunks come before the question, most similar first.
    assert prompt.index("acme-ai-pm") < prompt.index("globex-pm") < prompt.index("Question: Which roles are remote?")
    assert prompt.endswith("Question: Which roles are remote?")


def test_json_response_lists_retrieved_chunk_ids_and_keeps_cost(fake_claude):
    fake_claude.final_text = json.dumps(STRUCTURED)

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert body["retrieved_chunk_ids"] == ["acme-ai-pm:0", "globex-pm:2"]
    assert body["tokens_used"] == 1_500
    assert body["cost_usd"] == pytest.approx(0.00035)


def test_stream_done_event_lists_retrieved_chunk_ids(fake_claude):
    evts = events(client.post("/ask", json={"stream": True, "question": "Which roles are remote?"}))

    assert evts[-1]["type"] == "done"
    assert evts[-1]["retrieved_chunk_ids"] == ["acme-ai-pm:0", "globex-pm:2"]
    assert evts[-1]["tokens_used"] == 1_500


def test_empty_retrieval_still_asks_claude_with_no_context(fake_claude, fake_store):
    fake_store.hits = []
    fake_claude.final_text = json.dumps(STRUCTURED)

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert body["retrieved_chunk_ids"] == []
    assert main.NO_CHUNKS_CONTEXT in fake_claude.calls[0]["messages"][-1]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_retrieval_failure_returns_its_status_without_calling_claude(fake_claude, fake_store, stream):
    fake_store.error = vector_store.VectorStoreError("Rate limited by the OpenAI API. Try again shortly.")

    r = client.post("/ask", json={"question": "Which roles are remote?", "stream": stream})

    assert r.status_code == 502
    assert r.json()["detail"] == "Rate limited by the OpenAI API. Try again shortly."
    assert fake_claude.calls == []


def test_invalid_question_is_rejected_before_retrieval(fake_claude, fake_store):
    r = client.post("/ask", json={"question": ""})

    assert r.status_code == 422
    assert fake_store.searches == []


# ---------- The Sources: line ----------


def answer_with(text, sources):
    return main.StructuredAnswer(answer=text, confidence="high", sources_needed=False, sources=sources).answer


def test_sources_line_is_added_from_the_sources_field():
    assert answer_with("Up to three days a week.", ["doc1_handbook:5", "doc1_handbook:6"]) == (
        "Up to three days a week.\n\nSources: doc1_handbook:5, doc1_handbook:6"
    )


def test_refusal_ends_with_sources_none():
    assert answer_with(main.INSUFFICIENT_CONTEXT_ANSWER, []) == main.INSUFFICIENT_CONTEXT_ANSWER + "\n\nSources: none"


@pytest.mark.parametrize(
    "claudes_line",
    ["Sources: doc1_handbook:4", "**Sources:** doc1_handbook:4", "sources: none", "Sources:"],
)
def test_a_sources_line_claude_wrote_is_replaced_not_repeated(claudes_line):
    answer = answer_with(f"Up to three days a week.\n\n{claudes_line}\n\n", ["doc1_handbook:5"])

    assert answer == "Up to three days a week.\n\nSources: doc1_handbook:5"


def test_sources_mentioned_mid_answer_are_kept():
    text = "Sources: the handbook says three days.\n\nAsk your manager for more."

    assert answer_with(text, []) == text + "\n\nSources: none"


def test_answer_without_sources_fails_validation():
    with pytest.raises(ValidationError, match="sources"):
        main.StructuredAnswer.model_validate_json('{"answer": "x", "confidence": "high", "sources_needed": false}')


def test_json_response_ends_with_the_sources_line(fake_claude):
    fake_claude.final_text = json.dumps({**STRUCTURED, "answer": "Fully remote."})

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert body["answer"]["answer"] == "Fully remote.\n\nSources: acme-ai-pm:0"
    assert body["answer"]["sources"] == ["acme-ai-pm:0"]
    assert body["attempts"] == 1


def test_grounding_prompt_requires_a_sources_line(fake_claude):
    fake_claude.final_text = json.dumps(STRUCTURED)

    client.post("/ask", json={"question": "Which roles are remote?"})

    prompt = fake_claude.calls[0]["messages"][-1]["content"]
    assert "End every answer with a last line listing the chunks you used:" in prompt
    assert "Sources: <document_id>:<chunk>, <document_id>:<chunk>" in prompt
    assert "Sources: none" in prompt



# ---------- Metadata filtering ----------


def test_ask_without_a_filter_searches_everything(fake_claude, fake_store):
    fake_claude.final_text = json.dumps(STRUCTURED)

    client.post("/ask", json={"question": "Which roles are remote?"})

    assert fake_store.filters == [None]


@pytest.mark.parametrize("stream", [False, True])
def test_ask_passes_its_filter_to_retrieval(fake_claude, fake_store, stream):
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post(
        "/ask",
        json={"question": "Which roles are remote?", "filter": {"company": "Acme", "remote": True}, "stream": stream},
    )

    assert r.status_code == 200
    assert fake_store.filters == [{"company": "Acme", "remote": True}]


@pytest.mark.parametrize(
    "bad_filter",
    [{"text": "remote"}, {"source": ["a.txt", "b.txt"]}, {"source": {"$ne": "a.txt"}}, "source=a.txt"],
    ids=["chunk-text", "list-value", "operator", "not-an-object"],
)
def test_ask_rejects_an_invalid_filter(fake_claude, fake_store, bad_filter):
    r = client.post("/ask", json={"question": "Which roles are remote?", "filter": bad_filter})

    assert r.status_code == 422
    assert fake_store.searches == []
    assert fake_claude.calls == []


def test_a_chunk_cited_twice_is_listed_once():
    answer = main.StructuredAnswer(
        answer="Rotate it.", confidence="high", sources_needed=False, sources=["it:1", "sec:2", "it:1"]
    )

    assert answer.sources == ["it:1", "sec:2"]
    assert answer.answer.endswith("Sources: it:1, sec:2")


# Reranking


def reverse_scorer(query, texts):
    """Scores the last text highest, so reranking reverses the retrieval order."""
    return [float(i) for i in range(len(texts))]


@pytest.fixture
def fake_reranker(monkeypatch):
    calls = []

    def scorer(query, texts):
        calls.append((query, list(texts)))
        return reverse_scorer(query, texts)

    monkeypatch.setattr(main.reranking, "get_reranker", lambda: scorer)
    return calls


@pytest.mark.parametrize("stream", [False, True])
def test_ask_with_rerank_retrieves_candidates_and_reorders_them(fake_claude, fake_store, fake_reranker, stream):
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "Which roles are remote?", "rerank": True, "stream": stream})

    assert r.status_code == 200
    assert fake_store.searches == [("Which roles are remote?", 20)]  # candidates, not k=5
    assert fake_reranker[0][0] == "Which roles are remote?"
    final = r.json() if not stream else events(r)[-1]
    assert final["retrieved_chunk_ids"] == ["globex-pm:2", "acme-ai-pm:0"]
    assert final["rerank"] is True


def test_ask_without_rerank_never_calls_the_reranker(fake_claude, fake_store, fake_reranker):
    fake_claude.final_text = json.dumps(STRUCTURED)

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert fake_reranker == []
    assert fake_store.searches == [("Which roles are remote?", 5)]
    assert body["rerank"] is False


def test_ask_with_rerank_but_no_key_falls_back_to_retrieval_order(fake_claude, fake_store, monkeypatch):
    main.reranking.get_reranker.cache_clear()
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    fake_claude.final_text = json.dumps(STRUCTURED)

    body = client.post("/ask", json={"question": "Which roles are remote?", "rerank": True}).json()

    assert body["rerank"] is False
    assert "PINECONE_API_KEY" in body["rerank_error"]
    assert body["retrieved_chunk_ids"] == ["acme-ai-pm:0", "globex-pm:2"]  # retrieval order
    assert len(fake_claude.calls) == 1  # the question is still answered


@pytest.mark.parametrize("stream", [False, True])
def test_ask_falls_back_when_the_rerank_call_fails(fake_claude, fake_store, monkeypatch, stream):
    def failing(query, texts):
        raise vector_store.VectorStoreError("The Pinecone rerank request failed (TooManyRequestsError).")

    monkeypatch.setattr(main.reranking, "get_reranker", lambda: failing)
    fake_claude.final_text = json.dumps(STRUCTURED)

    r = client.post("/ask", json={"question": "Which roles are remote?", "rerank": True, "stream": stream})

    assert r.status_code == 200
    final = r.json() if not stream else events(r)[-1]
    assert final["rerank"] is False
    assert final["rerank_error"] == "The Pinecone rerank request failed (TooManyRequestsError)."
    assert final["retrieved_chunk_ids"] == ["acme-ai-pm:0", "globex-pm:2"]


def test_a_retrieval_failure_with_rerank_still_fails(fake_claude, fake_store, fake_reranker):
    fake_store.error = vector_store.VectorStoreError("Rate limited by the OpenAI API. Try again shortly.")

    r = client.post("/ask", json={"question": "Which roles are remote?", "rerank": True})

    assert r.status_code == 502
    assert fake_claude.calls == []


def test_ask_without_rerank_reports_no_rerank_error(fake_claude, fake_store):
    fake_claude.final_text = json.dumps(STRUCTURED)
    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()
    assert body["rerank"] is False and body["rerank_error"] is None


# Citation check


def test_citations_of_chunks_that_were_not_retrieved_are_dropped(fake_claude):
    fake_claude.final_text = json.dumps(
        {**STRUCTURED, "sources": ["acme-ai-pm:0", "doc10_handbook:10", "globex-pm:9"]}
    )

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert body["answer"]["sources"] == ["acme-ai-pm:0"]
    assert body["answer"]["answer"].endswith("Sources: acme-ai-pm:0")
    assert body["invalid_citations"] == ["doc10_handbook:10", "globex-pm:9"]


def test_valid_citations_are_left_alone(fake_claude):
    fake_claude.final_text = json.dumps({**STRUCTURED, "sources": ["globex-pm:2", "acme-ai-pm:0"]})

    body = client.post("/ask", json={"question": "Which roles are remote?"}).json()

    assert body["answer"]["sources"] == ["globex-pm:2", "acme-ai-pm:0"]
    assert body["invalid_citations"] == []


def test_grounding_prompt_has_a_partial_answer_rule():
    prompt = main.grounding_prompt("q", "ctx")
    assert "answers only part of the question" in prompt
    assert "If nothing in the context answers any part of the question" in prompt
    assert main.INSUFFICIENT_CONTEXT_ANSWER in prompt
