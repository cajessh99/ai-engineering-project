"""Tests for the Streamlit page (demo_page.py).

Streamlit's AppTest runs the page, and a fake stands in for `requests`, so
these tests run offline. The responses are shaped like the API's, with
made-up postings.
"""

from types import SimpleNamespace

import pytest
import requests
from streamlit.testing.v1 import AppTest

GROUNDED = {
    "model": "claude-haiku-5-5",
    "tokens_used": 2306,
    "usage": {"input_tokens": 2004, "output_tokens": 302, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    "latency_ms": 1500,
    "cost_usd": 0.000351,
    "answer": {
        "answer": "Acme's AI PM role is fully remote and pays $150k.\n\nSources: acme-ai-pm:0",
        "confidence": "high",
        "sources_needed": True,
        "sources": ["acme-ai-pm:0"],
    },
    "retrieved_chunk_ids": ["acme-ai-pm:0", "globex-pm:2"],
    "attempts": 1,
    "validation_errors": [],
}

REFUSED = {
    **GROUNDED,
    "answer": {
        "answer": "I don't have enough information to answer that.\n\nSources: none",
        "confidence": "high",
        "sources_needed": False,
        "sources": [],
    },
}


class FakeRequests:
    """Records each call and returns the next queued (status, body)."""

    def __init__(self):
        self.calls = []
        self.responses = []

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        status, body = self.responses.pop(0)
        return SimpleNamespace(status_code=status, json=lambda: body, text=str(body))


@pytest.fixture
def api(monkeypatch):
    fake = FakeRequests()
    monkeypatch.setattr(requests, "request", fake.request)
    monkeypatch.setenv("API_URL", "https://example-api.onrender.com/")
    return fake


def run_page():
    return AppTest.from_file("demo_page.py", default_timeout=30).run()


def ask(at, question="What is the remote work policy?"):
    at.text_area(key="question").set_value(question)
    at.button(key="ask").click()
    return at.run()


def markdown(at):
    return "\n".join(m.value for m in at.markdown)


def test_api_url_comes_from_the_environment(api):
    at = run_page()

    assert at.text_input(key="api_url").value == "https://example-api.onrender.com/"


def test_ask_posts_the_question_to_the_api(api):
    api.responses.append((200, GROUNDED))

    ask(run_page(), "Which roles are remote?")

    (call,) = api.calls
    assert call["method"] == "POST"
    assert call["url"] == "https://example-api.onrender.com/ask"
    assert call["json"] == {"question": "Which roles are remote?", "force_bad": False, "retrieval": "dense", "rerank": False}


def test_grounded_answer_shows_its_citations(api):
    api.responses.append((200, GROUNDED))

    at = ask(run_page())

    assert "Grounded answer" in at.success[0].value
    assert "cites 1 of the 2 retrieved chunks" in at.success[0].value
    text = markdown(at)
    assert "fully remote and pays \\$150k" in text  # $ escaped so it isn't read as math
    assert "**Sources:** `acme-ai-pm:0`" in text
    assert "✅ `acme-ai-pm:0`" in text
    assert "▫️ `globex-pm:2`" in text
    # The Sources line is shown once, as the citations, not again in the answer text.
    assert "Sources: acme-ai-pm:0" not in text


def test_refusal_is_shown_as_a_refusal(api):
    api.responses.append((200, REFUSED))

    at = ask(run_page(), "Who won the 2022 FIFA World Cup?")

    assert not at.success
    assert "Refused" in at.warning[0].value
    text = markdown(at)
    assert "I don't have enough information to answer that." in text
    assert "**Sources:** none" in text


def test_api_errors_are_shown(api):
    api.responses.append((502, {"detail": "The Pinecone request failed (ApiError)."}))

    at = ask(run_page())

    assert at.error[0].value == "HTTP 502: The Pinecone request failed (ApiError)."


def test_ingest_posts_the_document(api):
    api.responses.append((200, {"document_id": "acme-ai-pm", "chunks_indexed": 3, "status": "indexed"}))
    at = run_page()

    at.text_input(key="document_id").set_value("acme-ai-pm")
    at.text_input(key="source").set_value("acme.txt")
    at.text_area(key="text").set_value("AI Product Manager. Fully remote.")
    at.button(key="ingest").click()
    at = at.run()

    (call,) = api.calls
    assert call["url"] == "https://example-api.onrender.com/ingest"
    assert call["json"] == {
        "document_id": "acme-ai-pm",
        "text": "AI Product Manager. Fully remote.",
        "metadata": {"source": "acme.txt"},
    }
    assert "Indexed **acme-ai-pm** as 3 chunks." in at.success[0].value


def test_ingest_shows_the_apis_message_for_empty_input(api):
    api.responses.append((400, {"detail": "document_id and text are empty."}))
    at = run_page()

    at.button(key="ingest").click()
    at = at.run()

    assert api.calls[0]["json"] == {"document_id": "", "text": ""}
    assert at.error[0].value == "HTTP 400: document_id and text are empty."


def test_check_vector_store_shows_the_chunk_count(api):
    api.responses.append((200, {"status": "ok", "backend": "pinecone", "chunks": 65}))
    at = run_page()

    at.button(key="check_store").click()
    at = at.run()

    assert api.calls[0]["url"] == "https://example-api.onrender.com/health/vector-store"
    assert at.sidebar.success[0].value == "Connected to pinecone: 65 chunks stored"



def test_only_source_sends_a_metadata_filter(api):
    api.responses.append((200, GROUNDED))
    at = run_page()

    at.text_input(key="only_source").set_value("  acme.txt ")
    at = ask(at)

    assert api.calls[0]["json"]["filter"] == {"source": "acme.txt"}
    assert any("Filtered to source `acme.txt`" in c.value for c in at.caption)


def test_empty_source_sends_no_filter(api):
    api.responses.append((200, GROUNDED))

    ask(run_page())

    assert "filter" not in api.calls[0]["json"]


def test_retrieval_defaults_to_dense(api):
    api.responses.append((200, GROUNDED))

    at = ask(run_page())

    assert api.calls[0]["json"]["retrieval"] == "dense"
    assert any("by Dense (embeddings) retrieval" in c.value for c in at.caption)


def test_hybrid_retrieval_is_sent_and_shown(api):
    api.responses.append((200, {**GROUNDED, "retrieval": "hybrid"}))
    at = run_page()

    at.radio(key="retrieval").set_value("hybrid")
    at = ask(at)

    assert api.calls[0]["json"]["retrieval"] == "hybrid"
    assert any("by Hybrid (embeddings + keywords) retrieval" in c.value for c in at.caption)


def test_rerank_is_sent_and_shown(api):
    api.responses.append((200, {**GROUNDED, "retrieval": "hybrid", "rerank": True}))
    at = run_page()

    at.radio(key="retrieval").set_value("hybrid")
    at.checkbox(key="rerank").check()
    at = ask(at)

    assert api.calls[0]["json"]["rerank"] is True
    assert any("by Hybrid (embeddings + keywords) retrieval, reranked" in c.value for c in at.caption)


def test_a_rerank_fallback_is_shown(api):
    api.responses.append((200, {**GROUNDED, "rerank": False, "rerank_error": "The Pinecone rerank request failed (TooManyRequestsError)."}))
    at = run_page()

    at.checkbox(key="rerank").check()
    at = ask(at)

    assert any("Rerank didn't run (The Pinecone rerank request failed" in w.value for w in at.warning)
    assert at.success  # the answer itself still shows
