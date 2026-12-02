"""Streamlit page that asks questions through the FastAPI /ask endpoint.

Run locally (with the API running on port 8000):
    streamlit run demo_page.py

Set API_URL to point it at another API, such as the deployed one on Render.
The page calls the API from the Streamlit server, so it needs no API key.
"""

import json
import os

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
# Long answers can take a while; a deployed API may also be waking up.
ASK_TIMEOUT_SECONDS = 180

st.set_page_config(page_title="Ask Claude", page_icon="✳", layout="centered")


def call(method: str, url: str, **kwargs) -> tuple[int | None, dict | str]:
    """Return (status code, parsed body); status is None if the API couldn't be reached."""
    try:
        r = requests.request(method, url, **kwargs)
    except requests.ConnectionError:
        return None, f"Could not reach {url}. Is the API running?"
    except requests.Timeout:
        return None, f"{url} took too long to answer."
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, r.text


# Characters Markdown treats specially; each is backslash-escaped in answers.
MARKDOWN_CHARS = set("\\`*_{}[]()<>#+-.!|$~=:")


def as_plain_text(text: str) -> str:
    """Escape Markdown so an answer shows exactly as written.

    The answer is plain prose, but Streamlit renders strings as Markdown: an
    answer starting "1) ..." became a numbered list, and "$5 or $10" would
    render as math. Escaping every Markdown character shows it as written;
    the trailing double spaces keep the answer's own line breaks.
    """
    escaped = "".join(f"\\{ch}" if ch in MARKDOWN_CHARS else ch for ch in text)
    return escaped.replace("\n", "  \n")


with st.sidebar:
    st.header("API")
    api_url = st.text_input("API base URL", DEFAULT_API_URL).rstrip("/")
    if st.button("Check health"):
        status, body = call("GET", f"{api_url}/health", timeout=60)
        if status == 200:
            st.success("API is up")
        else:
            st.error(body if status is None else f"HTTP {status}: {body}")
    st.caption("A free Render service sleeps when idle; the first request can take a minute.")

st.title("Ask Claude")
st.caption("Each question goes to `POST /ask`, which returns a structured answer with its token count and cost.")

with st.form("ask"):
    question = st.text_area("Question", "What is retrieval-augmented generation, in two sentences?", height=110)
    force_bad = st.checkbox(
        "Guardrail demo (force_bad)",
        help="The first attempt asks Claude for malformed output; validation rejects it and the API retries.",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if not question.strip():
        st.warning("Type a question first.")
        st.stop()

    with st.spinner("Asking Claude…"):
        status, body = call("POST", f"{api_url}/ask", json={"question": question, "force_bad": force_bad}, timeout=ASK_TIMEOUT_SECONDS)

    if status != 200 or not isinstance(body, dict):
        detail = body.get("detail", body) if isinstance(body, dict) else body
        st.error(detail if status is None else f"HTTP {status}: {detail}")
        st.stop()

    if body.get("validation_errors"):
        st.warning(
            f"Guardrail: validation rejected a malformed answer, and the retry passed "
            f"({body['attempts']} attempts).\n\n"
            + "\n".join(f"- `{err}`" for err in body["validation_errors"])
        )

    answer = body["answer"]
    st.subheader("Answer")
    st.markdown(as_plain_text(answer["answer"]))
    st.caption(
        f"Confidence: **{answer['confidence']}** · "
        + ("Worth checking against a source" if answer["sources_needed"] else "No sources needed")
    )

    cost = body.get("cost_usd")
    cols = st.columns(4)
    cols[0].metric("Tokens used", f"{body['tokens_used']:,}")
    cols[1].metric("Cost", "unknown" if cost is None else f"${cost:.4f}")
    cols[2].metric("Latency", f"{body['latency_ms'] / 1000:.1f} s")
    cols[3].metric("Model", body["model"].removeprefix("claude-"))

    with st.expander("Raw JSON response"):
        st.code(json.dumps(body, indent=2), language="json")
