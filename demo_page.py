"""Streamlit page for the RAG API: ingest documents with POST /ingest, ask with POST /ask.

Run locally:
    streamlit run demo_page.py

It calls http://127.0.0.1:8000 by default. Set API_URL (or change the URL in the
sidebar) to use another API, such as the deployed one on Render.

The API does all the work: chunking, embedding, retrieval and generation. This
page only sends requests and shows the responses, including the citations and
the retrieved chunks /ask returns. It needs no API keys.
"""

import json
import os
import re

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
# Long answers can take a while; a deployed API may also be waking up.
ASK_TIMEOUT_SECONDS = 180
INGEST_TIMEOUT_SECONDS = 120
# The API ends every answer with this line; the page shows the citations separately.
SOURCES_LINE = re.compile(r"\n*^Sources:.*\Z", re.MULTILINE)

st.set_page_config(page_title="Ask the docs", page_icon="✳", layout="centered")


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


def show_error(status: int | None, body: dict | str) -> None:
    detail = body.get("detail", body) if isinstance(body, dict) else body
    st.error(detail if status is None else f"HTTP {status}: {detail}")


def without_math(text: str) -> str:
    """Escape dollar signs so Streamlit doesn't render "$5 or $10" as math."""
    return text.replace("$", "\\$")


with st.sidebar:
    st.header("API")
    api_url = st.text_input("API base URL", DEFAULT_API_URL, key="api_url").rstrip("/")
    if st.button("Check vector store", key="check_store"):
        status, body = call("GET", f"{api_url}/health/vector-store", timeout=60)
        if status == 200:
            st.success(f"Connected to {body['backend']}: {body['chunks']} chunks stored")
        else:
            show_error(status, body)
    st.caption("A free Render service sleeps when idle; the first request can take a minute.")

st.title("Ask the docs")
st.caption(
    "Answers come only from documents ingested into the vector store, with the chunks they used. "
    "Retrieval and generation run in the API (`POST /ask`); this page just shows the result."
)

RETRIEVAL_LABELS = {"dense": "Dense (embeddings)", "hybrid": "Hybrid (embeddings + keywords)"}

ask_tab, ingest_tab = st.tabs(["Ask", "Ingest a document"])

with ask_tab:
    with st.form("ask"):
        question = st.text_area("Question", "What is the remote work policy?", height=90, key="question")
        only_source = st.text_input(
            "Only search this source (optional)",
            placeholder="e.g. doc5_it_acceptable_use.txt",
            help="Sends a metadata filter, so retrieval considers only chunks with this source. Leave empty to search everything.",
            key="only_source",
        )
        retrieval = st.radio(
            "Retrieval",
            ["dense", "hybrid"],
            format_func=RETRIEVAL_LABELS.get,
            horizontal=True,
            help="Hybrid adds BM25 keyword search to embedding search and merges the two rankings, "
            "which helps when the question shares exact words with the answer.",
            key="retrieval",
        )
        use_rerank = st.checkbox(
            "Rerank",
            help="Retrieve 20 candidates, then let a rerank model (bge-reranker-v2-m3 on Pinecone) "
            "read each one with the question and keep the best 5.",
            key="rerank",
        )
        force_bad = st.checkbox(
            "Guardrail demo (force_bad)",
            help="The first attempt asks Claude for malformed output; validation rejects it and the API retries.",
            key="force_bad",
        )
        asked = st.form_submit_button("Ask", type="primary", key="ask")

    if asked:
        if not question.strip():
            st.warning("Type a question first.")
            st.stop()

        payload = {"question": question, "force_bad": force_bad, "retrieval": retrieval, "rerank": use_rerank}
        if only_source.strip():
            payload["filter"] = {"source": only_source.strip()}
        with st.spinner("Retrieving chunks and asking Claude…"):
            status, body = call("POST", f"{api_url}/ask", json=payload, timeout=ASK_TIMEOUT_SECONDS)
        if status != 200 or not isinstance(body, dict):
            show_error(status, body)
            st.stop()

        if body.get("validation_errors"):
            st.warning(
                f"Guardrail: validation rejected a malformed answer, and the retry passed "
                f"({body['attempts']} attempts).\n\n"
                + "\n".join(f"- `{err}`" for err in body["validation_errors"])
            )

        if body.get("rerank_error"):
            st.warning(
                f"Rerank didn't run ({body['rerank_error']}), so the chunks are in retrieval order, "
                "the same as with Rerank off."
            )

        answer = body["answer"]
        cited = answer.get("sources", [])
        retrieved = body.get("retrieved_chunk_ids", [])

        if cited:
            st.success(f"**Grounded answer**: cites {len(cited)} of the {len(retrieved)} retrieved chunks")
        else:
            st.warning("**Refused**: the retrieved chunks don't answer this question, so the API declined to guess")

        st.markdown(without_math(SOURCES_LINE.sub("", answer["answer"]).strip()))

        st.markdown("**Sources:** " + (", ".join(f"`{c}`" for c in cited) if cited else "none"))
        st.caption(f"Confidence: **{answer['confidence']}**")

        with st.expander(f"Retrieved chunks ({len(retrieved)})", expanded=True):
            st.caption(
                f"The chunks retrieval put in the prompt, best match first, by "
                f"{RETRIEVAL_LABELS.get(body.get('retrieval', 'dense'), 'dense')} retrieval"
                f"{', reranked' if body.get('rerank') else ''}. "
                "✅ marks the ones the answer cites."
            )
            if "filter" in payload:
                st.caption(f"Filtered to source `{payload['filter']['source']}`.")
            for chunk_id in retrieved:
                st.markdown(f"{'✅' if chunk_id in cited else '▫️'} `{chunk_id}`")

        cost = body.get("cost_usd")
        cols = st.columns(4)
        cols[0].metric("Tokens used", f"{body['tokens_used']:,}")
        cols[1].metric("Cost", "unknown" if cost is None else f"${cost:.4f}")
        cols[2].metric("Latency", f"{body['latency_ms'] / 1000:.1f} s")
        cols[3].metric("Model", body["model"].removeprefix("claude-"))

        with st.expander("Raw JSON response"):
            st.code(json.dumps(body, indent=2), language="json")

with ingest_tab:
    st.caption(
        "Sends the text to `POST /ingest`, which chunks it, embeds it and stores it. Ingesting the same "
        "document_id again replaces it. The text goes to OpenAI for embeddings, so paste only public "
        "documents such as job postings, never personal data."
    )
    with st.form("ingest"):
        document_id = st.text_input("document_id", placeholder="e.g. acme-ai-pm or doc1_handbook", key="document_id")
        source = st.text_input("Source (optional)", placeholder="e.g. acme-ai-pm.txt", key="source")
        text = st.text_area("Text", height=220, placeholder="Paste the document text here", key="text")
        ingested = st.form_submit_button("Ingest", type="primary", key="ingest")

    if ingested:
        payload = {"document_id": document_id, "text": text}
        if source.strip():
            payload["metadata"] = {"source": source.strip()}
        with st.spinner("Chunking, embedding and storing…"):
            status, body = call("POST", f"{api_url}/ingest", json=payload, timeout=INGEST_TIMEOUT_SECONDS)
        if status == 200 and isinstance(body, dict):
            st.success(f"Indexed **{body['document_id']}** as {body['chunks_indexed']} chunks.")
        else:
            show_error(status, body)
