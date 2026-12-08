# AI Engineering Project

This repository holds the **Week 1 assignment**: a FastAPI service with an `/ask` endpoint
that answers questions with Claude (Anthropic), returning a structured answer with its token
count and cost. A Streamlit page and a Next.js chat UI sit in front of it, and it deploys to
Render. The capstone project for later in the course is described in [PROJECT.md](PROJECT.md).

**Live:** API at https://ask-api-tyer.onrender.com · Streamlit page at https://ask-demo.onrender.com

| File | What it is |
| --- | --- |
| `main.py` | The FastAPI app: `/ask`, `/ingest`, `/health`, structured output, validation guardrail |
| `vector_store.py` | Chunking, local embeddings and the Chroma vector store behind `/ingest` |
| `costs.py` | Per-model prices and the cost estimate |
| `demo_page.py` | Streamlit page that calls `/ask` |
| `frontend/` | Next.js chat UI with streaming answers |
| `test_main.py` | Tests for `/ask`, using a fake Claude client |
| `test_ingest.py` | Tests for `/ingest` and the vector store, using a fake embedder |
| `render.yaml` | Render Blueprint for the API and the Streamlit page |
| `MODEL_CHOICE.md` | Why the API uses Claude Haiku 5.5 |

## Setup

You need Python 3.13, Git, and an Anthropic API key from https://console.anthropic.com.
Node.js 20+ is needed only for the chat UI. The commands below are for PowerShell on Windows
unless marked otherwise.

1. Clone the repository:

   ```powershell
   git clone https://github.com/cajessh99/ai-engineering-project.git
   cd ai-engineering-project
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If activation fails with "running scripts is disabled", run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

3. Install the dependencies (the second file is for the Streamlit page):

   ```powershell
   pip install -r requirements.txt
   pip install -r requirements-ui.txt
   ```

4. Copy `.env.example` to `.env` and add your key:

   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

   `.env` is gitignored, so the key is never committed. Check with `git status`: `.env`
   should not appear.

5. Optional, for the chat UI:

   ```powershell
   cd frontend
   npm install
   ```

   The frontend needs no secrets. It calls the API at `http://127.0.0.1:8000`; to change
   that, copy `frontend/.env.example` to `frontend/.env.local` and edit `NEXT_PUBLIC_API_URL`.

## Run locally

Start the API (keep this terminal open):

```powershell
uvicorn main:app --reload
```

It runs at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs.
Then, in a second terminal, start either UI:

| UI | Command | Opens at |
| --- | --- | --- |
| Streamlit page | `streamlit run demo_page.py` | http://localhost:8501 |
| Chat UI | `cd frontend; npm run dev` | http://localhost:3000 |

The Streamlit page calls `http://127.0.0.1:8000` by default. To point it at another API,
set `API_URL` or change the URL in the page's sidebar.

## Try it with curl

Set `API` to the local or the live URL, then run the requests. Each `/ask` request is a
real, paid Claude call (a fraction of a cent).

**Git Bash** (or macOS/Linux):

```bash
API=http://127.0.0.1:8000            # or https://ask-api-tyer.onrender.com

# Health check
curl -s $API/health

# A JSON answer with answer, tokens_used and cost_usd
curl -s -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in one sentence?"}' | python -m json.tool

# Guardrail demo: the first answer is malformed on purpose, validation catches it, the retry passes
curl -s -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in one sentence?", "force_bad": true}' | python -m json.tool

# Streaming answer, printed as events arrive
curl -N -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in one sentence?", "stream": true}'

# Store a (made-up) job posting in the vector store. Free: no Claude call.
curl -s -X POST $API/ingest   -H "Content-Type: application/json"   -d '{"documents": [{"id": "example-1", "text": "AI Product Manager. Own the roadmap for LLM features. Remote.", "metadata": {"company": "Example Co"}}]}' | python -m json.tool
```

**PowerShell** uses `curl.exe` (plain `curl` can be an alias for a different command),
one line per request, with the quotes inside the JSON escaped:

```powershell
$API = "http://127.0.0.1:8000"       # or https://ask-api-tyer.onrender.com

curl.exe -s "$API/health"
curl.exe -s -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"What is RAG in one sentence?\"}'
curl.exe -s -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"What is RAG in one sentence?\", \"force_bad\": true}'
curl.exe -N -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"What is RAG in one sentence?\", \"stream\": true}'
curl.exe -s -X POST "$API/ingest" -H "Content-Type: application/json" -d '{\"documents\": [{\"id\": \"example-1\", \"text\": \"AI Product Manager. Own the roadmap for LLM features. Remote.\"}]}'
```

## Test

```powershell
pytest
cd frontend; npm run lint; npm run build
```

The tests use a fake Claude client and a fake embedder, so they run offline, cost nothing
and need no API key.

## Deploy to Render

`render.yaml` is a Render Blueprint for two free web services: `ask-api` (the FastAPI app)
and `ask-demo` (the Streamlit page). The Python version comes from `.python-version`.

1. Push the repository to GitHub.
2. In the Render dashboard, choose **New > Blueprint** and pick the repository.
3. When Render asks for the values marked `sync: false`, enter:
   - `ANTHROPIC_API_KEY` for `ask-api`: your Anthropic API key. It's stored in Render's
     environment variables, never in the repository.
   - `API_URL` for `ask-demo`: the `ask-api` service's URL, such as
     `https://ask-api-tyer.onrender.com`. If you don't know it yet, leave it blank, deploy,
     then add it under the `ask-demo` service's **Environment** tab once `ask-api` shows
     its URL. Saving it redeploys the page.
4. Wait for both services to show **Live**, then run the curl requests above with `API`
   set to the live URL.

Every push to `main` redeploys both services, which takes a few minutes. Free services
sleep after about 15 minutes idle, so the first request after a pause can take up to a
minute.

The free plan's disk is wiped on every redeploy and restart, so postings sent to `/ingest`
on Render don't last. Ingest them again after a deploy, or add a Render disk and point
`CHROMA_DIR` at it.

## API reference

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/` | `{"message": "Hello, world!"}` |
| GET | `/health` | `{"status": "ok"}` |
| POST | `/ask` | Claude's answer to a question |
| POST | `/ingest` | Stores documents in the vector store |

### `/ask` request

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `question` | string, 1–4000 characters | required | The question |
| `history` | list of turns | `[]` | Earlier turns, oldest first, alternating `{"role": "user", "content": "..."}` and `{"role": "assistant", "content": "..."}` |
| `stream` | boolean | `false` | Stream the answer as server-sent events (the chat UI uses this) |
| `force_bad` | boolean | `false` | Guardrail demo, JSON mode only (see below) |

### JSON response (the default)

Claude's output is constrained to a JSON schema (structured outputs), then validated with
Pydantic, so `answer` always has the same fields:

```json
{
  "answer": {
    "answer": "RAG (Retrieval-Augmented Generation) is a technique where a language model retrieves relevant information from an external source and uses it to generate grounded answers.",
    "confidence": "high",
    "sources_needed": false
  },
  "tokens_used": 511,
  "cost_usd": 0.000087,
  "model": "claude-haiku-5-5",
  "usage": {"input_tokens": 420, "output_tokens": 91, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
  "latency_ms": 1980,
  "attempts": 1,
  "validation_errors": []
}
```

| Field | Meaning |
| --- | --- |
| `answer` | `answer` (Markdown text, with a numbered list for steps or tips), `confidence` (`low`, `medium` or `high`) and `sources_needed` |
| `tokens_used` | Input, cached input and output tokens, across all attempts |
| `cost_usd` | Estimated cost from the prices in `costs.py`; `null` for a model with no listed price |
| `model` | The model that answered |
| `usage` | The token breakdown behind `tokens_used` |
| `latency_ms` | Time from request to finished answer |
| `attempts` | Calls to Claude it took to get a valid answer |
| `validation_errors` | What each rejected attempt got wrong; empty when the first answer was valid |

### Validation guardrail

Every JSON answer is validated against the `StructuredAnswer` schema before it's returned.
An answer that fails is rejected and requested once more. If the retry also fails, `/ask`
returns 502, so a malformed answer never reaches the caller.

With `"force_bad": true`, the first attempt drops the schema and asks Claude to set
`confidence` to `"very high"`, which isn't an allowed value. Validation rejects it, and the
retry returns a valid answer:

```json
"attempts": 2,
"validation_errors": ["attempt 1: confidence: Input should be 'low', 'medium' or 'high'"]
```

The Streamlit page has a **Guardrail demo (force_bad)** checkbox that does the same and
shows the caught error above the answer.

### Streaming response

With `"stream": true`, `/ask` responds with `text/event-stream`. Each event is a JSON object
on a `data:` line:

| Event | Meaning |
| --- | --- |
| `{"type": "text", "text": "..."}` | The next piece of the answer |
| `{"type": "done", "tokens_used": ..., "cost_usd": ..., ...}` | The answer is complete, with the same usage fields as a JSON answer |
| `{"type": "error", "message": "..."}` | The answer failed or was cut off partway |

### Errors

Errors come back as an HTTP status with a `detail` message:

| Status | When |
| --- | --- |
| 422 | Invalid request (for example an empty question, or `force_bad` with `stream`), or Claude declined to answer |
| 429 | Rate limited by the Anthropic API |
| 500 | No API key set, or the key is invalid |
| 502 | The Anthropic API failed, the answer was cut off, or it failed validation twice |

### `/ingest`

Splits each document into overlapping chunks of about 150 words, embeds them, and stores
them with their metadata in a Chroma collection in `chroma_db/` (gitignored; set
`CHROMA_DIR` to move it). Embeddings come from `all-MiniLM-L6-v2`, which runs locally:
Anthropic has no embeddings API, and a local model needs no extra key, costs nothing and
keeps posting text on the server. The model (about 80 MB) downloads on the first ingest.

| Field | Type | Meaning |
| --- | --- | --- |
| `documents` | list, 1–100 items, required | The documents to store |
| `documents[].id` | string, 1–200 characters, required | Stable ID, such as the posting URL. Sending the same ID again replaces that document |
| `documents[].text` | string, 1–100,000 characters, required | The document text |
| `documents[].metadata` | object of strings, numbers and booleans | Stored with every chunk, e.g. `title`, `company`, `url`. `doc_id` and `chunk_index` are reserved |

```json
{
  "documents": [{"id": "example-1", "chunks": 1}],
  "chunks_added": 1,
  "total_chunks": 12,
  "latency_ms": 190
}
```

The server logs document and chunk counts and timing, never document text.

## Model and cost

The API uses Claude Haiku 5.5, the lowest-cost Claude model, at about $0.0001 per question
and the same latency as Sonnet 5.5. [MODEL_CHOICE.md](MODEL_CHOICE.md) compares the options
and covers the risks. The backend logs the model, tokens, latency and cost of every request,
never the question or answer text.
