# AI Engineering Project

This repository holds the **Week 1 assignment**: a FastAPI service with an `/ask` endpoint
that answers questions with Claude (Anthropic), returning a structured answer with its token
count and cost. A Streamlit page and a Next.js chat UI sit in front of it, and it deploys to
Render. The capstone project for later in the course is described in [PROJECT.md](PROJECT.md).

**Live:** API at https://ask-api-tyer.onrender.com · Streamlit page at https://ask-demo.onrender.com

| File | What it is |
| --- | --- |
| `main.py` | The FastAPI app: `/ask` (with retrieval), `/ingest`, `/health`, structured output, validation guardrail |
| `vector_store.py` | Chunking, embeddings and the vector store behind `/ingest`: Pinecone or Chroma |
| `costs.py` | Per-model prices and the cost estimate |
| `demo_page.py` | Streamlit page: ingest a document with `/ingest`, ask with `/ask`, see citations or the refusal |
| `frontend/` | Next.js chat UI with streaming answers |
| `test_main.py` | Tests for `/ask`, using a fake Claude client and a fake vector store |
| `test_ingest.py` | Tests for `/ingest`, chunking and the Chroma store, using a fake embedder |
| `test_pinecone_store.py` | Tests for the Pinecone store and `/health/vector-store`, using fake Pinecone and OpenAI clients |
| `test_demo_page.py` | Tests for the Streamlit page, using Streamlit's AppTest and a fake `requests` |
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
set `API_URL` or change the URL in the page's sidebar. For the live API on Render:

```powershell
$env:API_URL = "https://ask-api-tyer.onrender.com"; .venv\Scripts\python.exe -m streamlit run demo_page.py
```

The page has two tabs. **Ask** sends a question to `/ask` and shows the answer with a
green "Grounded answer" banner and its `Sources:`, or a yellow "Refused" banner when the
docs don't cover the question, plus the retrieved chunks with the cited ones ticked.
**Ingest a document** sends a `document_id` and text to `/ingest`. The page only calls
the API: chunking, retrieval and generation all happen there, and it needs no keys.

## Try it with curl

Set `API` to the local or the live URL, then run the requests. Each `/ask` request is a
real, paid Claude call (a fraction of a cent) plus one OpenAI embeddings call. `/ask`
answers only from ingested postings, so run the `/ingest` request first.

**Git Bash** (or macOS/Linux):

```bash
API=http://127.0.0.1:8000            # or https://ask-api-tyer.onrender.com

# Health check
curl -s $API/health

# A JSON answer with answer, tokens_used and cost_usd
curl -s -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which roles are remote?"}' | python -m json.tool

# Guardrail demo: the first answer is malformed on purpose, validation catches it, the retry passes
curl -s -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which roles are remote?", "force_bad": true}' | python -m json.tool

# Streaming answer, printed as events arrive
curl -N -X POST $API/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which roles are remote?", "stream": true}'

# Is the vector store (Pinecone or Chroma) reachable and set up right? Free.
curl -s $API/health/vector-store | python -m json.tool

# Store a (made-up) job posting in the vector store. No Claude call.
curl -s -X POST $API/ingest \
  -H "Content-Type: application/json" \
  -d '{"document_id": "example-1", "text": "AI Product Manager. Own the roadmap for LLM features. Remote.", "metadata": {"source": "example-1.txt"}}' | python -m json.tool

# Which chunks does retrieval find for a question? One embeddings call, no Claude call.
curl -s -G $API/debug/retrieve --data-urlencode "q=remote AI PM roles" | python -m json.tool
```

**PowerShell** uses `curl.exe` (plain `curl` can be an alias for a different command),
one line per request, with the quotes inside the JSON escaped:

```powershell
$API = "http://127.0.0.1:8000"       # or https://ask-api-tyer.onrender.com

curl.exe -s "$API/health"
curl.exe -s -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"Which roles are remote?\"}'
curl.exe -s -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"Which roles are remote?\", \"force_bad\": true}'
curl.exe -N -X POST "$API/ask" -H "Content-Type: application/json" -d '{\"question\": \"Which roles are remote?\", \"stream\": true}'
curl.exe -s "$API/health/vector-store"
curl.exe -s -X POST "$API/ingest" -H "Content-Type: application/json" -d '{\"document_id\": \"example-1\", \"text\": \"AI Product Manager. Own the roadmap for LLM features. Remote.\", \"metadata\": {\"source\": \"example-1.txt\"}}'
curl.exe -s "$API/debug/retrieve?q=remote+AI+PM+roles"
```

## Batch ingest a folder

`ingest_folder.py` sends every `.txt` and `.md` file in a folder to `POST /ingest`, one
document per file: `document_id` is the file name without its extension and `source` is the
file name. Running it again replaces those documents rather than duplicating them. It calls
the API (local or live), so chunking and embedding still happen in FastAPI. It skips
`README.md` unless you pass `--include-readme`, and always skips `profile.md` and `.env`.

```bash
python ingest_folder.py path/to/docs --dry-run                                  # list what would be sent
python ingest_folder.py path/to/docs                                            # local server
python ingest_folder.py path/to/docs --api https://ask-api-tyer.onrender.com --meta tag=policy
```

It prints each file's chunk count and exits with 1 if any file failed (the rest still run).
A live run and the proof requests for the assignment are in
[`docs/proof-live.md`](docs/proof-live.md).

## Evaluate retrieval

`eval_retrieval.py` scores retrieval on its own (hit rate@k and MRR) at several chunk sizes,
at two levels: the **document level** (any chunk of the right document came back) and the
**answer level** (a chunk containing the answer came back). Each question in
`evals/northwind_questions.json` carries a short verbatim `expected_text` snippet of its answer.
The run stops if a snippet isn't in its document. It builds a throwaway in-memory index per setting with the app's chunker and embedding
model, so it doesn't touch Pinecone, and it makes no Claude calls:

```bash
python eval_retrieval.py --docs path/to/northwind-sample-docs --settings 800:100 300:50 1500:200 -k 1 3 5
python eval_retrieval.py --docs path/to/northwind-sample-docs --modes dense hybrid   # also compare hybrid search
python eval_retrieval.py --docs path/to/northwind-sample-docs --settings 800:100 \
  --modes dense hybrid dense+rerank hybrid+rerank      # and reranking (one Pinecone rerank call per question)
```

Results and what they mean: [`docs/chunk-size-comparison.md`](docs/chunk-size-comparison.md).

## Test

```powershell
pytest
cd frontend; npm run lint; npm run build
```

The tests use fakes for Claude, Pinecone and OpenAI, so they run offline, cost nothing
and need no API keys.

## Deploy to Render

`render.yaml` is a Render Blueprint for two free web services: `ask-api` (the FastAPI app)
and `ask-demo` (the Streamlit page). The Python version comes from `.python-version`.

1. Push the repository to GitHub.
2. In the Render dashboard, choose **New > Blueprint** and pick the repository.
3. When Render asks for the values marked `sync: false`, enter:
   - `ANTHROPIC_API_KEY` for `ask-api`: your Anthropic API key. It's stored in Render's
     environment variables, never in the repository.
   - `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` and `OPENAI_API_KEY` for `ask-api`: see
     [Vector store setup](#vector-store-setup). `VECTOR_STORE` is already set to `pinecone`
     in `render.yaml`.
   - `API_URL` for `ask-demo`: the `ask-api` service's URL, such as
     `https://ask-api-tyer.onrender.com`. If you don't know it yet, leave it blank, deploy,
     then add it under the `ask-demo` service's **Environment** tab once `ask-api` shows
     its URL. Saving it redeploys the page.
4. Wait for both services to show **Live**, then run the curl requests above with `API`
   set to the live URL. `/health/vector-store` should return `"status": "ok"`.

An existing Blueprint doesn't ask for `sync: false` values added later. If `ask-api` was
deployed before the Pinecone settings existed, add `PINECONE_API_KEY`,
`PINECONE_INDEX_NAME` and `OPENAI_API_KEY` under its **Environment** tab yourself.

Every push to `main` redeploys both services, which takes a few minutes. Free services
sleep after about 15 minutes idle, so the first request after a pause can take up to a
minute.

On Render, `/ingest` stores postings in Pinecone, so they survive redeploys. Chroma would
lose them: the free plan's disk is wiped on every redeploy and restart.

## API reference

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/` | `{"message": "Hello, world!"}` |
| GET | `/health` | `{"status": "ok"}` |
| GET | `/health/vector-store` | Whether the vector store is reachable and set up right (see below) |
| POST | `/ask` | Claude's answer to a question, grounded in the ingested postings |
| POST | `/ingest` | Chunks, embeds and stores one document in the vector store |
| GET | `/debug/retrieve?q=...` | The chunks retrieval finds for a question, without calling Claude |

### How `/ask` answers

`/ask` is retrieval-augmented. For each question it:

1. Embeds the question with `text-embedding-3-small` (the same model `/ingest` uses).
   Only the question is embedded, not the `history`.
2. Retrieves the 5 closest chunks (`ASK_RETRIEVE_K` in `main.py`) from the vector store.
3. Puts them in the grounding prompt below, in place of the bare question, and sends it
   to Claude after the `history`.
4. Returns Claude's answer with `retrieved_chunk_ids`, the chunks it was given.

The grounding prompt (`GROUNDING_TEMPLATE` in `main.py`):

```text
Answer using ONLY the context below. Do not use outside knowledge.
If the context answers only part of the question, answer that part, cite it, and say
plainly what the context doesn't cover.
If nothing in the context answers any part of the question, say exactly:
"I don't have enough information to answer that."
Cite the document_id of each chunk you used.
End every answer with a last line listing the chunks you used:
Sources: <document_id>:<chunk>, <document_id>:<chunk>
If you used no chunks, end with:
Sources: none

Context:
{retrieved_chunks}

Question: {question}
```

Each chunk in `{retrieved_chunks}` is headed `[document_id: <id> | chunk <n>]`, most
similar first. When retrieval finds nothing, the context reads `(No chunks were
retrieved.)`, and Claude should give the fixed refusal sentence.

Every answer ends with a `Sources:` line, such as `Sources: doc1_handbook:4,
doc1_handbook:5`, or `Sources: none` for a refusal. In JSON mode it's guaranteed: the
output schema requires a `sources` list (the `document_id:chunk` IDs Claude used), and the
server builds the line from it, replacing any `Sources:` line Claude wrote itself. Claude
often leaves the line out of short answers when only the prompt asks for it. Streamed
answers have no schema, so there the prompt alone asks for the line.

**Partial answers.** The rule for questions the context answers only in part was added after
a live test. With only "answer, or give the fixed refusal", Claude flipped between the two
from run to run: across 3 runs each, the mileage question (the docs give a rate only for
trips over 50 miles) was refused twice, and the workplace-injury question once. With the
partial-answer rule, both were answered 3 times out of 3, with citations, and the
CEO-salary question was still refused 3 times out of 3. The fixed refusal is now for
questions nothing in the context touches.

**Citation check.** Claude sometimes cites a chunk it wasn't given, such as
`doc10_handbook:10` (no such document) or `doc6_facilities:10` (that document has 4
chunks). JSON answers keep only citations among `retrieved_chunk_ids`, rebuild the
`Sources:` line from them, and list the removed IDs in `invalid_citations`. Streamed
answers go out as Claude writes them, so they aren't checked.

### `/ask` request

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `question` | string, 1–4000 characters | required | The question |
| `history` | list of turns | `[]` | Earlier turns, oldest first, alternating `{"role": "user", "content": "..."}` and `{"role": "assistant", "content": "..."}` |
| `stream` | boolean | `false` | Stream the answer as server-sent events (the chat UI uses this) |
| `force_bad` | boolean | `false` | Guardrail demo, JSON mode only (see below) |
| `filter` | object | `{}` | Retrieve only chunks whose metadata matches every key, such as `{"source": "doc3_security.txt"}` or `{"company": "Acme", "remote": true}`. Values are strings, numbers or booleans; `text` can't be used. See [Metadata filtering](#metadata-filtering) |
| `retrieval` | `"dense"` or `"hybrid"` | `"dense"` | How chunks are retrieved: embeddings only, or embeddings fused with BM25 keyword search. See [Hybrid search](#hybrid-search) |
| `rerank` | boolean | `false` | Retrieve 20 candidates, then keep the 5 a rerank model scores highest. Works with either `retrieval`. See [Reranking](#reranking) |

The JSON response and the stream's `done` event echo `retrieval` and `rerank`.

### Metadata filtering

Retrieval ranks chunks by meaning, which is bad at hard constraints such as "only this
company" or "only this document". A `filter` narrows the search first: only chunks whose
metadata matches every key are ranked. Any metadata given to `/ingest` can be filtered on,
plus `document_id`, `chunk_index` and `source`. Both stores apply it (Chroma's `where`,
Pinecone's `filter`), and the logs record only the filter's keys, never its values.

Before and after, run against the live Pinecone index with the Northwind docs:

```bash
# Before: no filter
curl -s -X POST $API/ask -H "Content-Type: application/json" \
  -d '{"question": "What are the rules about secrets and credentials?"}'

# After: only the IT acceptable-use policy
curl -s -X POST $API/ask -H "Content-Type: application/json" \
  -d '{"question": "What are the rules about secrets and credentials?",
       "filter": {"source": "doc5_it_acceptable_use.txt"}}'
```

| | Retrieved chunks | Answer |
| --- | --- | --- |
| Before | `doc3_security:1`, `doc3_security:2`, `doc5_it_acceptable_use:1`, `doc3_security:5`, `doc5_it_acceptable_use:2` | 8 rules mixing the security policy (password length, MFA, service accounts) and the IT policy, $0.00045 |
| After | `doc5_it_acceptable_use:1`, `:2`, `:3`, `:0` (that doc has only 4 chunks) | 3 rules, all from the IT policy (no shared SSO sessions, secrets scanners on git push, rotate a leaked credential), $0.00027 |

A filter that matches nothing retrieves no chunks, so Claude gives the refusal. The
Streamlit page's **Only search this source** box sends `{"source": ...}`.

### Hybrid search

Embedding search matches meaning, so it can miss a chunk whose answer is one sentence among
unrelated text, even when the sentence uses the question's exact words. Keyword search
(BM25) scores those exact words. With `"retrieval": "hybrid"` (or `mode=hybrid` on
`/debug/retrieve`), the API runs both and merges the two rankings by reciprocal rank
fusion (RRF):

1. Embedding search returns the top `max(20, 4k)` chunks.
2. BM25 scores every stored chunk against the question and keeps its top `max(20, 4k)`.
   Words are lowercased, stopwords are dropped and plurals are folded, so "injury" matches
   "injuries". The same metadata `filter` applies.
3. Each chunk scores `1/(60 + rank)` in each list it appears in. The top `k` by total go to
   Claude.

RRF uses only ranks, so BM25 scores and cosine similarities never need a common scale. The
BM25 index is built in memory from every stored chunk on first use, rebuilt after each
`/ingest`, and reloaded at least once a minute. That suits hundreds to a few thousand
chunks. Why it runs in the app and not in Pinecone is in
[ADR 0002](docs/adr/0002-hybrid-search-in-app-bm25.md).

Measured on the Northwind docs, hybrid matched or beat dense at every chunk size and k, and
fixed every dense miss ([full results](docs/chunk-size-comparison.md#hybrid-search)):

| Chunk size | Dense hit@5 / MRR@5 | Hybrid hit@5 / MRR@5 |
| --- | --- | --- |
| 800/100 (live) | 94% / 0.882 | **100% / 0.912** |
| 300/50 | 100% / 0.941 | **100% / 0.971** |
| 1500/200 | 88% / 0.824 | **100% / 0.912** |

The Streamlit page's **Retrieval** switch sends `dense` or `hybrid`.

### Reranking

With `"rerank": true` (`rerank=true` on `/debug/retrieve`), retrieval runs in two stages:

1. Dense or hybrid retrieval returns `max(20, 4k)` candidates instead of `k`.
2. Pinecone's hosted rerank model, `bge-reranker-v2-m3`, reads the question together with
   each candidate and scores how well it answers. The top `k` by that score go to Claude, in
   that order.

Embedding search compares two vectors made separately. A reranker (a cross-encoder) reads
the question and the chunk together, so it judges relevance more precisely, but it costs a
model call per question, so it only sees the shortlist. It is called through the Pinecone
SDK the app already uses, so it needs `PINECONE_API_KEY` even with Chroma. Only the question
and chunk texts are sent.

**If reranking fails** (no key, rate limit, used-up quota, Pinecone down), the request
doesn't: it uses the first `k` candidates in retrieval order, the same chunks as with
rerank off, and reports `"rerank": false` with the reason in `rerank_error` (also in the
stream's `done` event and on `/debug/retrieve`). The server logs the fallback. A
retrieval failure still fails the request. The Streamlit page shows a warning when
reranking fell back.

Measured on the Northwind docs at 800/100 ([full results](docs/chunk-size-comparison.md#reranking)):

| Retrieval | hit@1 | hit@5 | MRR@5 |
| --- | --- | --- | --- |
| dense | 82% | 94% | 0.882 |
| hybrid | 82% | 100% | 0.912 |
| dense + rerank | **94%** | **100%** | **0.953** |
| hybrid + rerank | **94%** | **100%** | **0.953** |

Reranking puts the right document first far more often. The one question it doesn't, the
workplace-injury question, has its answer in one sentence of a chunk that is otherwise
about robots: the reranker scores the whole chunk and ranks it 5th, while hybrid alone ranks
it 2nd. The Streamlit page's **Rerank** box sends `rerank`.

### JSON response (the default)

Claude's output is constrained to a JSON schema (structured outputs), then validated with
Pydantic, so `answer` always has the same fields:

```json
{
  "answer": {
    "answer": "The AI Product Manager role at example-1 is remote [example-1].\n\nSources: example-1:0",
    "confidence": "high",
    "sources_needed": false,
    "sources": ["example-1:0"]
  },
  "tokens_used": 511,
  "cost_usd": 0.000087,
  "model": "claude-haiku-5-5",
  "usage": {"input_tokens": 420, "output_tokens": 91, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
  "latency_ms": 1980,
  "attempts": 1,
  "validation_errors": [],
  "retrieved_chunk_ids": ["example-1:0"]
}
```

| Field | Meaning |
| --- | --- |
| `answer` | `answer` (Markdown text, with a numbered list for steps or tips, ending with the `Sources:` line), `confidence` (`low`, `medium` or `high`), `sources_needed`, and `sources` (the `document_id:chunk` IDs the answer used) |
| `tokens_used` | Input, cached input and output tokens, across all attempts |
| `cost_usd` | Estimated cost from the prices in `costs.py`; `null` for a model with no listed price |
| `model` | The model that answered |
| `usage` | The token breakdown behind `tokens_used` |
| `latency_ms` | Time from request to finished answer |
| `attempts` | Calls to Claude it took to get a valid answer |
| `validation_errors` | What each rejected attempt got wrong; empty when the first answer was valid |
| `retrieved_chunk_ids` | The chunks put in the prompt, as `document_id:chunk_index`, most similar first |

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
| `{"type": "done", "tokens_used": ..., "cost_usd": ..., "retrieved_chunk_ids": [...], ...}` | The answer is complete, with the same usage fields and chunk IDs as a JSON answer |
| `{"type": "error", "message": "..."}` | The answer failed or was cut off partway |

### Errors

Errors come back as an HTTP status with a `detail` message:

| Status | When |
| --- | --- |
| 422 | Invalid request (for example an empty question, or `force_bad` with `stream`), or Claude declined to answer |
| 429 | Rate limited by the Anthropic API |
| 500 | No API key set, or the key is invalid (Anthropic, OpenAI or the vector store's), or the vector store is misconfigured |
| 502 | The Anthropic API, OpenAI embeddings or the vector store failed, the answer was cut off, or it failed validation twice |

### Vector store setup

`/ingest` embeds every chunk with OpenAI `text-embedding-3-small`, so it always needs
`OPENAI_API_KEY`. It writes to one of two stores, chosen by `VECTOR_STORE` in `.env`:

| `VECTOR_STORE` | Store | Also needs |
| --- | --- | --- |
| `chroma` (default) | Chroma, on local disk in `chroma_db/` (gitignored; `CHROMA_DIR` moves it). For working without a Pinecone account | Nothing |
| `pinecone` | A Pinecone index (hosted). Used on Render, where local disk is wiped on every deploy | `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` |

The same embedding model embeds documents at ingest and questions at search time. The
model is set in `vector_store.py`, not `.env`, because vectors from two models can't be
compared: changing it means a new index and ingesting everything again.

To use Pinecone:

1. Create the index once, from the project folder with `PINECONE_API_KEY` and
   `PINECONE_INDEX_NAME` in `.env`. The app never creates it:

   ```powershell
   .venv\Scripts\python.exe -c "import os; from dotenv import load_dotenv; load_dotenv('.env'); from pinecone import Pinecone; Pinecone(api_key=os.environ['PINECONE_API_KEY']).indexes.create(name=os.environ['PINECONE_INDEX_NAME'], schema={'fields': {'embedding': {'type': 'dense_vector', 'dimension': 1536, 'metric': 'cosine'}}}, timeout=180)"
   ```

   This makes a serverless index (AWS us-east-1) whose only field is `embedding`, a
   1536-dimension cosine vector that the app fills with its own OpenAI embeddings.
   **Don't use the console's `text-embedding-3-small` preset.** It makes an index that
   embeds text itself and has no field for the app's vectors, and the app rejects it at
   startup.
2. Put the settings in `.env` locally, and in `ask-api`'s **Environment** tab on Render:

   ```
   VECTOR_STORE=pinecone
   PINECONE_API_KEY=...
   PINECONE_INDEX_NAME=your-index-name
   OPENAI_API_KEY=sk-...
   ```

   `PINECONE_NAMESPACE` is optional (default `postings`).
3. Restart the API and call `/health/vector-store`.

Ingested text goes to OpenAI to be embedded. Job postings are public, so that's fine. Never ingest `profile.md` or the salary floor: personal data goes only to the
Anthropic API (see `CLAUDE.md`).

`GET /health/vector-store` connects to the store and checks it without calling OpenAI, so
it costs nothing. When the store is reachable and the index has the right dimension, it
returns 200:

```json
{
  "status": "ok",
  "backend": "pinecone",
  "index": "postings",
  "namespace": "postings",
  "vector_field": "embedding",
  "dimension": 1536,
  "embedding_model": "text-embedding-3-small",
  "chunks": 12,
  "latency_ms": 85
}
```

Otherwise it returns 503 with the reason, such as a missing setting, a rejected key, a
missing index, or a schema the app can't write to (no 1536-dimension cosine vector field,
or a field Pinecone embeds itself). Keys never appear in the response or the logs.

### `/ingest`

Indexes one document per request:

1. Splits the text with LangChain's `RecursiveCharacterTextSplitter` into chunks of up to
   800 characters that overlap by up to 100. It breaks at paragraphs, then lines, then
   words. `CHUNK_SIZE` and `CHUNK_OVERLAP` in `.env` change the sizes.
2. Embeds each chunk with `text-embedding-3-small`. That costs about $0.02 per million
   tokens, or roughly $0.00002 for a typical posting. It never calls Claude.
3. Upserts the chunks into the vector store with `document_id`, `chunk_index` and
   `source` metadata. Sending the same `document_id` again replaces that document.

| Field | Type | Meaning |
| --- | --- | --- |
| `document_id` | string, up to 200 characters, required | Stable ID, such as the posting URL or a filename |
| `text` | string, up to 100,000 characters, required | The document text |
| `metadata` | object of strings, numbers and booleans | Optional. `source`, such as the filename, is stored with every chunk (`"unknown"` if left out), and so is anything else, e.g. `company`. `document_id`, `chunk_index` and `text` are reserved |

```json
{"document_id": "example-1", "chunks_indexed": 1, "status": "indexed"}
```

| Status | When |
| --- | --- |
| 400 | Empty input: no body, or a blank `document_id` or `text`. The `detail` says which |
| 422 | Malformed input, such as text over 100,000 characters or a reserved metadata key |
| 500 | Setup problem: a missing or rejected key, a missing index, the wrong dimension |
| 502 | Pinecone or OpenAI failed |

The server logs the text length, chunk count and timing, never the text.

### `/debug/retrieve`

Checks retrieval before it feeds `/ask`. Embeds `q` with the same model `/ingest` uses and
returns the closest chunks, most similar first. It never calls Claude; it costs one
embeddings call.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `q` | required | The question. Missing or blank returns 400 |
| `k` | `5` | How many chunks to return, 1–20 |
| `filter` | none | Metadata filter as JSON, such as `{"source": "doc3_security.txt"}`, the same as `/ask`'s. Invalid JSON or values return 400 |
| `rerank` | `false` | Rerank 20 candidates and keep the best `k`, the same as `/ask`'s `rerank`. Chunks then carry `rerank_score`, and the response names the `rerank_model` |
| `mode` | `dense` | `dense` or `hybrid`, the same as `/ask`'s `retrieval`. Hybrid chunks also carry `keyword_score` (BM25, `null` when no word matched) and `fused_score` (the RRF score they're ordered by); `similarity` is `null` for a chunk only keyword search found |

```json
{
  "query": "remote AI PM roles",
  "backend": "chroma",
  "embedding_model": "text-embedding-3-small",
  "retrieval": "dense",
  "rerank": false,
  "rerank_model": null,
  "chunks": [
    {
      "document_id": "example-1",
      "chunk_index": 0,
      "similarity": 0.4445,
      "keyword_score": null,
      "fused_score": null,
      "rerank_score": null,
      "source": "example-1.txt",
      "metadata": {},
      "text": "AI Product Manager. Own the roadmap for LLM features. Remote."
    }
  ],
  "latency_ms": 723
}
```

`similarity` is cosine similarity: 1 is identical, 0 is unrelated. With
`text-embedding-3-small`, a relevant chunk often scores only 0.3–0.6, so compare scores
with each other rather than against a fixed bar. The question is in the URL, so the server
strips query strings from its access log, and its own log line holds only the mode, `k`,
the hit count and timing.

## Model and cost

The API uses Claude Haiku 5.5, the lowest-cost Claude model, at about $0.0001 per question
and the same latency as Sonnet 5.5. [MODEL_CHOICE.md](MODEL_CHOICE.md) compares the options
and covers the risks. The backend logs the model, tokens, latency and cost of every request,
never the question or answer text.
