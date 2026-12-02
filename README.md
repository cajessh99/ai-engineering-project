# AI Engineering Project

A FastAPI backend with a `/ask` endpoint that streams answers from Claude, and a Next.js chat frontend (`frontend/`) styled after the Claude app.

## Setup

Requires Python 3.11+. These commands are for PowerShell on Windows.

1. Clone the repository and move into it:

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

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your Anthropic API key
   (get one at https://console.anthropic.com):

   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

   `.env` is gitignored, so the key never gets committed.

5. Install the frontend's dependencies (requires Node.js 20+):

   ```powershell
   cd frontend
   npm install
   ```

   The frontend needs no secrets. It calls the backend at `http://127.0.0.1:8000`;
   to change that, copy `frontend/.env.example` to `frontend/.env.local` and edit
   `NEXT_PUBLIC_API_URL`.

## Run

Start the backend and the frontend in two terminals:

```powershell
uvicorn main:app --reload
```

```powershell
cd frontend
npm run dev
```

Open http://localhost:3000 to chat. The API runs at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs.

### Streamlit demo page

`demo_page.py` is a small Streamlit page that sends questions to `POST /ask` and shows
the structured answer with its token count, cost and latency. With the API running:

```powershell
pip install -r requirements-ui.txt
streamlit run demo_page.py
```

It opens at http://localhost:8501. To point it at the deployed API, set `API_URL`
(or change the URL in the page's sidebar).

## Test

```powershell
pytest
cd frontend; npm run lint; npm run build
```

The tests use a fake Claude client, so they run offline and don't need an API key.

## Deploy to Render

`render.yaml` is a Render Blueprint for two free web services: `ask-api` (the FastAPI
backend) and `ask-demo` (the Streamlit page). The Python version comes from `.python-version`.

1. Push this repository to GitHub.
2. In the Render dashboard, choose **New > Blueprint** and pick the repository.
3. When Render asks for the values marked `sync: false`, enter:
   - `ANTHROPIC_API_KEY` for `ask-api`: your Anthropic API key. It is stored in Render's
     environment variables, never in the repository.
   - `API_URL` for `ask-demo`: the `ask-api` service's URL, such as `https://ask-api.onrender.com`.
     If you don't know it yet, leave it blank, deploy, then set it under the service's
     **Environment** tab once `ask-api` shows its URL.
4. Check the live API:

   ```powershell
   curl.exe https://<your-ask-api>.onrender.com/ask -H "Content-Type: application/json" -d '{\"question\": \"What is FastAPI?\"}'
   ```

Free services sleep after about 15 minutes idle, so the first request after a pause can
take a minute.

## Endpoints

| Method | Path      | Returns                                   |
| ------ | --------- | ----------------------------------------- |
| GET    | `/`       | `{"message": "Hello, world!"}`            |
| GET    | `/health` | `{"status": "ok"}`                        |
| POST   | `/ask`    | Claude's answer to `{"question": "...", "history": [...], "stream": false, "force_bad": false}` |

`history` is optional: earlier turns of the conversation, oldest first, alternating
`{"role": "user", "content": "..."}` and `{"role": "assistant", "content": "..."}`.

`stream` is optional. By default `/ask` returns one JSON answer; with `"stream": true`
(which the chat frontend sends) it streams the answer as server-sent events.

### JSON answers (the default)

Claude's output is constrained to a JSON schema (structured outputs), then validated
with Pydantic, so `answer` always has the same fields:

```json
{
  "answer": {
    "answer": "FastAPI is a Python web framework for building APIs.",
    "confidence": "high",
    "sources_needed": false
  },
  "tokens_used": 205,
  "cost_usd": 0.000055,
  "model": "claude-haiku-5-5",
  "usage": {"input_tokens": 120, "output_tokens": 85, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
  "latency_ms": 3400,
  "attempts": 1,
  "validation_errors": []
}
```

`confidence` is `low`, `medium` or `high`. If Claude declines, `/ask` returns 422; a
cut-off answer returns 502.

#### Validation guardrail

Every JSON answer is validated against `StructuredAnswer` before it's returned. An answer
that fails is rejected and requested once more; if the retry also fails, `/ask` returns 502,
so a malformed answer never reaches the caller. `attempts` says how many calls it took,
`validation_errors` lists what each rejected attempt got wrong, and `tokens_used` and
`cost_usd` cover every attempt.

To see it work, send `"force_bad": true` (JSON mode only). The first attempt drops the
schema and asks Claude to set `confidence` to `"very high"`, which validation rejects;
the retry returns a valid answer:

```bash
curl -s -X POST https://<your-ask-api>.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in one sentence?", "force_bad": true}' | python -m json.tool
```

The Streamlit page has a **Guardrail demo (force_bad)** checkbox that does the same.

```powershell
curl.exe http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"What is FastAPI?\"}'
```

### Streaming answers

With `"stream": true`, `/ask` responds with `text/event-stream`. Each event is a JSON
object on a `data:` line:

| Event                                   | Meaning                                    |
| --------------------------------------- | ------------------------------------------ |
| `{"type": "text", "text": "..."}`       | The next piece of the answer               |
| `{"type": "done", "tokens_used": ..., "cost_usd": ..., ...}` | The answer is complete, with the same usage fields as a JSON answer |
| `{"type": "error", "message": "..."}`   | The answer failed or was cut off partway   |

Example (`curl.exe -N` prints events as they arrive):

```powershell
curl.exe -N http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"What is FastAPI?\", \"stream\": true}'
```

In both modes, errors before the answer starts (invalid input, missing or bad API key,
rate limits) come back as ordinary HTTP errors with a `detail` message.

### Usage and cost

Every answer reports `tokens_used` (input, cached input and output tokens together),
the breakdown in `usage`, the `model` that answered,
`latency_ms` from request to finished answer, and `cost_usd`. The cost is an estimate
from the per-model prices in `costs.py`, at standard API rates; it is `null` for a model
with no price listed there. The chat shows these under each answer (hover for the
breakdown), and the backend logs them for every request, without the question or answer text.

Each request uses a small amount of paid Anthropic API usage. The API uses Claude Haiku 5.5;
[MODEL_CHOICE.md](MODEL_CHOICE.md) explains why.
