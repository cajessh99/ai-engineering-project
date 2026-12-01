# Model selection: Claude Haiku 5.5

The Week 1 `/ask` API uses **Claude Haiku 5.5** (`claude-haiku-5-5`). This page explains why,
what the choice risks, and when to revisit it.

## What the assignment needs

`/ask` answers short general questions and returns JSON with `answer`, `tokens_used` and
`cost_usd`. It runs for one week on a free Render service, with a Streamlit page and a chat UI
in front of it. So the model has to:

1. return a valid structured answer (the JSON schema in `main.py`), every time;
2. respond as fast as the larger models;
3. cost as little as possible, because every request is paid API usage.

Answer quality on hard reasoning, long documents or code matters little here. Those needs
belong to the capstone project later in the course.

## Options compared

Each model answered the same question ("Reply with one short sentence: what is FastAPI?")
through the same code, in JSON mode at `effort: medium`. Haiku and Sonnet ran 5 times each,
alternating, from the same machine against the real Anthropic API. Opus ran once, on the
live Render API, before the switch.

| Model | Price per million tokens (input / output) | Tokens used | Cost per answer (median) | Latency, median (range) |
| --- | --- | --- | --- | --- |
| Claude Opus 5.5 | $4.00 / $20.00 | 484 | $0.002848 | 3.4 s (1 run) |
| Claude Sonnet 5.5 | $2.00 / $10.00 | 500–502 | $0.001594 | 1.87 s (1.83–1.92 s) |
| **Claude Haiku 5.5** | **$0.10 / $0.50** | **488–503** | **$0.000073** | **1.92 s (1.76–2.13 s)** |

Latency is from request to complete answer. Haiku and Sonnet are within 50 ms of each other at
the median, which is less than either model's run-to-run spread, so they are equally fast on
this kind of request. Single runs vary more: one live Haiku answer took 2.7 s right after
deploying, and one live Sonnet answer took 2.8 s.

Haiku 5.5 charges $0.50 / $2.50 when a prompt is longer than 100K tokens. A single question
is a few hundred tokens, so only a very long chat history in the Next.js UI reaches that rate.
`costs.py` applies whichever rate the request falls under.

## Why Haiku 5.5

- **Cost.** About 22 times cheaper than Sonnet 5.5 and 40 times cheaper than Opus 5.5 per
  answer. A thousand questions like the one above cost about $0.07.
- **Latency.** The same as Sonnet 5.5 (about 1.9 s at the median) and faster than the single
  Opus 5.5 run. The switch cut cost without slowing the API down.
- **Fit for the task.** Short factual answers in a fixed JSON shape are what Haiku is built
  for. On the test question it gave the same one-sentence answer as Opus 5.5, with `confidence: high`.
- **Same code path.** Haiku 5.5 supports structured outputs, streaming and the `effort`
  setting, so the endpoint, response format and UIs didn't change.

## Risks and impact

| Risk | Impact | How it's handled |
| --- | --- | --- |
| Weaker answers on complex or multi-step questions | A shallower or less accurate answer | Acceptable for this assignment. Each answer carries `confidence` and `sources_needed`, so weak answers are flagged. |
| No server-side fallback on Haiku 5.5 | If a safety classifier declines a question, nothing retries it on another model | `/ask` returns 422 with a clear message. Everyday questions rarely trigger this. |
| Higher rate above 100K prompt tokens | A very long chat costs 5 times more per token | Still below Sonnet's rate. `costs.py` reports the true cost, and the API limits chat history size. |
| The tokenizer counts some text as more tokens than older models do | Token counts aren't comparable with older Haiku models | The cost per answer above already includes this. |
| Prices change | `cost_usd` drifts from the real bill | Prices live in one place, `costs.py`, and the Anthropic Console is the source of truth for billing. |

## When to revisit

Move to Sonnet 5.5 (change `MODEL` in `main.py`; its price is already in `costs.py`) if
answers are too often wrong or flagged `low` confidence, or if the API starts handling longer
or harder work, such as reasoning over documents. The capstone project should make its own
choice, measured against its own evaluation set.
