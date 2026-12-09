# Chunk size comparison

Run on 2026-12-09 with [`eval_retrieval.py`](../eval_retrieval.py). Raw scores and
per-question ranks are in
[`evals/results/2026-12-09-chunk-size.json`](../evals/results/2026-12-09-chunk-size.json).

## Setup

- **Corpus:** the course's six Northwind sample documents, a made-up company.
- **Questions:** 17, each labeled with the document that answers it
  ([`evals/northwind_questions.json`](../evals/northwind_questions.json)).
- **Chunking:** the app's own `chunk_text` (LangChain `RecursiveCharacterTextSplitter`),
  run at each size/overlap.
- **Embeddings:** OpenAI `text-embedding-3-small`, the model `/ingest` uses. The index is
  a throwaway in-memory Chroma index with cosine distance, so the live Pinecone index is
  untouched. At this size both stores rank by exact cosine, so the order is the same.
- **Metrics:**
  - **hit@k:** share of questions whose expected document appears in the top k chunks.
  - **MRR@k:** mean of 1/rank of the first chunk from that document, or 0 when it's missing.

  Production `/ask` uses k = 5.
- **Cost:** 339 texts embedded, about $0.001. No Claude calls.

```bash
python eval_retrieval.py --docs path/to/northwind-sample-docs \
  --settings 800:100 300:50 1500:200 -k 1 3 5 --out evals/results/2026-12-09-chunk-size.json
```

## Results

| chunk size/overlap | chunks | avg chars | hit@1 | MRR@1 | hit@3 | MRR@3 | hit@5 | MRR@5 |
|---|---|---|---|---|---|---|---|---|
| **800/100** (live setting) | 65 | 689 | 82% | 0.824 | 94% | 0.882 | 94% | 0.882 |
| 300/50 | 224 | 199 | **88%** | **0.882** | **100%** | **0.941** | **100%** | **0.941** |
| 1500/200 | 37 | 1292 | 76% | 0.765 | 88% | 0.824 | 88% | 0.824 |

**300/50 retrieves best at every k.** Retrieval gets worse as chunks get bigger: 1500/200 is
last on every measure.

### What each setting missed at k = 5

- **800/100:** "What is the procedure for reporting a workplace injury?" The answer is one
  sentence in `doc4_product.txt` ("People injuries follow site emergency procedures first,
  then Northwind incident process"), inside a section about robot incidents. In an
  800-character chunk that sentence is diluted by the robot text around it, so the
  security and handbook chunks about incidents rank above it.
- **1500/200:** the same question, plus "Can I store customer data on my personal
  devices?" The handbook says it in one line ("Storing customer data on personal devices
  is forbidden"), but the security policy's large chunks about devices and data took all
  five places.
- **300/50:** nothing.

## What this does and doesn't show

- **Small chunks win when the answer is one sentence.** A 200-character chunk is mostly that
  sentence, so its embedding is close to the question. Both misses were one-line answers
  inside longer sections.
- **This measures retrieval only, not answers.** At 300/50 the five chunks `/ask` sends to
  Claude total about 1,000 characters, against about 3,400 at 800/100. Answers that need
  several adjacent sentences, such as a list of conditions, may get only part of the
  context. The course version of this experiment found exactly that: 300/50 scored best on
  retrieval, but at K=8 the answer to a hotel question left out Airbnb, while 800/120 gave
  the complete answer.
- **17 questions is a small set.** One question is about 6 percentage points, so the gap
  between 800/100 and 300/50 comes down to one or two questions.

## Decision

**Keep 800/100 live for now.** 300/50 retrieves better, but answer quality hasn't been
measured on this stack, and the earlier course result suggests small chunks can cost
completeness. The 800/100 miss is a single keyword-heavy question ("injuries"). That is the
kind of question hybrid search (BM25 + embeddings) is meant to catch, so the next step is to
rerun this comparison with hybrid retrieval and reranking before changing the chunk size.
