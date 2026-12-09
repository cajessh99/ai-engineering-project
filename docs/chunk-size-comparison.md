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

## Hybrid search

The same run, repeated with `--modes dense hybrid`. Hybrid fuses embedding search with BM25
keyword search (see [ADR 0002](adr/0002-hybrid-search-in-app-bm25.md)). Raw results are in
[`evals/results/2026-12-09-hybrid.json`](../evals/results/2026-12-09-hybrid.json).

```bash
python eval_retrieval.py --docs path/to/northwind-sample-docs \
  --settings 800:100 300:50 1500:200 --modes dense hybrid -k 1 3 5 --out evals/results/2026-12-09-hybrid.json
```

| mode | chunk size/overlap | hit@1 | MRR@1 | hit@3 | MRR@3 | hit@5 | MRR@5 |
|---|---|---|---|---|---|---|---|
| dense | 800/100 | 82% | 0.824 | 94% | 0.882 | 94% | 0.882 |
| **hybrid** | 800/100 | 82% | 0.824 | **100%** | **0.912** | **100%** | **0.912** |
| dense | 300/50 | 88% | 0.882 | 100% | 0.941 | 100% | 0.941 |
| **hybrid** | 300/50 | **94%** | **0.941** | 100% | **0.971** | 100% | **0.971** |
| dense | 1500/200 | 76% | 0.765 | 88% | 0.824 | 88% | 0.824 |
| **hybrid** | 1500/200 | **88%** | **0.882** | 88% | **0.882** | **100%** | **0.912** |

- **Hybrid never did worse than dense,** at any chunk size or k.
- **It fixed every dense miss at k = 5.** BM25 matched "injury" to "injuries" in
  `doc4_product`, and "customer data" plus "personal devices" to the handbook's one-line
  rule.
- **The biggest gains are at larger chunks,** where a one-sentence answer is most diluted
  in its chunk's embedding. Keyword scoring doesn't care what else is in the chunk.
- **Checked on the live Pinecone index:** the injury question's dense top 5 had no
  `doc4_product` chunk, and hybrid put `doc4_product:6`, the chunk with the answer, at
  rank 2.

## Reranking

Reranking at the live 800/100 setting: retrieve 20 candidates by dense or hybrid search,
then keep the 5 that Pinecone's `bge-reranker-v2-m3` scores highest. Raw results are in
[`evals/results/2026-12-09-rerank.json`](../evals/results/2026-12-09-rerank.json). The run
made 34 rerank calls (17 questions × 2 rerank modes).

```bash
python eval_retrieval.py --docs path/to/northwind-sample-docs --settings 800:100 \
  --modes dense hybrid dense+rerank hybrid+rerank -k 1 3 5 --out evals/results/2026-12-09-rerank.json
```

| mode | hit@1 | MRR@1 | hit@3 | MRR@3 | hit@5 | MRR@5 |
|---|---|---|---|---|---|---|
| dense | 82% | 0.824 | 94% | 0.882 | 94% | 0.882 |
| hybrid | 82% | 0.824 | 100% | 0.912 | 100% | 0.912 |
| dense+rerank | **94%** | **0.941** | 94% | **0.941** | 100% | **0.953** |
| hybrid+rerank | **94%** | **0.941** | 94% | **0.941** | 100% | **0.953** |

Questions whose expected document wasn't ranked first:

| mode | not first |
|---|---|
| dense | workplace injury (missed), laptop for personal use (2nd), social media policy (2nd) |
| hybrid | robot recharge time (2nd), workplace injury (2nd), laptop for personal use (2nd) |
| dense+rerank, hybrid+rerank | workplace injury (5th) |

- **Reranking fixes ranking.** 16 of 17 questions get the right document first, against 14
  for dense or hybrid alone. That matters most when Claude is given fewer chunks, or for
  the first chunk the answer leans on.
- **Hybrid fixes recall, and reranking can partly undo it.** The injury answer is one
  sentence inside a chunk about robot incidents. BM25 finds that sentence's words. The
  reranker scores the whole chunk, sees mostly robot text, and ranks it 5th: still in the
  top 5, but lower than hybrid alone put it (2nd).
- **Dense+rerank and hybrid+rerank came out the same here,** because 20 dense candidates
  already contained every expected document. Hybrid's candidates matter more when the
  answer chunk ranks below 20 by embeddings, which a bigger corpus makes more likely.
- **Cost:** one rerank call per question (20 chunks of about 200 tokens), which also adds
  that call's latency. Rerank calls are billed by Pinecone, so check the usage limits of
  your plan.

## Answer-level results

The tables above count a hit when **any** chunk of the expected document comes back. That
overstates success: Claude can only answer from a chunk that holds the answer. Each question
now carries a verbatim snippet of its answer (`expected_text`), and a hit at the answer level
means a top-k chunk contains it. Same 17 questions and three settings, all four modes
(`evals/results/2026-12-09-answer-level.json`):

| mode | chunk size/overlap | doc hit@5 | answer hit@1 | answer hit@5 | answer MRR@5 |
|---|---|---|---|---|---|
| dense | 800/100 | 94% | 71% | 82% | 0.765 |
| hybrid | 800/100 | 100% | 76% | 94% | 0.843 |
| dense+rerank | 800/100 | 100% | 82% | 94% | 0.865 |
| hybrid+rerank | 800/100 | 100% | 82% | 94% | 0.865 |
| dense | 300/50 | 100% | 76% | 94% | 0.853 |
| hybrid | 300/50 | 100% | 65% | 100% | 0.788 |
| dense+rerank | 300/50 | 100% | 88% | 100% | 0.914 |
| hybrid+rerank | 300/50 | 100% | 88% | 100% | 0.914 |
| dense | 1500/200 | 88% | 53% | 71% | 0.608 |
| hybrid | 1500/200 | 100% | 71% | 100% | 0.786 |
| dense+rerank | 1500/200 | 94% | 82% | 94% | 0.873 |
| hybrid+rerank | 1500/200 | 94% | 82% | 94% | 0.873 |

What changes:

- **The gap is real but modest at 800/100:** 6 to 12 points below the document level at k = 5. Dense
  at 800/100 loses the most: the recharge question gets the right document but not the
  chunk with "90 minute recharge".
- **"Can I take my work laptop home for personal use?" is missed in every mode at 800/100**,
  though its document always counts as found. The answer ("Limited personal use is
  tolerated…") never mentions a laptop or home. This matches the live refusal in
  `docs/proof-live.md`, which the document-level eval couldn't show.
- **Large chunks look worse than before.** Dense at 1500/200 finds the answer in the top 5
  for only 71% of questions, against 88% at the document level.
- **Reranking helps most at the answer level.** It lifts answer hit@1 by 6 to 29 points at
  every setting, and at 300/50 it reaches 100% hit@5 with the best MRR (0.914).
- **Three answers are partial by design** (`coverage: partial`): the docs answer the
  ergonomics, injury and social media questions only in part. They're scored on the part
  the docs do cover.

This is still retrieval only. It doesn't say whether Claude answers well from what comes back.

## Decision

**Keep 800/100, and offer hybrid search and reranking as options.** Hybrid at 800/100 reaches 100% hit@5, the same as
dense at 300/50, while each chunk keeps about 3.5 times as much context for Claude to answer
from. 300/50 with hybrid scores higher still (MRR@5 0.971), but small chunks still risk
incomplete answers. At the answer level, 300/50 with rerank leads (100% hit@5, MRR@5 0.914
against 94% and 0.865 at 800/100), which strengthens the case for smaller chunks but doesn't
settle it: that needs scoring Claude's answers, which is the next eval to add.

For `/ask`, hybrid + rerank is the strongest combination measured: 100% hit@5 and 94%
hit@1. It stays opt-in, not the default, until it has run on Render for a while and the
rerank calls fit the Pinecone plan.
