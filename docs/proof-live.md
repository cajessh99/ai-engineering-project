# Live proof: ingest, retrieval, a cited answer and a refusal

Run on 2026-12-09 against the public Render URL, `https://ask-api-tyer.onrender.com`.
The corpus is the course's Northwind sample documents (a made-up company), stored in
Pinecone with OpenAI `text-embedding-3-small` embeddings. Responses are trimmed to the
relevant fields; long chunk text is cut short with `…`.

```bash
API=https://ask-api-tyer.onrender.com
```

## 1. The vector store is up

```bash
curl -s $API/health/vector-store
```

```json
{"status": "ok", "backend": "pinecone", "index": "northwind", "namespace": "postings",
 "vector_field": "embedding", "dimension": 1536, "embedding_model": "text-embedding-3-small",
 "chunks": 68, "latency_ms": 332}
```

The six Northwind docs make 65 chunks; the other 3 are left over from earlier manual tests.

## 2. Ingest with curl

One document, sent as JSON with `document_id`, `text` and `metadata`. The body is built from
the file so its text doesn't have to be pasted into the command:

```bash
python -c "import json,sys; t=open(sys.argv[1], encoding='utf-8').read(); \
  json.dump({'document_id': 'doc6_facilities', 'text': t, 'metadata': {'source': 'doc6_facilities.txt'}}, sys.stdout)" \
  doc6_facilities.txt > doc6.json
curl -s -X POST $API/ingest -H "Content-Type: application/json" --data-binary @doc6.json
```

```json
{"document_id": "doc6_facilities", "chunks_indexed": 4, "status": "indexed"}
```

## 3. Batch ingest a folder

[`ingest_folder.py`](../ingest_folder.py) posts every file in a folder to the same `/ingest`
endpoint:

```bash
python ingest_folder.py northwind-sample-docs --api $API
```

```text
Ingesting 6 files into https://ask-api-tyer.onrender.com/ingest
  doc1_handbook                    22 chunks      2.7s
  doc2_expenses                    12 chunks      1.0s
  doc3_security                    12 chunks      1.1s
  doc4_product                     11 chunks      1.2s
  doc5_it_acceptable_use           4 chunks       1.2s
  doc6_facilities                  4 chunks       0.9s
6 of 6 files indexed, 65 chunks.
```

## 4. Retrieval on its own, before any LLM call

```bash
curl -s -G $API/debug/retrieve \
  --data-urlencode "q=What do I get paid per mile for driving my own car to a customer site?" \
  --data-urlencode "k=3"
```

```json
{
  "backend": "pinecone",
  "embedding_model": "text-embedding-3-small",
  "chunks": [
    {"document_id": "doc2_expenses", "chunk_index": 3, "similarity": 0.4732,
     "source": "doc2_expenses.txt", "text": "Travel over 50 miles may be claimed at 45 pence per mile. …"},
    {"document_id": "doc2_expenses", "chunk_index": 2, "similarity": 0.4023,
     "source": "doc2_expenses.txt", "text": "Personal cards vs company cards. … 3. MILEAGE, PARKING, AND LOCAL TRANSPORT …"},
    {"document_id": "doc2_expenses", "chunk_index": 6, "similarity": 0.376,
     "source": "doc2_expenses.txt", "text": "Hotels. Book a reasonable business hotel near the work site. …"}
  ],
  "latency_ms": 805
}
```

The mileage chunk ranks first.

## 5. A cited answer

```bash
curl -s -X POST $API/ask -H "Content-Type: application/json" \
  -d '{"question": "What do I get paid per mile for driving my own car to a customer site?"}'
```

```json
{
  "model": "claude-haiku-5-5",
  "tokens_used": 2719,
  "cost_usd": 0.000576,
  "latency_ms": 4225,
  "answer": {
    "answer": "The context says that travel over 50 miles may be claimed at 45 pence per mile. It does not give a per-mile rate for trips of 50 miles or less, so I don't have enough information to say what you would get for a shorter trip. Mileage is measured from your normal workplace (or from home if you are fully remote under POL-101) to the destination and back, using the shorter reasonable route. Commuting between home and the normal office is not claimable.\n\nSources: doc2_expenses:3",
    "confidence": "medium",
    "sources": ["doc2_expenses:3"]
  },
  "retrieved_chunk_ids": ["doc2_expenses:3", "doc2_expenses:2", "doc2_expenses:6", "doc1_handbook:10", "doc4_product:8"]
}
```

It cites chunk `doc2_expenses:3`, the top retrieval hit. It also declines to guess a rate
for trips of 50 miles or less, which the document doesn't give.

## 6. A refusal

```bash
curl -s -X POST $API/ask -H "Content-Type: application/json" \
  -d "{\"question\": \"What is the CEO's annual salary?\"}"
```

```json
{
  "model": "claude-haiku-5-5",
  "tokens_used": 2009,
  "cost_usd": 0.000218,
  "latency_ms": 1147,
  "answer": {
    "answer": "I don't have enough information to answer that.\n\nSources: none",
    "confidence": "high",
    "sources": []
  },
  "retrieved_chunk_ids": ["doc1_handbook:10", "doc1_handbook:13", "doc2_expenses:6", "doc1_handbook:12", "doc1_handbook:14"]
}
```

Retrieval still returns its five closest chunks, but none of them covers the question, so
`/ask` gives the fixed refusal and cites nothing.

## 7. Hybrid search, live: a refusal becomes a cited answer

After hybrid search was deployed (commit 40520fe), the same question was asked both ways.
The answer to it is one sentence in `doc4_product.txt`, inside a section about robot
incidents.

```bash
Q="What is the procedure for reporting a workplace injury?"
curl -s -G $API/debug/retrieve --data-urlencode "q=$Q" --data-urlencode "mode=dense"
curl -s -G $API/debug/retrieve --data-urlencode "q=$Q" --data-urlencode "mode=hybrid"
```

| mode | top 5 chunks (similarity / BM25 keyword score) |
| --- | --- |
| dense | `doc3_security:8` (0.438), `doc1_handbook:16` (0.412), `doc3_security:9` (0.403), `doc1_handbook:20` (0.401), `doc6_facilities:2` (0.355) |
| hybrid | `doc3_security:8` (0.438 / 3.03), **`doc4_product:6` (0.334 / 6.73)**, `doc1_handbook:12` (0.334 / 2.89), `doc6_facilities:0` (0.309 / 3.69), `doc1_handbook:16` (0.412 / none) |

`doc4_product:6`, the chunk with the answer, has the highest keyword score by far
("injuries", "procedures"), but by similarity alone it ranks 7th, just outside the top 5
that `/ask` sends to Claude. Fusing the two rankings lifts it to 2nd.

```bash
curl -s -X POST $API/ask -H "Content-Type: application/json" -d "{\"question\": \"$Q\"}"
curl -s -X POST $API/ask -H "Content-Type: application/json" -d "{\"question\": \"$Q\", \"retrieval\": \"hybrid\"}"
```

- **Dense** ($0.000221): "I don't have enough information to answer that. Sources: none"
- **Hybrid** ($0.000582): "The context only partly covers this. For a people injury, site
  emergency procedures come first, and then the Northwind incident process applies. The
  context does not describe the steps of either process, so I don't have enough information
  to give the full procedure. Separately, near-misses (not injuries) must be reported in the
  Safety app within 24 hours. Sources: doc4_product:6, doc1_handbook:16"

## 8. Reranking, live

After reranking was deployed (commit 19912e7). `rerank=true` retrieves 20 candidates and
keeps the 5 that `bge-reranker-v2-m3` scores highest. Latencies are from warm requests.

```bash
curl -s -G $API/debug/retrieve --data-urlencode "q=$Q" --data-urlencode "mode=hybrid" --data-urlencode "rerank=true"
curl -s -X POST $API/ask -H "Content-Type: application/json" \
  -d "{\"question\": \"$Q\", \"retrieval\": \"hybrid\", \"rerank\": true}"
```

| question | mode | top 5 chunks | latency |
| --- | --- | --- | --- |
| Can I take my work laptop home for personal use? | dense | `doc1_handbook:6`, `doc3_security:4`, `doc1_handbook:15`, `doc5_it_acceptable_use:0`, `doc2_expenses:6` | — |
| | hybrid | `doc3_security:4`, `doc1_handbook:6`, `doc1_handbook:15`, `doc3_security:2`, `doc5_it_acceptable_use:0` | 775 ms |
| | hybrid + rerank | `doc3_security:4`, `doc3_security:3`, `doc1_handbook:12`, `doc1_handbook:15`, `doc2_expenses:8` | 838 ms |
| What is the procedure for reporting a workplace injury? | dense | `doc3_security:8`, `doc1_handbook:16`, `doc3_security:9`, `doc1_handbook:20`, `doc6_facilities:2` | 671 ms |
| | dense + rerank | `doc1_handbook:16`, `doc3_security:9`, `doc1_handbook:8`, `doc6_facilities:2`, `doc4_product:6` | 1,031 ms |
| | hybrid | `doc3_security:8`, **`doc4_product:6`**, `doc1_handbook:12`, `doc6_facilities:0`, `doc1_handbook:16` | 703 ms |
| | hybrid + rerank | `doc1_handbook:16`, `doc3_security:9`, `doc1_handbook:8`, `doc6_facilities:2`, `doc4_product:6` | 947 ms |

- **Reranking adds about 250–350 ms,** one Pinecone rerank call.
- **It matches the offline eval.** It moves the security policy to first place for the
  laptop question, and it keeps the injury chunk but drops it from 2nd (hybrid) to 5th.
- **`/ask` with hybrid + rerank on the injury question** still answers from
  `doc4_product:6` ("site emergency procedures come first, followed by the Northwind
  incident process"). It opens with the refusal sentence because the full steps aren't in
  the docs. $0.000567.
- **A limitation the eval hides:** `/ask` refused the laptop question in every mode
  ($0.000221). The answer is `doc3_security:8` ("Limited personal use is tolerated if…"),
  which never says "laptop" or "home". It ranks 8th with reranking, 13th with hybrid, and
  outside the top 20 with dense. The eval counts that question as a hit, because another
  chunk of `doc3_security.txt` is retrieved. Hit rate is measured per document, so it
  overstates how often the chunk with the answer reaches Claude.

Regression check, with default settings (dense, no rerank): the mileage question still gives
the cited "45 pence per mile" answer (`doc2_expenses:3`), and the CEO-salary question still
gives the refusal.

## 9. Fix: partial answers flip-flopped, and some citations were invented

In the Streamlit page, the workplace-injury question was refused under both dense and
hybrid retrieval, even though hybrid retrieves the answer chunk (`doc4_product:6`). The
cause was the prompt, not retrieval. It offered only "answer" or "give the fixed refusal",
and these docs only partly answer the question, so Claude picked one or the other from run
to run. An A/B run on the live index (hybrid retrieval, 3 runs per question per prompt,
$0.0064):

| question | old prompt | prompt with a partial-answer rule |
| --- | --- | --- |
| mileage rate (the docs cover only trips over 50 miles) | refused 2 of 3 | answered 3 of 3 |
| workplace injury | refused 1 of 3 | answered 3 of 3 |
| laptop for personal use (answer chunk not retrieved) | refused 3 of 3 | answered 3 of 3, saying the docs don't address it directly |
| CEO salary (not in the docs) | refused 3 of 3 | refused 3 of 3 |

The same run showed Claude citing chunks it was never given: `doc10_handbook:10` (no such
document) and `doc6_facilities:10` (that document has 4 chunks). JSON answers now drop
any citation not in `retrieved_chunk_ids` and list it in `invalid_citations`.

After both fixes, run locally against the live index (2 runs each, $0.0046):

| question | dense | hybrid |
| --- | --- | --- |
| mileage rate | answered, cites `doc2_expenses:3` | answered, cites `doc2_expenses:3` |
| workplace injury | refused (answer chunk not retrieved) | answered, cites `doc4_product:6` |
| CEO salary | refused | refused |

3 invalid citations were caught and removed, including `doc6_facilities:10` twice.
