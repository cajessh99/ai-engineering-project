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
