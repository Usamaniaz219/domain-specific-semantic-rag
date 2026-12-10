# Domain-Specific Semantic RAG System

[![CI](https://github.com/Usamaniaz219/domain-specific-semantic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Usamaniaz219/domain-specific-semantic-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/vector%20store-ChromaDB-FF6F61)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A retrieval-augmented generation (RAG) API for domain documents such as legal, medical and financial files. It rewrites each question into several variants, routes it to dense, keyword or hybrid retrieval, reranks the results with a cross-encoder, and answers with an LLM using only the retrieved context.

## Features

- **Document ingestion:** PDF, DOCX, TXT, HTML and Markdown, split into overlapping chunks.
- **Query transformation:** long questions joined by "and"/"or" or comparing "X vs Y" are split into sub-questions, domain terms (legal, medical, financial, document, analysis) get synonym variants, and a short list of common misspellings is corrected.
- **Semantic routing:** rule-based routing picks a retrieval strategy per question. Short, definitional, year or legal-term questions go to keyword search; descriptive "explain / compare" questions go to dense search; mixed signals use hybrid.
- **Three retrieval strategies:**
  - **Dense:** cosine similarity over `all-mpnet-base-v2` sentence embeddings in ChromaDB.
  - **Sparse:** [BM25 (Okapi)](https://en.wikipedia.org/wiki/Okapi_BM25) keyword search over the stored chunks.
  - **Hybrid:** dense and BM25 results fused with Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking** with `ms-marco-MiniLM-L-6-v2`.
- **Answer generation** with Google Gemini or OpenAI, plus a `mock` provider for offline testing.
- **API extras:** API-key authentication, query history and feedback in SQLite, Prometheus metrics, optional Redis caching.

## How it works

```mermaid
flowchart TD
    subgraph Ingest["Ingest · POST /api/v1/ingest"]
        direction TB
        F[Files] --> P[Parse and chunk] --> E[Embed] --> C[(ChromaDB)]
        P --> S[(SQLite chunks)]
    end
    subgraph Query["Query · POST /api/v1/query"]
        direction TB
        Q[Question] --> T[Transform into variants] --> R{Route}
        R -->|dense| D[Vector search]
        R -->|sparse| B[BM25 search]
        R -->|hybrid| H[Dense + BM25<br/>RRF fusion]
        D & B & H --> X[Cross-encoder rerank] --> L[LLM answer]
    end
    C -.-> D
    S -.-> B
```

The BM25 index is built in memory from the chunk table the first time keyword search runs, and rebuilt after new documents are ingested.

## Getting started

### Prerequisites

- Python 3.11 or newer
- A Gemini or OpenAI API key, or set `LLM_PROVIDER=mock` to try it without one
- Redis (optional, for caching)

### 1. Install

```bash
git clone https://github.com/Usamaniaz219/domain-specific-semantic-rag.git
cd domain-specific-semantic-rag

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The embedding and reranker models (about 500 MB in total) download from Hugging Face on first use.

### 2. Configure

```bash
cp .env.example .env
```

Then edit `.env`: set `API_KEY` to a secret of your choice, and add `GEMINI_API_KEY` or `OPENAI_API_KEY` for your `LLM_PROVIDER`. `.env` is git-ignored, so never commit it.

### 3. Run

```bash
python main.py --reload
```

The API listens on http://localhost:8000.

### 4. Ingest documents and ask questions

Put your files in `data/`, then send every request with your `API_KEY` in the `API-Key` header:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -H "API-Key: <your-api-key>" \
  -d '{"file_paths": ["./data/contract.pdf", "./data/policy.docx"]}'
```

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "API-Key: <your-api-key>" \
  -d '{"question": "How long must signed contracts be retained?", "user_id": "user-123"}'
```

Ingestion runs in the background, so the ingest call returns at once. A query sent while ingestion is queued or running waits for it to finish, then answers from the new documents. If ingestion takes longer than `INGEST_WAIT_TIMEOUT` (300 seconds by default), the query returns `503` and can be retried.

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/ingest` | API key | Parse, chunk, embed and store the listed files |
| `POST` | `/api/v1/query` | API key | Answer a question from the ingested documents |
| `POST` | `/api/v1/feedback` | API key | Record a 1–5 rating for a past query |
| `GET` | `/api/v1/health` | API key | Component status, model and vector store |
| `GET` | `/health` | none | Liveness check |
| `GET` | `/metrics` | none | Prometheus metrics |

**Query request:**

```json
{
  "question": "How long must signed contracts be retained?",
  "user_id": "user-123",
  "conversation_history": [{"role": "user", "content": "…"}]
}
```

**Query response:**

```json
{
  "question": "How long must signed contracts be retained?",
  "answer": "Signed contracts must be retained for seven years…",
  "contexts": [{"chunk_id": "…", "source": "contract.pdf", "text": "…"}],
  "scores": [0.91, 0.74, 0.62],
  "processing_time": 1.42,
  "strategy_used": "hybrid",
  "query_variations": ["How long must signed contracts be retained?", "…"],
  "model": "gemini-2.5-flash",
  "usage": {"prompt_tokens": 812, "completion_tokens": 64}
}
```

## Configuration

All settings live in `config/settings.py` and can be overridden in `.env`. The most useful ones:

| Variable | Description | Default |
| --- | --- | --- |
| `API_KEY` | Value clients must send in the `API-Key` header | none (required) |
| `LLM_PROVIDER` | `gemini`, `openai` or `mock` | `gemini` |
| `LLM_MODEL` | Model name for the provider | `gemini-2.5-flash` |
| `EMBEDDING_MODEL` | Sentence-transformers model | `sentence-transformers/all-mpnet-base-v2` |
| `RERANKER_MODEL` | Cross-encoder model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunk length and overlap, in characters | `512` / `50` |
| `TOP_K_RETRIEVAL` | Results per query variant before reranking | `10` |
| `TOP_K_RERANK` | Results kept after reranking | `3` |
| `DATABASE_URL` | SQLAlchemy URL for chunks, history and feedback | `sqlite:///./rag_system.db` |
| `REDIS_URL` | Enables caching of query transforms and routes | unset |

ChromaDB is the supported vector store. The code also contains Pinecone and Weaviate adapters, but they target older client APIs and are not tested.

## Project structure

```
├── main.py                   # Starts the FastAPI server
├── api/
│   ├── app.py                # App, middleware, /health and /metrics
│   ├── routes.py             # /api/v1 endpoints
│   └── middleware.py         # API-key auth and request logging
├── core/
│   ├── rag_system.py         # Pipeline: transform → route → retrieve → rerank → answer
│   ├── document_processor.py # Parsing and chunking
│   ├── embedding_engine.py   # Sentence-transformers embeddings
│   ├── vector_store.py       # Dense, sparse and hybrid search
│   ├── keyword_index.py      # BM25 index
│   ├── query_processor.py    # Query transformation and routing
│   ├── reranker.py           # Cross-encoder reranking
│   └── llm_generator.py      # Gemini / OpenAI / mock answer generation
├── config/                   # Settings and enums
├── models/                   # SQLAlchemy tables and Pydantic schemas
├── utils/                    # Logging, caching, metrics
├── tests/                    # Pytest suite
├── Dockerfile
└── docker-compose.yml
```

## Tests

```bash
pytest -q
```

The tests cover BM25 ranking, sparse and hybrid search over the chunk database, RRF fusion and dense-result handling. They use a temporary SQLite file and mock the vector store, so they need no API keys or model downloads.

## Docker

```bash
cp .env.example .env    # then edit it
docker compose up -d
```

This starts the API on port 8000 and a Redis container.

## Limitations

- Query transformation, routing and spelling correction are rule-based, not learned.
- The BM25 index lives in memory and is rebuilt from the database on first use, which suits thousands of chunks rather than millions.
- After a server restart, call ingest again before querying: the pipeline only marks itself ready after an ingest in the same process.

## License

Released under the [MIT License](LICENSE).
