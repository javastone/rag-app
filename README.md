# GraphRAG App

A fully local, privacy-preserving Retrieval-Augmented Generation (RAG) application. Upload documents, ask questions in natural language, and get accurate, cited answers — all running on your own machine with no cloud dependencies.

---

## Architecture

```
Browser (vanilla JS UI)
        │  HTTP / Server-Sent Events
        ▼
FastAPI (main.py)
        │
   ┌────┴─────────┐
   │              │
ingest.py     retrieve.py
   │              │
Docling       Hybrid Search ──► PostgreSQL + pgvector
(parse)       (vector + BM25)
   │              │
Ollama        CrossEncoder
(embed/LLM)   (reranker)
   │
PostgreSQL
(store chunks + embeddings + KG + cache)
```

---

## Features

### Document Ingestion
- **Multi-format support** — PDF, DOCX, XLSX, CSV via [Docling](https://github.com/DS4SD/docling)
- **URL ingestion** — paste any `http(s)://` URL (web page or remote PDF) directly into the sidebar
- **Structure-aware chunking** — splits on H1/H2 headings; tables kept as single chunks; long paragraphs split on double newlines (max 1,500 chars)
- **Duplicate detection** — files are fingerprinted via SHA-256; URLs are hashed after normalisation; re-ingesting the same content returns a 409 with the existing document ID; the UI shows a yellow warning instead of an error
- **Chunking preview** — before committing ingestion, click "Preview file" or "Preview URL" to inspect the full chunk breakdown (count, type, section headings, character lengths) in a modal; then proceed or cancel
- **Background processing** — after upload, two tasks run asynchronously: (1) an LLM-generated 2–3 paragraph document summary stored as a searchable chunk; (2) LLM-based knowledge graph extraction — entities and relationships extracted in batches and stored for graph traversal at query time
- **Multilingual** — handles Chinese and other non-Latin scripts natively via Docling
- **Drag-and-drop upload** in the browser UI

### Retrieval
- **Hybrid search** — dense vector search (cosine via pgvector) blended with BM25 keyword search; weights are configurable per-query (default 70/30 vector/BM25); a slider in the UI lets you shift the blend without restarting the server
- **Cross-encoder reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores candidates by jointly encoding the query and each chunk; gracefully no-ops if `sentence-transformers` is not installed
- **Query rewriting** — when conversation history is present, the LLM rewrites follow-up questions to be self-contained before embedding, improving multi-turn recall
- **Neighbor context expansion** — each retrieved chunk is expanded with its immediate neighbors (chunk_index ± 1) from the same document, preventing cut-off answers at chunk boundaries
- **Knowledge graph traversal** — BFS path-finding surfaces indirect entity connections; only edges with confidence ≥ 0.3 are traversed (filtering out weakly-extracted relationships)
- **Semantic query cache** — embeddings of incoming questions are compared against a cache table; hits with cosine similarity > 0.95 are served instantly without re-running retrieval or LLM generation (7-day TTL, skipped when conversation history is present); a green "Served from cache" badge appears in the UI
- **Document scoping** — queries can target a single document or all documents

### Answer Generation
- **Inline citations** — the LLM cites sources as `[1]`, `[2]` etc.
- **Streaming responses** — token-by-token via Server-Sent Events (SSE) with a blinking cursor
- **Low-confidence detection** — if the top retrieved chunk scores below 0.25, the LLM is instructed to say "I don't have enough information"; a warning badge appears in the UI
- **Conversation history** — the last 20 messages are included in every LLM call for coherent multi-turn dialogue

### Reliability
- **Retry/timeout resilience** — all LLM and embedding API calls use exponential backoff (up to 3 attempts, delays 1–30 s) so a single Ollama hiccup does not abort ingestion or a query
- **KG output validation** — each triple extracted from the LLM is validated per-field (required keys, known entity types, confidence range) before being stored; malformed batches are skipped gracefully without corrupting the document
- **Relationship confidence scoring** — the LLM rates each extracted triple (0.0–1.0); scores are stored on the `relationships.confidence` column and used to filter uncertain edges from BFS traversal
- **Entity deduplication** — after all KG batches finish, near-duplicate entity names are merged using fuzzy string matching (`difflib.SequenceMatcher`, threshold 0.85); relationships are updated to the canonical entity; self-referential edges are removed

### UI
- **Dark-themed single-page app** — no framework, plain HTML/CSS/JS
- **Document sidebar** — upload (button or drag-and-drop), ingest by URL, preview chunks, browse, and delete documents; live status polling during background processing
- **Retrieval weight slider** — ▶ Retrieval settings panel above the input box to shift the vector/BM25 blend without restarting
- **Conversation history panel** — click to reload, hover to rename (✏) or delete (✕); titles persist in the database
- **Source chips** — top matching chunk sections shown below each answer
- **Knowledge graph path** — rendered as `subject ──[predicate]──▶ object` hops
- **Answer feedback** — thumbs up / down stored per message (one vote per message, updatable)

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| **Web framework** | FastAPI | REST API + SSE streaming |
| **ASGI server** | Uvicorn | Serves the FastAPI app |
| **Document parsing** | Docling | Converts PDF/DOCX/XLSX/CSV to structured markdown |
| **LLM inference** | Ollama (`llama3.2`) | Query rewriting, KG extraction, summarisation, answer generation |
| **Embeddings** | Ollama (`nomic-embed-text`, 768-dim) | Dense vectors for chunks, queries, and cache |
| **Vector database** | PostgreSQL + pgvector | Embeddings storage; cosine search via IVFFlat index |
| **Full-text search** | PostgreSQL `tsvector` + GIN | BM25 keyword search via `rank-bm25` Python scoring |
| **Reranker** | `sentence-transformers` CrossEncoder | Pairwise query-chunk scoring after hybrid retrieval |
| **ORM** | SQLAlchemy | Database session management |
| **Data validation** | Pydantic | Request/response models |
| **Frontend** | Vanilla HTML/CSS/JS | No build step, no framework |

---

## Data Model

```
documents          — one record per uploaded file or ingested URL (content_hash for dedup)
  └── chunks       — text segments with embeddings (content_type: text | table | summary)
  └── entities     — named entities extracted by LLM (name, entity_type)
  └── relationships — subject–predicate–object triples with confidence scores

conversations      — one per chat session (optionally scoped to a document); custom title
  └── messages     — role (user | assistant) + content, ordered by created_at
        └── feedback — thumbs up/down vote per assistant message (value: 1 | -1)

query_cache        — cached query embeddings + answers for fast repeat lookups
```

---

## Setup

### Prerequisites

- Python 3.10+
- [Podman](https://podman.io) (for running PostgreSQL in a container)
- [Ollama](https://ollama.com) installed and running

### 1. Install Ollama models

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 2. Set up PostgreSQL via Podman

**Start the Podman VM** (once after install):

```bash
podman machine start
```

**Pull the image** (pgvector is pre-installed):

```bash
podman pull --tls-verify=false pgvector/pgvector:pg16
```

> `--tls-verify=false` works around a certificate issue in the Podman VM. Safe for local development.

**Run the container:**

```bash
podman run -d \
  --name ragapp-postgres \
  -e POSTGRES_USER=densemem \
  -e POSTGRES_PASSWORD=densemem_local_pw \
  -e POSTGRES_DB=ragapp \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

**Apply the schema:**

```bash
podman exec -i ragapp-postgres psql -U densemem -d ragapp -f - < schema.sql
```

> You may see an ivfflat low-data notice — harmless.

**Open a psql shell** (optional):

```bash
podman exec -it ragapp-postgres psql -U densemem -d ragapp
```

**After a system reboot:**

```bash
podman machine start
podman start ragapp-postgres
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Ollama

```bash
ollama serve
```

> Skip if Ollama is already running in the background.

### 5. Run the app

```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/upload` | Upload and ingest a local file; returns 409 if already ingested |
| `POST` | `/ingest-url` | Fetch and ingest a URL; returns 409 if already ingested |
| `POST` | `/preview-file` | Parse a file and return chunk breakdown **without** storing anything |
| `POST` | `/preview-url` | Fetch a URL and return chunk breakdown **without** storing anything |
| `GET` | `/documents` | List all documents |
| `DELETE` | `/documents/{doc_id}` | Delete a document and all its data |
| `GET` | `/documents/{doc_id}/kg_status` | Poll background processing status |
| `POST` | `/documents/{doc_id}/rerun_kg` | Re-trigger background KG extraction |
| `POST` | `/query` | Ask a question (blocking, full response) |
| `POST` | `/query/stream` | Ask a question (streaming SSE response) |
| `POST` | `/messages/{id}/feedback` | Submit thumbs up (`1`) or thumbs down (`-1`) |
| `GET` | `/conversations` | List recent conversations |
| `GET` | `/conversations/{id}/messages` | Load full message history |
| `PATCH` | `/conversations/{id}` | Rename a conversation (`{"title": "…"}`) |
| `DELETE` | `/conversations/{id}` | Delete a conversation and its messages |

### Query request body

```json
{
  "question": "What is the main topic?",
  "document_id": null,
  "conversation_id": null,
  "vector_weight": 0.7,
  "keyword_weight": 0.3
}
```

`vector_weight` and `keyword_weight` are optional (default 0.7 / 0.3). Both must be in [0, 1].

### Example: upload

```bash
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@/path/to/document.pdf"
```

### Example: preview chunks before ingesting

```bash
curl -X POST http://127.0.0.1:8000/preview-file \
  -F "file=@/path/to/document.pdf"
```

### Example: query with custom weights

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who founded OpenAI?", "vector_weight": 0.5, "keyword_weight": 0.5}'
```

---

## Configuration

Edit `config.py` to change defaults:

| Setting | Default | Description |
|---|---|---|
| `DB_URL` | `postgresql+psycopg2://densemem:densemem_local_pw@127.0.0.1:5432/ragapp` | PostgreSQL connection string |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434/v1` | Ollama API base URL |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `LLM_MODEL` | `llama3.2` | LLM for answer generation, KG extraction, and query rewriting |
| `EMBED_DIMS` | `768` | Embedding dimensions |

### Key constants

| Constant | Value | File | Description |
|---|---|---|---|
| `MAX_CHUNK_CHARS` | 1500 | `ingest.py` | Max characters per text chunk |
| `EMBED_BATCH` | 32 | `ingest.py` | Chunks per embedding API call |
| `KG_BATCH_CHUNKS` | 5 | `ingest.py` | Chunks per LLM KG extraction call |
| `KG_MAX_TRIPLES` | 15 | `ingest.py` | Max triples requested per batch |
| `DEDUP_SIMILARITY` | 0.85 | `ingest.py` | Fuzzy entity merge threshold (SequenceMatcher ratio) |
| `DEDUP_MIN_LEN` | 4 | `ingest.py` | Min entity name length to consider for dedup |
| `KG_TRAVERSE_CONFIDENCE` | 0.3 | `retrieve.py` | Min relationship confidence for BFS traversal |
| `CONFIDENCE_THRESHOLD` | 0.25 | `retrieve.py` | Min retrieval score before low-confidence warning |
| `CACHE_SIM_THRESHOLD` | 0.95 | `retrieve.py` | Cosine similarity threshold for cache hits |
| `CACHE_TTL_DAYS` | 7 | `retrieve.py` | Cache entry lifetime in days |
