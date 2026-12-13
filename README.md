# Archivist

Local-first document intelligence. Upload your own files, ask questions in
plain language, and get answers where **every claim links back to the passage
it came from**.

Nothing leaves the machine. Parsing, chunking, embeddings, retrieval and
generation all run locally against [Ollama](https://ollama.com).

```
┌───────────────┐   ┌──────────────────────────────────────────┐   ┌──────────┐
│  React 19     │   │  FastAPI                                  │   │ Ollama   │
│  Vite + TS    │──▶│  PASETO auth · ingest · hybrid retrieval  │──▶│ (host)   │
└───────────────┘   └────────┬──────────────┬───────────────────┘   └──────────┘
                             │              │
                   ┌─────────▼──┐   ┌───────▼────────┐   ┌──────────┐
                   │ Postgres   │   │ FAISS / Qdrant │   │ Celery   │
                   │ (SQLite    │   │ + BM25/TF-IDF  │   │ + Redis  │
                   │  in dev)   │   └────────────────┘   └──────────┘
                   └────────────┘
```

## Why it is built this way

| Decision | Reason |
|---|---|
| **Hybrid retrieval** — dense + BM25 + TF-IDF, rank-fused | Embeddings find paraphrases; BM25 finds the rare exact token (`INV-20471`) an embedding smooths away. Fusing by *rank* needs no score normalisation. |
| **PASETO v4.local, not JWT** | One algorithm, no `alg` header to attack, and claims are *encrypted* rather than base64. A leaked access token reveals nothing. |
| **Opaque refresh tokens** | Revocation needs server state. Rotation is single-use with reuse detection: replaying a used token revokes the whole family. |
| **Citations parsed server-side** | Markers the model invents are dropped, not rendered. A fabricated citation is worse than none because it looks checked. |
| **FAISS *and* Qdrant** | One `VectorStore` protocol. FAISS for zero-infrastructure local use and CI; Qdrant when you want a real service. |
| **BM25/TF-IDF in numpy** | ~180 lines, no dependency, and the scoring is inspectable when you need to explain a ranking. |

## Quick start (no Docker)

Needs Python 3.12+, Node 20+, and Ollama running.

```bash
ollama pull qwen2.5:3b-instruct     # chat
ollama pull nomic-embed-text        # embeddings (768-dim)

# backend
cd backend
python -m venv .venv && . .venv/Scripts/activate   # Linux/mac: .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
python -m app.core.security keygen                  # paste into PASETO_KEY
# no Redis? set CELERY_TASK_ALWAYS_EAGER=true
alembic upgrade head
uvicorn app.main:app --reload --port 8077

# frontend, in another shell
cd frontend
npm install
npm run dev                                         # http://localhost:5173
```

Interactive API docs: <http://localhost:8077/docs>

## Quick start (Docker)

```bash
cp backend/.env.example backend/.env
python -c "import base64,secrets;print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"
# paste into PASETO_KEY, then
docker compose up -d
```

| Service | URL |
|---|---|
| App | <http://localhost:8080> |
| API docs | <http://localhost:8080/api/v1/../docs> |
| Qdrant dashboard | <http://localhost:6333/dashboard> |
| n8n | <http://localhost:5678> |

Ollama stays on the host; containers reach it at `host.docker.internal:11434`.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Request paths, module map, data model |
| [docs/API.md](docs/API.md) | Every endpoint, with curl |
| [docs/AUTH.md](docs/AUTH.md) | PASETO, refresh rotation, API keys |
| [docs/RETRIEVAL.md](docs/RETRIEVAL.md) | The pipeline, tuning knobs, and measured results |
| [docs/WORKFLOWS.md](docs/WORKFLOWS.md) | Ingestion lifecycle, Celery, n8n |
| [docs/TESTING.md](docs/TESTING.md) | How to run the suite, and what it pins down |
| [n8n/README.md](n8n/README.md) | The two shipped workflows |

## Status

Working: auth, notebooks, upload and ingestion, hybrid retrieval, grounded chat
with citations, retrieval telemetry, React UI, Celery, Docker, n8n workflows,
Alembic migrations.

Known limits, honestly:

- **Latency.** A 3B model on CPU answers in 50–80s. Fine for a reading tool,
  not for a chat toy. A GPU via `LLM_BACKEND=vllm` changes this entirely.
- **No OCR.** A scanned PDF with no text layer fails ingestion with that reason
  rather than silently indexing nothing.
- **No streaming in the UI yet.** The provider supports it
  (`stream_chat`); the chat endpoint returns a complete answer.
- **Lexical index is in-memory numpy.** Right for a personal corpus; past
  ~10⁵ chunks it wants a real inverted index.
