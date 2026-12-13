# Architecture

## Module map

```
backend/app/
├── main.py              ASGI app, request-id + Prometheus middleware, lifespan
├── core/
│   ├── config.py        every setting, env-driven (12-factor)
│   ├── security.py      PASETO v4.local, Argon2id, API keys
│   ├── deps.py          who is calling: Bearer PASETO or X-API-Key
│   ├── providers.py     cached LLM / vector store / reranker dependencies
│   ├── errors.py        uniform, non-enumerating error payloads
│   └── logging.py       structlog JSON + request-id contextvar
├── db/
│   ├── base.py          declarative base, UtcDateTime, naming convention
│   └── session.py       engine, per-request session, SQLite FK pragma
├── models/              users, refresh_tokens, api_keys, notebooks,
│                        documents, chunks, chat_sessions, chat_messages
├── schemas/             Pydantic request/response contracts -> OpenAPI
├── api/v1/              health, auth, notebooks, documents, chat
├── services/
│   ├── auth.py          register, authenticate, rotate, revoke
│   ├── chunking.py      parse PDF/DOCX/TXT/MD, structure-aware chunking
│   ├── ingest.py        file -> chunks -> vectors -> searchable
│   ├── search.py        hybrid retrieval orchestrator + per-stage trace
│   └── chat.py          prompt, generation, citation extraction
├── retrieval/
│   ├── base.py          SearchHit, ScoredChunk, VectorStore protocol
│   ├── faiss_store.py   IndexIDMap2(IndexFlatIP) = exact cosine
│   ├── qdrant_store.py  one collection, payload-filtered by notebook
│   ├── lexical.py       BM25 + TF-IDF in numpy
│   ├── fusion.py        reciprocal rank fusion
│   └── rerank.py        none | lexical | cross_encoder
├── llm/
│   ├── base.py          LLMProvider protocol + factory
│   ├── ollama.py        default; embed, chat, stream
│   └── vllm.py          OpenAI-compatible GPU path
└── workers/
    ├── celery_app.py    broker config, late ack
    └── tasks.py         ingest_document_task, dispatch_ingestion
```

## Request paths

### Upload

```
POST /notebooks/{id}/documents
  stream to disk, hashing as it goes, enforcing MAX_UPLOAD_MB
  sha256 already in this notebook? -> return the existing row (idempotent)
  insert Document(status=pending)
  dispatch ingestion -> Celery, or inline when CELERY_TASK_ALWAYS_EAGER
  201 with status=pending            <- returns in well under a second
```

The client then polls `GET /notebooks/{id}/documents/{doc_id}` until `ready` or
`failed`. Status moves `pending → parsing → embedding → ready|failed`, each
transition committed, so a crash leaves a diagnosable row rather than a
document stuck with no explanation.

### Ask

```
POST /notebooks/{id}/ask
  hybrid_search()
    embed question                          -> dense  top RETRIEVE_TOP_K
    load/rebuild lexical index              -> bm25   top RETRIEVE_TOP_K
                                            -> tfidf  top RETRIEVE_TOP_K
    reciprocal rank fusion (weighted)       -> FUSION_TOP_K
    hydrate chunk text from the database
    rerank                                  -> FINAL_TOP_K
  answer_question()
    render numbered sources, one-shot citation example, generate
    strip any echoed prompt scaffolding
    map [n] markers back to real chunks; drop invented ones
  persist user + assistant messages, citations, trace
  return answer + citations + per-stage trace + telemetry
```

## Data model

```
User ─┬─< RefreshToken      (rotation chain: revoked_at, replaced_by_id)
      ├─< ApiKey            (prefix in clear, sha256 hash, revocable)
      └─< Notebook ─< Document ─< Chunk
           └─< ChatSession ─< ChatMessage (citations JSON, meta JSON)
```

Two choices worth noting:

- **`Chunk.notebook_id` is denormalised.** Every query filters by notebook;
  carrying it on the chunk avoids a join on the hot retrieval path.
- **`UniqueConstraint(notebook_id, content_sha256)`** on `Document` is what
  makes upload idempotent, which is what makes n8n retries safe.

## Boundaries

A **notebook is the retrieval boundary**. FAISS gives it one index file per
notebook; Qdrant gives it a payload-indexed filter. Notebooks belonging to
another user return **404, not 403** — existence itself should not leak.

## Observability

- `GET /api/v1/health` — liveness; the process is up.
- `GET /api/v1/ready` — readiness; checks the database *and* that Ollama is
  reachable with both models present. A process that cannot embed should not
  receive traffic.
- `GET /metrics` — Prometheus. Request counters and latency histograms are
  labelled with the **matched route template**, not the raw path, so metric
  cardinality stays bounded.
- Every log line is JSON and carries a `request_id`, echoed to the client in
  `X-Request-ID`.
