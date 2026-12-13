# API reference

Base URL `http://localhost:8077/api/v1`. Interactive docs at `/docs`, machine
readable at `/openapi.json` — that spec is the source of truth if this file
ever drifts.

## Authentication

Two credential types, both resolving to the same user:

| Header | Use |
|---|---|
| `Authorization: Bearer v4.local...` | human sessions, 15-minute PASETO |
| `X-API-Key: ark_...` | automation (n8n), long-lived |

See [AUTH.md](AUTH.md) for why they differ.

---

## Health

```bash
curl localhost:8077/api/v1/health
# {"status":"ok","app":"archivist","env":"dev"}

curl localhost:8077/api/v1/ready
# {"ready":true,"checks":{"database":"ok","ollama":"ok",
#                         "chat_model":"ok","embed_model":"ok"}}
```

`ready` is the one to wire to a load balancer: it fails if Ollama is down or a
configured model is missing.

---

## Auth

### Sign up

```bash
curl -X POST localhost:8077/api/v1/auth/signup \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"correct-horse-battery","display_name":"Your Name"}'
```

`201` with `{user, tokens}`. Password minimum 10 characters, hashed Argon2id.
Duplicate email → `409`.

### Log in

```bash
curl -X POST localhost:8077/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"correct-horse-battery"}'
```

Wrong password and unknown email both return the **same** `401` — the
difference would be a user-enumeration oracle.

### Refresh

```bash
curl -X POST localhost:8077/api/v1/auth/refresh \
  -H 'Content-Type: application/json' \
  -d '{"refresh_token":"<token>"}'
```

Single-use. The presented token is revoked and replaced. Presenting an
already-used token returns `401` **and revokes every live token for that
user**, on the assumption it leaked.

### Current user / log out

```bash
curl localhost:8077/api/v1/auth/me -H "Authorization: Bearer $TOKEN"
curl -X POST localhost:8077/api/v1/auth/logout \
  -H 'Content-Type: application/json' -d '{"refresh_token":"<token>"}'   # 204
```

### API keys

```bash
curl -X POST localhost:8077/api/v1/auth/api-keys \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"n8n-ingest"}'
# 201 {"id":...,"name":"n8n-ingest","prefix":"ark_hBcsWe4y","api_key":"ark_..."}
```

`api_key` is returned **once**. Only `sha256(key)` is stored; the prefix is
kept in clear so a key can be identified in a list and revoked.

```bash
curl localhost:8077/api/v1/auth/api-keys -H "Authorization: Bearer $TOKEN"
curl -X DELETE localhost:8077/api/v1/auth/api-keys/{id} -H "Authorization: Bearer $TOKEN"
```

---

## Notebooks

```bash
# create
curl -X POST localhost:8077/api/v1/notebooks \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"title":"Career documents","description":"CV and related material"}'

# list (counts aggregated in grouped queries, not per notebook)
curl localhost:8077/api/v1/notebooks -H "Authorization: Bearer $TOKEN"

# one
curl localhost:8077/api/v1/notebooks/$NB -H "Authorization: Bearer $TOKEN"
# {"id":...,"title":"Career documents","document_count":1,
#  "ready_count":1,"chunk_count":5}

# rename
curl -X PATCH localhost:8077/api/v1/notebooks/$NB \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"title":"Visa paperwork"}'

# delete (drops vectors first, then rows)
curl -X DELETE localhost:8077/api/v1/notebooks/$NB -H "Authorization: Bearer $TOKEN"
```

A notebook you do not own returns `404`, not `403`.

---

## Documents

### Upload

```bash
curl -X POST localhost:8077/api/v1/notebooks/$NB/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@resume.pdf;type=application/pdf"
# 201 {"id":...,"status":"pending","size_bytes":256310}
```

Accepts PDF, DOCX, TXT, MD up to `MAX_UPLOAD_MB` (default 50). Returns in well
under a second with `status: pending`; **ingestion runs behind it**.

Re-uploading identical bytes to the same notebook returns the existing document
rather than duplicating it, so retries are safe.

| Failure | Status |
|---|---|
| Unsupported extension | `415` |
| Over the size cap | `413` |
| Empty file | `422` |

### Poll status

```bash
curl localhost:8077/api/v1/notebooks/$NB/documents/$DOC -H "Authorization: Bearer $TOKEN"
# {"status":"ready","page_count":4,"chunk_count":5,"error":null}
```

`pending → parsing → embedding → ready | failed`. On `failed`, `error` says
why in words a user can act on — for example a scanned PDF needing OCR.

### Inspect chunking, list, delete

```bash
curl localhost:8077/api/v1/notebooks/$NB/documents/$DOC/chunks -H "Authorization: Bearer $TOKEN"
curl localhost:8077/api/v1/notebooks/$NB/documents -H "Authorization: Bearer $TOKEN"
curl -X DELETE localhost:8077/api/v1/notebooks/$NB/documents/$DOC -H "Authorization: Bearer $TOKEN"
```

The chunks endpoint is there for tuning: it shows exactly what retrieval sees,
with token counts and page ranges.

---

## Retrieval

### Search — retrieval without generation

```bash
curl -X POST localhost:8077/api/v1/notebooks/$NB/search \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query":"Which company did he work for as a Backend Developer?","top_k":4}'
```

```json
{
  "results": [
    { "chunk_id": "...", "document_name": "resume.pdf", "page_from": 1,
      "score": 0.04098, "retrievers": {"dense": 1, "bm25": 1, "tfidf": 1},
      "text": "..." }
  ],
  "trace": {
    "dense_ms": 533.1, "lexical_ms": 37.9, "fusion_ms": 0.1,
    "rerank_ms": 2.2, "hydrate_ms": 8.7, "total_ms": 582.0,
    "counts": {"dense": 5, "bm25": 4, "tfidf": 4, "fused": 5, "final": 4},
    "reranker": "lexical",
    "weights": {"dense": 1.0, "bm25": 1.0, "tfidf": 0.5}
  }
}
```

Use this to evaluate the retriever on its own — no model latency, and
`retrievers` shows which retriever found each passage and at what rank.

### Ask — grounded generation

```bash
curl -X POST localhost:8077/api/v1/notebooks/$NB/ask \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"Which company did he work for as a Backend Developer, and when?"}'
```

```json
{
  "session_id": "...",
  "answer": "He worked as a Backend Developer at Routine of Nepal Banda (RONB) [3], from November 2021 to December 2022 [3].",
  "citations": [
    { "marker": 3, "document_name": "resume.pdf", "page_from": 2, "page_to": 2,
      "snippet": "Backend Developer, 11/2021 - 12/2022 ...",
      "score": 0.03994, "retrievers": {"bm25": 1} }
  ],
  "telemetry": {
    "sources": 3, "cited": 1, "invented_markers": 0,
    "grounded": true, "prompt_leaked": false,
    "model": "qwen2.5:3b-instruct", "context_chars": 5313
  }
}
```

Pass `session_id` to continue a conversation; omit it to start one.

Fields worth reading:

- **`grounded`** — whether the answer cited anything. `false` is not proof of
  error, but the claim is unverified; the UI flags it.
- **`invented_markers`** — citations pointing at sources that were never
  supplied. These are dropped before you see them; the count is reported so a
  rising rate is visible.
- **`prompt_leaked`** — whether scaffolding was stripped from the reply. Small
  local models sometimes echo the prompt format.

Expect **50–80 seconds** with a 3B model on CPU. Set a generous client timeout.

---

## Sessions

```bash
curl localhost:8077/api/v1/notebooks/$NB/sessions -H "Authorization: Bearer $TOKEN"
curl localhost:8077/api/v1/notebooks/$NB/sessions/$SID -H "Authorization: Bearer $TOKEN"
curl -X DELETE localhost:8077/api/v1/notebooks/$NB/sessions/$SID -H "Authorization: Bearer $TOKEN"
```

Session detail includes every message with its citations and the stored
retrieval trace, so an old answer can still be explained.

## Errors

Uniform shape: `{"detail": "..."}`. Validation errors return `422` with
FastAPI's list of `{loc, msg}`. Every response carries `X-Request-ID`, which
also appears on every server log line for that request.
