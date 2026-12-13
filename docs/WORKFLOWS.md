# Workflows

How a document becomes answerable, what runs it, and how to drive the whole
thing from outside the UI.

---

## The ingestion lifecycle

```
POST /notebooks/{nb}/documents
   │  stream to disk, hashing as it goes
   │  dedupe on sha256
   ▼
pending ──▶ parsing ──▶ embedding ──▶ ready
                │            │
                └────────────┴──▶ failed  (+ a reason in `error`)
```

The upload returns `201` with `status: pending` in well under a second — the
measured figure for a 250 KB PDF is **0.65 s**. The actual work happens behind
it. An upload that waited for embedding would hold an HTTP connection open for
however long the model takes, which is neither a good API nor a good upload
form.

### What each state means

| Status | Happening |
|---|---|
| `pending` | on disk, queued, nothing read yet |
| `parsing` | extracting text and page boundaries, then chunking |
| `embedding` | calling the embedding model in batches, writing vectors |
| `ready` | searchable |
| `failed` | stopped; `error` says why |

The states exist so the UI can say something true while waiting. "Embedding"
is a different kind of wait from "parsing" — one is bounded by disk, the other
by a model.

### Writing to disk while hashing

The file is streamed to disk in chunks, hashed in the same pass, and checked
against `MAX_UPLOAD_MB` as it goes. Reading an upload into memory to hash it
means a 50 MB file is 50 MB of RSS per concurrent upload, and the size check
would arrive after the damage.

The hash gives **idempotency**: identical bytes re-uploaded to the same
notebook return the existing document instead of a duplicate. That is what
makes the n8n folder watcher safe to retry, and it is why a retry storm cannot
multiply a notebook's contents.

### Failure is a message, not a stack trace

`ingest_document` catches, writes `FAILED` with a reason, and logs. The reason
is written for the person who uploaded the file:

```json
{"status": "failed",
 "error": "no extractable text - the PDF may be a scan requiring OCR"}
```

The Celery task deliberately **does not re-raise** after that. The status is
already persisted and actionable; a Celery traceback would add a retry on an
error that will never succeed on retry. Retries are reserved for
`ConnectionError` and `TimeoutError` — the failures that *are* transient,
typically Ollama restarting mid-batch. Two retries, 10 seconds apart.

---

## Celery

```
API ──▶ Redis ──▶ worker ──▶ Ollama
                     └──▶ Postgres / FAISS / Qdrant
```

```bash
celery -A app.workers.celery_app worker --loglevel=info --concurrency=1
```

**`--concurrency=1` is deliberate.** Ollama on CPU serialises generation
anyway; a second worker does not get a second model, it gets a queue inside
Ollama plus double the RAM for loaded weights. On a GPU with vLLM, raise it.

Each task opens **its own database session**. A worker process does not share
FastAPI's request-scoped session, and a session reused across tasks carries
identity-map state from the last one — which looks like stale reads that only
reproduce under load.

### Running without Redis

```bash
CELERY_TASK_ALWAYS_EAGER=true
```

Ingestion runs in-process instead of being queued. This is how the default
`.env.example` ships, so `uvicorn` plus Ollama is a complete working system —
no broker, no worker process, nothing else to start.

```python
def dispatch_ingestion(document_id: str) -> str:
    if settings.celery_task_always_eager:
        ingest_document_task.apply(args=[document_id])   # here and now
        return "inline"
    ingest_document_task.delay(document_id)              # over Redis
    return "queued"
```

**In both modes the upload response is already sent before this runs.** The
upload endpoint hands the document id to FastAPI's `BackgroundTasks`, which
executes after the response, so eager mode does not make uploads slow — it
makes them occupy one of uvicorn's threadpool threads for the duration of
ingestion. A 60-page PDF therefore ties up a thread for a minute or two, which
is fine for one user and wrong for a shared instance. That is the line at which
Redis and a worker stop being optional.

The return value goes to logs and tests; the client learns the outcome by
polling the document's status.

### The shared volume

In Docker Compose, `backend` and `worker` mount the **same** `uploads` volume.
The API writes the file; the worker reads it. Separate volumes produce a clean
`201` followed by a worker that cannot find the file it was told to process —
and the error surfaces in a different container's logs from the request that
caused it.

---

## n8n

n8n orchestrates *around* the API rather than inside it. The pipeline is HTTP;
n8n supplies triggers, scheduling, retries and fan-out, which is work no
application should reimplement.

```bash
docker compose up -d n8n          # http://localhost:5678
```

Import from `n8n/workflows/`. Both need one credential: a **header auth**
credential sending `X-API-Key: ark_...`.

### Why API keys and not PASETO

A 15-minute token would require every workflow to implement refresh, persist a
rotating secret between runs, and handle the reuse-detection cascade correctly
or get logged out. A revocable long-lived key scoped to one user is the honest
primitive. Create one per workflow so a single revocation does not stop
everything. See [AUTH.md](AUTH.md).

---

### 01 — Watch folder and ingest

```
New file in inbox ──▶ Read file from disk ──▶ Upload to Archivist
                                                    │
                                              ┌─ Accepted? ─┐
                                           no │             │ yes
                                      (stop, log)           ▼
                                                   Wait for indexing
                                                            │
                                                     Check status
                                                            │
                                                   ┌─ Finished? ─┐
                                                no │             │ yes
                                                   └──▶ loop back  ▼
                                                        Ingestion summary
```

Drop a file in a watched folder and it is answerable a minute later. No UI, no
upload step — the use case is a scanner output folder, an email attachment
dump, or anything `rclone` syncs.

The `Wait → Check status → Finished?` loop exists because the API is
deliberately asynchronous. There is no "upload and wait" endpoint to call, so
the workflow polls — which is also what makes the terminal state visible to
n8n's own error handling rather than hidden behind a timeout.

The `Accepted?` branch separates *rejected* (`415`, `413`, `422` — bad input,
stop) from *failed during ingestion* (a `failed` status later). Treating those
the same means a scanned PDF and an oversized ZIP produce the same unhelpful
alert.

Retry is safe: the sha256 dedupe means a replayed file resolves to the
existing document.

---

### 02 — Scheduled question digest

```
Every Monday 07:00 ──▶ Standing questions ──▶ Ask Archivist ──▶ Build digest ──▶ Email
```

A list of standing questions is asked against a notebook every week and the
answers arrive as an email. Useful when documents accumulate and the questions
stay the same — "what changed in the policy documents", "what is outstanding".

Two details that matter:

- **`batchSize: 1`, 300-second timeout.** The questions are serialised, not
  parallel. Each takes 50–80 seconds on CPU, and three concurrent requests to
  a single-model Ollama do not finish three times faster — they finish at the
  same total time while each individual request is at risk of timing out.
- **Uncited answers are marked unverified** in the digest body. If
  `telemetry.grounded` is `false`, the answer went out without citing a source.
  It is not necessarily wrong, but nobody should read a weekly automated email
  and be unable to tell which lines were checked against a document.

The Gmail node is the one swappable part — Slack, a webhook or a file write all
take the same digest.

---

### Building your own

Everything the UI does is in [API.md](API.md), and every endpoint is
API-key-authenticated. Sketches that need no new backend work:

| Trigger | Flow |
|---|---|
| Email with attachment | IMAP → upload → ask → reply with the answer |
| Slack slash command | webhook → `/ask` → post the answer with citations |
| New document ready | poll status → summarise → file into a notebook |
| Nightly audit | `/search` each standing query → alert when a term appears |

The `/search` endpoint is the better building block for anything that does not
need prose: no model latency, and the full retrieval trace to threshold on.

---

## Operating notes

**Logs.** structlog JSON to stdout. Every request carries an `X-Request-ID`
that appears on every log line for that request and in the response header, so
a user-reported failure maps to its exact log lines.

```bash
docker compose logs -f worker | grep ingest
```

**Metrics.** Prometheus at `/metrics` — request counts, latencies, ingestion
outcomes.

**Readiness.** `/api/v1/ready` checks the database and that Ollama is up with
both configured models present. That is the probe to wire to a load balancer;
`/health` only says the process is running.

**Backups.** `storage/` holds uploads and the FAISS index; Postgres holds
everything else. Both are needed — the vector index can be rebuilt from the
chunk rows, but only by re-embedding every chunk.

**Scaling, in order.** Dense retrieval is one Ollama call, and generation is
50–80 seconds; neither is helped by more Python processes. The order that
actually helps: GPU with vLLM, then `--concurrency` above 1, then Qdrant
instead of FAISS, then a real search index instead of the in-memory lexical
one.
