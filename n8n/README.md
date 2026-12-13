# n8n workflows

Two workflows, both talking to Archivist over its HTTP API with an **API key**,
never a user session token. That distinction is the point: a PASETO access token
lives 15 minutes and must be refreshed, which an unattended workflow cannot do.
API keys are long-lived, scoped to one user, stored only as a SHA-256 hash, and
revocable from the API.

## Setup

1. **Mint a key** (signed in as yourself):

   ```bash
   curl -X POST http://localhost:8077/api/v1/auth/api-keys \
     -H "Authorization: Bearer $ACCESS_TOKEN" \
     -H 'Content-Type: application/json' \
     -d '{"name":"n8n-ingest"}'
   ```

   The response contains `api_key` once and never again. Only its hash is
   stored, so a leaked database does not leak working keys.

2. **Set environment variables** for the n8n container:

   | Variable | Meaning |
   |---|---|
   | `ARCHIVIST_API_KEY` | the `ark_...` secret from step 1 |
   | `ARCHIVIST_NOTEBOOK_ID` | the notebook to ingest into / ask |
   | `DIGEST_RECIPIENT` | where workflow 02 emails its digest |

3. **Import** the JSON files via *Workflows → Import from file*.

## `01-watch-folder-ingest.json`

Watches `/data/inbox` and uploads anything that appears, then polls the document
until it reports `ready` or `failed`.

Worth knowing:

- **Uploads are idempotent.** The API keys documents on `sha256(bytes)` per
  notebook, so a retry — or n8n replaying a run — returns the existing document
  instead of indexing it twice.
- **The poll loop is required, not cosmetic.** Upload returns `201` with status
  `pending` in well under a second; indexing happens behind it. Treating `201`
  as "done" would report success before the document is searchable.
- The `Wait → Check → Finished?` cycle loops back on its false branch, so slow
  documents are simply waited out rather than timing the workflow out.

## `02-scheduled-digest.json`

Asks a fixed list of questions every Monday and emails the answers with their
citations.

Worth knowing:

- Requests are **serialised** (`batchSize: 1`) with a 5-minute timeout. A 3B
  model on CPU answers in 50–80 seconds; firing three in parallel just makes
  them queue inside Ollama while risking an HTTP timeout.
- The digest marks any answer that came back **without citations** as
  unverified. An ungrounded answer is not necessarily wrong, but it has not
  been tied to a source, and a digest that hides that difference is worse than
  one that shows it.

## Host networking

The URLs use `host.docker.internal:8077`, which is how a container reaches a
backend running on the host. If you run Archivist in the same Compose project,
use `http://backend:8000` instead.
