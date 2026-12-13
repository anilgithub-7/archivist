# Testing

```bash
cd backend
.venv/Scripts/python -m pytest          # 173 tests, ~35s
.venv/Scripts/python -m ruff check app/ tests/
```

No Postgres, no Redis, no Ollama. SQLite in a temp directory and a fake
embedding provider stand in, so the suite runs anywhere and fails for real
reasons rather than missing services.

| | Tests | Covers |
|---|---|---|
| `tests/unit/test_security.py` | 30 | PASETO issue/verify, Argon2id, opaque tokens |
| `tests/unit/test_chunking.py` | 35 | token budget, page attribution, overlap |
| `tests/unit/test_retrieval.py` | 46 | BM25, TF-IDF, RRF, reranking, FAISS |
| `tests/unit/test_chat.py` | 36 | prompt assembly, leakage, citations |
| `tests/integration/test_api.py` | 35 | every endpoint over HTTP, auth, ownership |
| `tests/integration/test_llm_grounding.py` | 13 | prompt faithfulness, against a live model |

182 run anywhere. The 13 `llm` ones need Ollama and are skipped by default:

```bash
pytest                                  # 182 passed, 13 skipped
ARCHIVIST_TEST_LLM=1 pytest             # 195 passed
```

## What the fakes replace

`FakeProvider` builds embeddings from a hash of the text, so identical text
embeds identically and different text does not collide. That is enough to test
indexing, filtering, deletion and idempotency. It is **not** enough to test
whether retrieval is any *good* — that needs a real model, and the measured
results for it are in [RETRIEVAL.md](RETRIEVAL.md).

Tests needing a live Ollama are marked `llm` and skipped unless
`ARCHIVIST_TEST_LLM=1`.

That gap mattered more than it looks. A fake provider returns a canned string,
so the prompt -- the only thing standing between a retrieved passage and a
fabricated answer -- had no coverage at all while the suite was green. Two
bugs lived there: the model relabelling an adjacent figure to fit a question it
could not answer, and the prompt's own worked example being served as a cited
fact. Both are in [RETRIEVAL.md](RETRIEVAL.md) under known failures, items 5
and 6, and both are now regression-tested.

A prompt has no type signature, raises nothing on misuse, and cannot fail
loudly. Asserting on it against a real model is the only way it gets tested.

## Three things the tests found

Writing these turned up three real bugs, which is the only reason to believe
the rest of the suite is doing anything:

1. **`verify_password` raised on a corrupt hash.** It caught
   `VerifyMismatchError` but not its parent `VerificationError`, so a
   truncated hash column produced a **500 instead of a 401** — telling an
   attacker the account exists, and taking the service down for its owner.
2. **Text with no spaces produced one enormous chunk.** The word-level
   splitter sees a single "word" and returns it whole: a 20k-character run
   became one 5000-token chunk against a 128 budget. CJK prose has no spaces
   at all, so this was not a synthetic case. Added a character-level fallback.
3. **Overlap was silently zero for long unbroken prose.** Split pieces filled
   the budget exactly, so the carried tail never fit beside the next piece and
   the packing loop dropped it. Pieces now reserve headroom for it.

A fourth, smaller one: `_SCAFFOLD_LINE` lacked `re.MULTILINE`, so echoed
prompt scaffolding went undetected unless it began at character zero.

## What the tests pin down

Worth knowing these exist, because each is a property a later change could
quietly break:

- Claims are **unreadable** in a PASETO token (`"user-123" in token` is False).
- A replayed refresh token **revokes the whole family**, the newest included.
- Wrong password and unknown email return **byte-identical** responses.
- Another user's notebook is **404, not 403** — existence is information.
- Re-uploading identical bytes **does not duplicate** the document.
- Citations pointing at sources that were never supplied are **dropped and
  counted**, never rendered.
- Asking an empty notebook **does not call the chat model**.
- Notebooks are **isolated in the vector store**, not by the caller
  remembering to filter.

## Not covered

- Qdrant (only FAISS is exercised).
- Celery with a real broker; `CELERY_TASK_ALWAYS_EAGER` is on throughout.
- The React frontend has no tests — `tsc --noEmit` and `vite build` are the
  only checks.
- Answer quality. There is no evaluation set, only the measured observations
  in [RETRIEVAL.md](RETRIEVAL.md).
