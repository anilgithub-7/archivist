"""Document ingestion: file -> pages -> chunks -> vectors -> searchable.

Written as one function that can run inline or inside a Celery worker, because
the only difference that matters is who calls it. Status transitions are
persisted at each step (pending -> parsing -> embedding -> ready|failed) so a
UI can show progress and a crash leaves a diagnosable row rather than a
document stuck with no explanation.
"""

from __future__ import annotations

import time
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.base import LLMProvider
from app.models.notebook import Chunk, Document, DocumentStatus
from app.retrieval.base import VectorStore
from app.services.chunking import (
    UnsupportedDocument,
    chunk_pages,
    parse_document,
)
from app.services.search import build_lexical_index

log = get_logger("ingest")

#: Embedding batch size. Ollama holds the whole batch in memory, and on CPU a
#: large batch buys little throughput while risking a timeout.
EMBED_BATCH = 16


class IngestionError(RuntimeError):
    pass


def _set_status(
    db: Session, doc: Document, status: DocumentStatus, error: str | None = None
) -> None:
    doc.status = status
    doc.error = error
    db.commit()


async def ingest_document(
    db: Session,
    *,
    document_id: str,
    settings: Settings,
    provider: LLMProvider,
    store: VectorStore,
) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise IngestionError(f"document {document_id} not found")

    started = time.perf_counter()
    path = Path(doc.storage_path)
    if not path.is_absolute():
        path = settings.resolve(doc.storage_path)

    try:
        if not path.exists():
            raise IngestionError(f"file missing on disk: {path}")

        # --- parse ---
        _set_status(db, doc, DocumentStatus.PARSING)
        pages = parse_document(path, doc.content_type)
        if not any(p.text.strip() for p in pages):
            raise IngestionError(
                "no extractable text. If this is a scanned PDF it needs OCR, "
                "which this build does not do."
            )

        text_chunks = chunk_pages(
            pages,
            chunk_tokens=settings.chunk_tokens,
            overlap_tokens=settings.chunk_overlap,
        )
        if not text_chunks:
            raise IngestionError("document produced no chunks")

        # Re-ingestion replaces: drop old chunks and vectors first so a
        # re-upload cannot leave stale passages that still answer questions.
        old_ids = [
            r[0] for r in db.execute(
                select(Chunk.id).where(Chunk.document_id == doc.id)
            ).all()
        ]
        if old_ids:
            store.delete_document(doc.notebook_id, old_ids)
            db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
            db.commit()

        rows = [
            Chunk(
                document_id=doc.id,
                notebook_id=doc.notebook_id,
                ordinal=c.ordinal,
                text=c.text,
                token_count=c.token_count,
                page_from=c.page_from,
                page_to=c.page_to,
            )
            for c in text_chunks
        ]
        db.add_all(rows)
        doc.page_count = len(pages)
        doc.chunk_count = len(rows)
        db.commit()

        # --- embed ---
        _set_status(db, doc, DocumentStatus.EMBEDDING)
        chunk_ids = [r.id for r in rows]
        texts = [r.text for r in rows]

        for start in range(0, len(texts), EMBED_BATCH):
            batch_ids = chunk_ids[start : start + EMBED_BATCH]
            batch_texts = texts[start : start + EMBED_BATCH]
            vectors = await provider.embed(batch_texts)
            store.upsert(doc.notebook_id, batch_ids, vectors)
            log.info("embedded_batch", document=doc.id,
                     done=min(start + EMBED_BATCH, len(texts)), total=len(texts))

        # --- lexical index covers the whole notebook, so rebuild once ---
        build_lexical_index(db, settings, doc.notebook_id)

        _set_status(db, doc, DocumentStatus.READY)
        log.info("ingested", document=doc.id, chunks=len(rows), pages=len(pages),
                 seconds=round(time.perf_counter() - started, 1))
        return doc

    except (UnsupportedDocument, IngestionError) as exc:
        _set_status(db, doc, DocumentStatus.FAILED, str(exc))
        log.warning("ingest_failed", document=doc.id, reason=str(exc))
        raise
    except Exception as exc:  # noqa: BLE001 - must not leave status mid-flight
        _set_status(db, doc, DocumentStatus.FAILED, f"{type(exc).__name__}: {exc}")
        log.exception("ingest_crashed", document=doc.id)
        raise IngestionError(str(exc)) from exc
