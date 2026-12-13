"""Background tasks.

Each task opens its own database session: a worker process does not share
FastAPI's request-scoped session, and reusing one across tasks leaks state.
"""

from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import SessionLocal
from app.llm.base import get_provider
from app.retrieval.base import get_vector_store
from app.services.ingest import ingest_document
from app.workers.celery_app import celery

settings = get_settings()
configure_logging(settings.log_level)
log = get_logger("worker")


@celery.task(
    name="archivist.ingest_document",
    bind=True,
    max_retries=2,
    default_retry_delay=10,
    autoretry_for=(ConnectionError, TimeoutError),
)
def ingest_document_task(self, document_id: str) -> dict:
    """Parse, chunk, embed and index one document."""
    db = SessionLocal()
    try:
        result = asyncio.run(
            ingest_document(
                db,
                document_id=document_id,
                settings=settings,
                provider=get_provider(settings),
                store=get_vector_store(settings),
            )
        )
        return {
            "document_id": result.id,
            "status": result.status,
            "chunks": result.chunk_count,
            "pages": result.page_count,
        }
    except Exception as exc:  # noqa: BLE001 - status already persisted as failed
        log.warning("ingest_task_failed", document=document_id, error=str(exc))
        # Do not re-raise: ingest_document has already written FAILED with the
        # reason, and a Celery traceback adds nothing the user can act on.
        return {"document_id": document_id, "status": "failed", "error": str(exc)}
    finally:
        db.close()


def dispatch_ingestion(document_id: str) -> str:
    """Queue ingestion, or run it inline when eager mode is on.

    Called from a FastAPI background task, so in both modes the upload response
    has already been sent by the time this runs. The return value is for logs
    and tests, not for the client -- see docs/WORKFLOWS.md.
    """
    if settings.celery_task_always_eager:
        ingest_document_task.apply(args=[document_id])
        return "inline"
    ingest_document_task.delay(document_id)
    return "queued"
