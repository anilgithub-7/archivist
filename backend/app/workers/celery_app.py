"""Celery application.

Ingestion is slow -- a 3B vision model on CPU embeds at a few chunks per second
-- so it must not run inside a request. Celery moves it to a worker process and
gives retries and visibility for free.

Run a worker:
    celery -A app.workers.celery_app.celery worker --loglevel=info --pool=solo

(--pool=solo on Windows: the default prefork pool does not work there.)

For local use without Redis, set CELERY_TASK_ALWAYS_EAGER=true and ingestion
runs inline in a background thread instead. See docs/WORKFLOWS.md.
"""

from __future__ import annotations

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery = Celery(
    "archivist",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)

celery.conf.update(
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Ingestion is idempotent (re-ingest replaces chunks), so a late ack and a
    # retry are safe and preferable to losing a document on worker restart.
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    result_expires=3600,
)
