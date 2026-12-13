"""Document upload, status and deletion."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select

from app.api.v1.notebooks import _owned
from app.core.deps import CurrentUser, DbDep, SettingsDep
from app.core.errors import not_found
from app.core.providers import StoreDep
from app.models.notebook import Chunk, Document, DocumentStatus
from app.schemas.notebook import ChunkOut, DocumentOut

router = APIRouter(prefix="/notebooks/{notebook_id}/documents", tags=["documents"])

ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED,
             summary="Upload a document and start ingestion")
async def upload_document(
    notebook_id: str,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File()],
) -> DocumentOut:
    nb = _owned(db, user, notebook_id)

    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"'{suffix or name}' is not supported. Allowed: "
            f"{', '.join(sorted(ALLOWED_SUFFIXES))}.",
        )

    # Stream to disk while hashing and enforcing the size cap, so a huge upload
    # is rejected without ever being held in memory.
    upload_dir = settings.resolve(settings.upload_dir) / nb.id
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f".incoming-{uuid.uuid4().hex}{suffix}"

    digest = hashlib.sha256()
    size = 0
    try:
        with temp_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"File exceeds the {settings.max_upload_mb} MB limit.",
                    )
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "File is empty.")
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise

    sha = digest.hexdigest()

    # Same bytes already in this notebook: return the existing row instead of a
    # duplicate. Makes repeated uploads (and n8n retries) idempotent.
    existing = db.scalar(
        select(Document).where(
            Document.notebook_id == nb.id, Document.content_sha256 == sha
        )
    )
    if existing is not None:
        temp_path.unlink(missing_ok=True)
        return DocumentOut.model_validate(existing)

    final_path = upload_dir / f"{sha[:16]}{suffix}"
    shutil.move(str(temp_path), str(final_path))

    doc = Document(
        notebook_id=nb.id,
        filename=name,
        content_type=file.content_type or "application/octet-stream",
        size_bytes=size,
        content_sha256=sha,
        storage_path=str(final_path),
        status=DocumentStatus.PENDING,
    )
    db.add(doc)
    db.flush()
    document_id = doc.id
    db.commit()

    # Hand ingestion off. With Redis running this goes to a Celery worker;
    # without it, eager mode runs it in a background thread so the upload
    # still returns immediately.
    from app.workers.tasks import dispatch_ingestion

    background.add_task(dispatch_ingestion, document_id)
    return DocumentOut.model_validate(doc)


@router.get("", response_model=list[DocumentOut], summary="List documents")
def list_documents(
    notebook_id: str, user: CurrentUser, db: DbDep
) -> list[DocumentOut]:
    nb = _owned(db, user, notebook_id)
    rows = db.scalars(
        select(Document)
        .where(Document.notebook_id == nb.id)
        .order_by(Document.created_at.desc())
    ).all()
    return [DocumentOut.model_validate(r) for r in rows]


@router.get("/{document_id}", response_model=DocumentOut,
            summary="Document status (poll this after upload)")
def get_document(
    notebook_id: str, document_id: str, user: CurrentUser, db: DbDep
) -> DocumentOut:
    nb = _owned(db, user, notebook_id)
    doc = db.scalar(
        select(Document).where(Document.id == document_id,
                               Document.notebook_id == nb.id)
    )
    if doc is None:
        raise not_found("Document")
    return DocumentOut.model_validate(doc)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut],
            summary="Inspect how a document was chunked")
def get_chunks(
    notebook_id: str, document_id: str, user: CurrentUser, db: DbDep
) -> list[ChunkOut]:
    nb = _owned(db, user, notebook_id)
    rows = db.scalars(
        select(Chunk)
        .where(Chunk.document_id == document_id, Chunk.notebook_id == nb.id)
        .order_by(Chunk.ordinal)
    ).all()
    return [ChunkOut.model_validate(r) for r in rows]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a document, its chunks and its vectors")
def delete_document(
    notebook_id: str,
    document_id: str,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    store: StoreDep,
) -> Response:
    nb = _owned(db, user, notebook_id)
    doc = db.scalar(
        select(Document).where(Document.id == document_id,
                               Document.notebook_id == nb.id)
    )
    if doc is None:
        raise not_found("Document")

    chunk_ids = [
        r[0] for r in db.execute(
            select(Chunk.id).where(Chunk.document_id == doc.id)
        ).all()
    ]
    store.delete_document(nb.id, chunk_ids)
    Path(doc.storage_path).unlink(missing_ok=True)
    db.delete(doc)
    db.commit()

    # Term statistics are notebook-wide, so removing a document changes them.
    from app.services.search import build_lexical_index

    build_lexical_index(db, settings, nb.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
