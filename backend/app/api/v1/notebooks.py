"""Notebook CRUD. A notebook is the retrieval boundary and the unit of sharing."""

from __future__ import annotations

from fastapi import APIRouter, Response, status
from sqlalchemy import func, select

from app.core.deps import CurrentUser, DbDep
from app.core.errors import not_found
from app.core.providers import StoreDep
from app.models.notebook import Chunk, Document, DocumentStatus, Notebook
from app.schemas.notebook import (
    NotebookCreate,
    NotebookDetail,
    NotebookOut,
    NotebookUpdate,
)

router = APIRouter(prefix="/notebooks", tags=["notebooks"])


def _owned(db, user, notebook_id: str) -> Notebook:
    nb = db.scalar(
        select(Notebook).where(Notebook.id == notebook_id, Notebook.user_id == user.id)
    )
    if nb is None:
        # 404 rather than 403: a notebook belonging to someone else should not
        # be distinguishable from one that does not exist.
        raise not_found("Notebook")
    return nb


@router.post("", response_model=NotebookOut, status_code=status.HTTP_201_CREATED,
             summary="Create a notebook")
def create_notebook(payload: NotebookCreate, user: CurrentUser, db: DbDep) -> NotebookOut:
    nb = Notebook(user_id=user.id, title=payload.title.strip(),
                  description=payload.description)
    db.add(nb)
    db.flush()
    return NotebookOut.model_validate(nb)


@router.get("", response_model=list[NotebookDetail], summary="List your notebooks")
def list_notebooks(user: CurrentUser, db: DbDep) -> list[NotebookDetail]:
    notebooks = db.scalars(
        select(Notebook)
        .where(Notebook.user_id == user.id)
        .order_by(Notebook.updated_at.desc())
    ).all()
    if not notebooks:
        return []

    ids = [n.id for n in notebooks]
    # Aggregate in two grouped queries rather than per notebook, so the list
    # endpoint stays O(1) in round trips.
    doc_counts = dict(
        db.execute(
            select(Document.notebook_id, func.count())
            .where(Document.notebook_id.in_(ids))
            .group_by(Document.notebook_id)
        ).all()
    )
    ready_counts = dict(
        db.execute(
            select(Document.notebook_id, func.count())
            .where(Document.notebook_id.in_(ids),
                   Document.status == DocumentStatus.READY)
            .group_by(Document.notebook_id)
        ).all()
    )
    chunk_counts = dict(
        db.execute(
            select(Chunk.notebook_id, func.count())
            .where(Chunk.notebook_id.in_(ids))
            .group_by(Chunk.notebook_id)
        ).all()
    )
    return [
        NotebookDetail(
            **NotebookOut.model_validate(n).model_dump(),
            document_count=doc_counts.get(n.id, 0),
            ready_count=ready_counts.get(n.id, 0),
            chunk_count=chunk_counts.get(n.id, 0),
        )
        for n in notebooks
    ]


@router.get("/{notebook_id}", response_model=NotebookDetail, summary="One notebook")
def get_notebook(notebook_id: str, user: CurrentUser, db: DbDep) -> NotebookDetail:
    nb = _owned(db, user, notebook_id)
    return NotebookDetail(
        **NotebookOut.model_validate(nb).model_dump(),
        document_count=db.scalar(
            select(func.count()).select_from(Document)
            .where(Document.notebook_id == nb.id)) or 0,
        ready_count=db.scalar(
            select(func.count()).select_from(Document)
            .where(Document.notebook_id == nb.id,
                   Document.status == DocumentStatus.READY)) or 0,
        chunk_count=db.scalar(
            select(func.count()).select_from(Chunk)
            .where(Chunk.notebook_id == nb.id)) or 0,
    )


@router.patch("/{notebook_id}", response_model=NotebookOut, summary="Rename a notebook")
def update_notebook(
    notebook_id: str, payload: NotebookUpdate, user: CurrentUser, db: DbDep
) -> NotebookOut:
    nb = _owned(db, user, notebook_id)
    if payload.title is not None:
        nb.title = payload.title.strip()
    if payload.description is not None:
        nb.description = payload.description
    db.flush()
    return NotebookOut.model_validate(nb)


@router.delete("/{notebook_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a notebook, its documents and its vectors")
def delete_notebook(
    notebook_id: str, user: CurrentUser, db: DbDep, store: StoreDep
) -> Response:
    nb = _owned(db, user, notebook_id)
    # Drop vectors first: a crash afterwards leaves rows without vectors, which
    # ingestion can rebuild. The reverse would leave orphan vectors answering
    # questions about deleted documents.
    drop = getattr(store, "drop", None)
    if callable(drop):
        drop(nb.id)
    db.delete(nb)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
