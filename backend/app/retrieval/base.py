"""Retrieval types and the vector-store interface.

One `SearchHit` shape flows out of every retriever -- dense, BM25, TF-IDF -- so
fusion does not care where a result came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class SearchHit:
    chunk_id: str
    score: float
    #: Which retriever produced this, for debugging and for the UI to show why
    #: a passage surfaced.
    source: str = "dense"
    text: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class ScoredChunk:
    """A hit enriched with everything the answer needs to cite it."""

    chunk_id: str
    document_id: str
    document_name: str
    ordinal: int
    page_from: int
    page_to: int
    text: str
    score: float
    #: Per-retriever ranks that produced the fused score; the UI renders these.
    contributions: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class VectorStore(Protocol):
    """Dense vector index, scoped by notebook.

    Implementations must treat `notebook_id` as a hard filter -- retrieval
    leaking across notebooks would mean one user's sources answering another's
    question.
    """

    name: str

    def upsert(
        self,
        notebook_id: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
    ) -> None: ...

    def search(
        self, notebook_id: str, query_vector: list[float], k: int
    ) -> list[SearchHit]: ...

    def delete_document(self, notebook_id: str, chunk_ids: list[str]) -> None: ...

    def count(self, notebook_id: str) -> int: ...


def get_vector_store(settings=None) -> VectorStore:
    """Factory chosen by VECTOR_BACKEND."""
    from app.core.config import get_settings

    settings = settings or get_settings()

    if settings.vector_backend == "faiss":
        from app.retrieval.faiss_store import FaissStore

        return FaissStore(settings)

    if settings.vector_backend == "qdrant":
        from app.retrieval.qdrant_store import QdrantStore

        return QdrantStore(settings)

    raise ValueError(f"unknown VECTOR_BACKEND: {settings.vector_backend}")
