"""Qdrant vector store -- the containerised path, started by docker-compose.

Same interface as FaissStore, so VECTOR_BACKEND=qdrant is the only change.

Why both exist: FAISS is a library (no service, perfect for local use and CI),
Qdrant is a server (payload filtering, snapshots, horizontal room to grow, and
it survives the app process). One collection holds every notebook, separated by
a payload filter on `notebook_id` and backed by a payload index so the filter
is cheap.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.core.config import Settings
from app.core.logging import get_logger
from app.retrieval.base import SearchHit

log = get_logger("retrieval.qdrant")


def _point_id(chunk_id: str) -> str:
    """Qdrant ids must be UUIDs or ints; chunk ids already are UUIDs, but
    derive deterministically so any id format works and upserts stay stable."""
    try:
        return str(uuid.UUID(chunk_id))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"archivist/chunk/{chunk_id}"))


class QdrantStore:
    name = "qdrant"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection = settings.qdrant_collection
        self.dim = settings.embed_dim
        self.client = QdrantClient(url=settings.qdrant_url, timeout=30)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
        )
        # Without this index every filtered search is a full scan.
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="notebook_id",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        log.info("qdrant_collection_created", collection=self.collection, dim=self.dim)

    def _notebook_filter(self, notebook_id: str) -> qm.Filter:
        return qm.Filter(
            must=[qm.FieldCondition(key="notebook_id", match=qm.MatchValue(value=notebook_id))]
        )

    def upsert(
        self, notebook_id: str, chunk_ids: list[str], vectors: list[list[float]]
    ) -> None:
        if not chunk_ids:
            return
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must be the same length")

        points = [
            qm.PointStruct(
                id=_point_id(cid),
                vector=vec,
                payload={"notebook_id": notebook_id, "chunk_id": cid},
            )
            for cid, vec in zip(chunk_ids, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        log.info("qdrant_upsert", notebook=notebook_id, chunks=len(points))

    def search(
        self, notebook_id: str, query_vector: list[float], k: int
    ) -> list[SearchHit]:
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=self._notebook_filter(notebook_id),
            limit=k,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk_id=p.payload["chunk_id"],
                score=float(p.score),
                source="dense",
            )
            for p in result.points
            if p.payload and "chunk_id" in p.payload
        ]

    def delete_document(self, notebook_id: str, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=qm.PointIdsList(points=[_point_id(c) for c in chunk_ids]),
            wait=True,
        )

    def count(self, notebook_id: str) -> int:
        res = self.client.count(
            collection_name=self.collection,
            count_filter=self._notebook_filter(notebook_id),
            exact=True,
        )
        return int(res.count)

    def drop(self, notebook_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=qm.FilterSelector(filter=self._notebook_filter(notebook_id)),
            wait=True,
        )
