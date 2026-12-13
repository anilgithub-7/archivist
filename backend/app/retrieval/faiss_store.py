"""FAISS vector store -- the zero-infrastructure default.

One index file per notebook, which keeps the notebook boundary physical rather
than a filter that could be forgotten, and means deleting a notebook is
deleting a file.

Index choice: `IndexFlatIP` over L2-normalised vectors, i.e. exact cosine
similarity. Flat means no training step, no recall loss, and no tuning -- the
right default for a personal corpus. An approximate index (IVF, HNSW) only
starts paying for itself in the hundreds of thousands of vectors, and it buys
speed with recall, which is the wrong trade when a notebook holds a few
thousand chunks. `IndexIDMap2` wraps it so chunks can be removed by id.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np

from app.core.config import Settings
from app.core.logging import get_logger
from app.retrieval.base import SearchHit

log = get_logger("retrieval.faiss")


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise so inner product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class FaissStore:
    name = "faiss"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.embed_dim
        self.root = settings.resolve(settings.faiss_index_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        # FAISS index objects are not thread-safe for concurrent writes, and
        # uvicorn serves sync endpoints from a threadpool.
        self._lock = threading.Lock()

    # ---- paths ----------------------------------------------------------

    def _index_path(self, notebook_id: str) -> Path:
        return self.root / f"{notebook_id}.faiss"

    def _meta_path(self, notebook_id: str) -> Path:
        return self.root / f"{notebook_id}.json"

    # ---- load / save ----------------------------------------------------

    def _load(self, notebook_id: str) -> tuple[faiss.Index, list[str]]:
        ipath, mpath = self._index_path(notebook_id), self._meta_path(notebook_id)
        if ipath.exists() and mpath.exists():
            index = faiss.read_index(str(ipath))
            ids = json.loads(mpath.read_text(encoding="utf-8"))["chunk_ids"]
            return index, ids
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
        return index, []

    def _save(self, notebook_id: str, index: faiss.Index, ids: list[str]) -> None:
        faiss.write_index(index, str(self._index_path(notebook_id)))
        self._meta_path(notebook_id).write_text(
            json.dumps({"chunk_ids": ids, "dim": self.dim}), encoding="utf-8"
        )

    # ---- interface ------------------------------------------------------

    def upsert(
        self, notebook_id: str, chunk_ids: list[str], vectors: list[list[float]]
    ) -> None:
        if not chunk_ids:
            return
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must be the same length")

        arr = _normalise(np.asarray(vectors, dtype=np.float32))
        if arr.shape[1] != self.dim:
            raise ValueError(
                f"vector dim {arr.shape[1]} != index dim {self.dim}; "
                f"change EMBED_DIM and reindex"
            )

        with self._lock:
            index, ids = self._load(notebook_id)
            position = {cid: i for i, cid in enumerate(ids)}

            # Re-upserting an existing chunk replaces it, so re-ingesting a
            # document cannot leave duplicate vectors behind.
            existing = [position[c] for c in chunk_ids if c in position]
            if existing:
                index.remove_ids(np.asarray(existing, dtype=np.int64))

            new_ids: list[int] = []
            for cid in chunk_ids:
                if cid in position:
                    new_ids.append(position[cid])
                else:
                    position[cid] = len(ids)
                    new_ids.append(len(ids))
                    ids.append(cid)

            index.add_with_ids(arr, np.asarray(new_ids, dtype=np.int64))
            self._save(notebook_id, index, ids)

        log.info("faiss_upsert", notebook=notebook_id, chunks=len(chunk_ids),
                 total=len(ids))

    def search(
        self, notebook_id: str, query_vector: list[float], k: int
    ) -> list[SearchHit]:
        with self._lock:
            index, ids = self._load(notebook_id)
            if index.ntotal == 0:
                return []
            q = _normalise(np.asarray([query_vector], dtype=np.float32))
            scores, positions = index.search(q, min(k, index.ntotal))

        hits: list[SearchHit] = []
        for score, pos in zip(scores[0], positions[0], strict=True):
            if pos < 0 or pos >= len(ids):   # -1 marks a removed/empty slot
                continue
            hits.append(
                SearchHit(chunk_id=ids[pos], score=float(score), source="dense")
            )
        return hits

    def delete_document(self, notebook_id: str, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            index, ids = self._load(notebook_id)
            position = {cid: i for i, cid in enumerate(ids)}
            targets = [position[c] for c in chunk_ids if c in position]
            if targets:
                index.remove_ids(np.asarray(targets, dtype=np.int64))
                self._save(notebook_id, index, ids)

    def count(self, notebook_id: str) -> int:
        with self._lock:
            index, _ = self._load(notebook_id)
            return int(index.ntotal)

    def drop(self, notebook_id: str) -> None:
        """Remove a notebook's index entirely."""
        with self._lock:
            self._index_path(notebook_id).unlink(missing_ok=True)
            self._meta_path(notebook_id).unlink(missing_ok=True)
