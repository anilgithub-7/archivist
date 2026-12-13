"""Hybrid search: three retrievers, fused, reranked, hydrated for citation.

Pipeline, with the knobs that control each stage:

    query
      |-- dense   (embedding -> vector store)   RETRIEVE_TOP_K
      |-- bm25    (lexical index)               RETRIEVE_TOP_K
      |-- tfidf   (lexical index)               RETRIEVE_TOP_K
      v
    reciprocal rank fusion   WEIGHT_DENSE / WEIGHT_BM25 / WEIGHT_TFIDF
      v                      FUSION_TOP_K
    rerank                   RERANKER
      v                      FINAL_TOP_K
    hydrate from Postgres/SQLite -> ScoredChunk (text, document, page)

Running all three always, then fusing, is the point: dense retrieval finds
paraphrases, BM25 finds exact rare tokens, and the fusion stage needs no score
normalisation to combine them. Each stage is separately measurable, which is
what makes the retrieval quality claims in docs/RETRIEVAL.md checkable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.base import LLMProvider
from app.models.notebook import Chunk, Document
from app.retrieval.base import ScoredChunk, SearchHit, VectorStore
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.lexical import LexicalIndex
from app.retrieval.rerank import Reranker

log = get_logger("search")


@dataclass
class SearchTrace:
    """Per-stage telemetry. Stored on the chat message so an answer can be
    explained after the fact, and surfaced in the UI."""

    query: str
    dense_ms: float = 0.0
    lexical_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    hydrate_ms: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)
    reranker: str = "none"
    weights: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return round(
            self.dense_ms + self.lexical_ms + self.fusion_ms
            + self.rerank_ms + self.hydrate_ms,
            1,
        )

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "dense_ms": round(self.dense_ms, 1),
            "lexical_ms": round(self.lexical_ms, 1),
            "fusion_ms": round(self.fusion_ms, 1),
            "rerank_ms": round(self.rerank_ms, 1),
            "hydrate_ms": round(self.hydrate_ms, 1),
            "total_ms": self.total_ms,
            "counts": self.counts,
            "reranker": self.reranker,
            "weights": self.weights,
        }


def lexical_index_path(settings: Settings, notebook_id: str):
    return settings.resolve(settings.faiss_index_dir) / f"{notebook_id}.lexical"


def build_lexical_index(
    db: Session, settings: Settings, notebook_id: str
) -> LexicalIndex:
    """(Re)build the BM25/TF-IDF index for a notebook and persist it.

    Called after ingestion rather than per query: term statistics only change
    when documents change, and rebuilding on the read path would put an O(corpus)
    cost on every question.
    """
    rows = db.execute(
        select(Chunk.id, Chunk.text).where(Chunk.notebook_id == notebook_id)
    ).all()
    index = LexicalIndex().fit([r[0] for r in rows], [r[1] for r in rows])
    index.save(lexical_index_path(settings, notebook_id))
    log.info("lexical_index_built", notebook=notebook_id, chunks=len(rows),
             vocab=len(index.vocab))
    return index


def load_lexical_index(
    db: Session, settings: Settings, notebook_id: str
) -> LexicalIndex:
    """Load from disk, rebuilding if absent or stale.

    Staleness is detected by comparing the indexed chunk count against the
    database, so a crash between writing chunks and writing the index cannot
    leave lexical retrieval silently blind to new documents.
    """
    index = LexicalIndex.load(lexical_index_path(settings, notebook_id))
    actual = db.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.notebook_id == notebook_id)
    ) or 0
    if index is None or index.n_docs != actual:
        return build_lexical_index(db, settings, notebook_id)
    return index


async def hybrid_search(
    db: Session,
    *,
    notebook_id: str,
    query: str,
    settings: Settings,
    provider: LLMProvider,
    store: VectorStore,
    reranker: Reranker,
) -> tuple[list[ScoredChunk], SearchTrace]:
    trace = SearchTrace(
        query=query,
        reranker=reranker.name,
        weights={
            "dense": settings.weight_dense,
            "bm25": settings.weight_bm25,
            "tfidf": settings.weight_tfidf,
        },
    )

    # --- dense ---
    t0 = time.perf_counter()
    query_vector = (await provider.embed([query]))[0]
    dense_hits = store.search(notebook_id, query_vector, settings.retrieve_top_k)
    trace.dense_ms = (time.perf_counter() - t0) * 1000

    # --- lexical ---
    t0 = time.perf_counter()
    index = load_lexical_index(db, settings, notebook_id)
    bm25_hits = index.search_bm25(query, settings.retrieve_top_k)
    tfidf_hits = index.search_tfidf(query, settings.retrieve_top_k)
    trace.lexical_ms = (time.perf_counter() - t0) * 1000

    trace.counts = {
        "dense": len(dense_hits),
        "bm25": len(bm25_hits),
        "tfidf": len(tfidf_hits),
    }

    # --- fuse ---
    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(
        {"dense": dense_hits, "bm25": bm25_hits, "tfidf": tfidf_hits},
        trace.weights,
        top_k=settings.fusion_top_k,
    )
    trace.fusion_ms = (time.perf_counter() - t0) * 1000
    trace.counts["fused"] = len(fused)

    if not fused:
        return [], trace

    # --- hydrate (needed before reranking: the reranker reads the text) ---
    t0 = time.perf_counter()
    rows = _load_chunks(db, [h.chunk_id for h in fused])
    for hit in fused:
        row = rows.get(hit.chunk_id)
        if row:
            hit.text = row[0].text
    trace.hydrate_ms = (time.perf_counter() - t0) * 1000

    # --- rerank ---
    t0 = time.perf_counter()
    final = reranker.rerank(query, fused, settings.final_top_k)
    trace.rerank_ms = (time.perf_counter() - t0) * 1000
    trace.counts["final"] = len(final)

    scored = _to_scored(final, rows)
    log.info("hybrid_search", notebook=notebook_id, **trace.counts,
             total_ms=trace.total_ms)
    return scored, trace


def _load_chunks(db: Session, chunk_ids: list[str]) -> dict[str, tuple[Chunk, str]]:
    if not chunk_ids:
        return {}
    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.id.in_(chunk_ids))
    ).all()
    return {chunk.id: (chunk, filename) for chunk, filename in rows}


def _to_scored(
    hits: list[SearchHit], rows: dict[str, tuple[Chunk, str]]
) -> list[ScoredChunk]:
    out: list[ScoredChunk] = []
    for hit in hits:
        row = rows.get(hit.chunk_id)
        if row is None:
            continue  # chunk deleted between retrieval and hydration
        chunk, filename = row
        out.append(
            ScoredChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_name=filename,
                ordinal=chunk.ordinal,
                page_from=chunk.page_from,
                page_to=chunk.page_to,
                text=chunk.text,
                score=hit.score,
                contributions=hit.meta.get("ranks", {}),
            )
        )
    return out
