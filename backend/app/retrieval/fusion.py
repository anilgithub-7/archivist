"""Reciprocal rank fusion.

The problem fusion solves: a cosine similarity of 0.74 and a BM25 score of 2.54
are not comparable. Normalising them (min-max, z-score) is fragile because the
distributions shift with every query and corpus.

RRF sidesteps scores entirely and uses only *rank*:

    score(d) = sum over retrievers r of  w_r / (K + rank_r(d))

with rank starting at 1. K (60 by convention, from Cormack et al. 2009) damps
the top of each list so one retriever's confident first place cannot dominate;
it also means a document ranked highly by two retrievers beats one ranked first
by a single retriever, which is exactly the behaviour you want from an ensemble.

Weights let a retriever be de-emphasised without removing it -- TF-IDF defaults
to 0.5 because it largely agrees with BM25 and would otherwise double-count the
lexical signal.
"""

from __future__ import annotations

from collections import defaultdict

from app.retrieval.base import SearchHit

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[SearchHit]],
    weights: dict[str, float] | None = None,
    *,
    k: int = RRF_K,
    top_k: int = 12,
) -> list[SearchHit]:
    """Fuse several ranked lists into one.

    Args:
        ranked_lists: retriever name -> hits, already in descending relevance.
        weights: retriever name -> weight; missing names default to 1.0.
        k: RRF damping constant.
        top_k: how many fused results to return.

    Returns:
        Hits carrying the fused score, with `meta["ranks"]` recording the rank
        each retriever gave the chunk -- so a UI can explain why it surfaced.
    """
    weights = weights or {}
    fused: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    texts: dict[str, str | None] = {}

    for retriever, hits in ranked_lists.items():
        weight = weights.get(retriever, 1.0)
        if weight == 0.0:
            continue
        for position, hit in enumerate(hits, start=1):
            fused[hit.chunk_id] += weight / (k + position)
            ranks[hit.chunk_id][retriever] = position
            if hit.text and hit.chunk_id not in texts:
                texts[hit.chunk_id] = hit.text

    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        SearchHit(
            chunk_id=cid,
            score=score,
            source="fused",
            text=texts.get(cid),
            meta={"ranks": dict(ranks[cid])},
        )
        for cid, score in ordered
    ]
