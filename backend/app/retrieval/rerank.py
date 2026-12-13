"""Reranking: reorder the fused shortlist before it reaches the LLM.

Retrieval optimises for recall over a whole notebook; reranking optimises for
precision over ~12 candidates. It matters because the generator only sees
FINAL_TOP_K passages, so what sits in those slots determines the answer.

Three strategies, chosen by RERANKER:

  none           pass the fused order through. The honest baseline -- always
                 measure against it before claiming a reranker helps.
  lexical        default. Scores query-term coverage, exact phrase hits and
                 how early the match appears, then blends with the fused rank.
                 No model, no extra dependency, microseconds per candidate.
  cross_encoder  a real cross-encoder (query, passage) -> relevance. Strongest
                 quality, but it needs `pip install -e ".[rerank]"` (pulls
                 torch, ~250MB) and on CPU costs ~50-150ms per candidate.

The lexical reranker exists because a cross-encoder is a heavy dependency to
force on anyone cloning this, and because on a CPU-only machine the latency is
real. It is a genuine heuristic, not a stub -- see docs/RETRIEVAL.md for the
measured comparison.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from app.core.config import Settings
from app.core.logging import get_logger
from app.retrieval.base import SearchHit
from app.retrieval.lexical import tokenize

log = get_logger("retrieval.rerank")


@runtime_checkable
class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class NoopReranker:
    name = "none"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return hits[:top_k]


class LexicalReranker:
    """Heuristic precision pass over the shortlist.

    Signals, in rough order of weight:
      * coverage    -- fraction of distinct query terms the passage contains.
                       The dominant term: a passage missing half the question
                       rarely answers it.
      * phrase      -- the full query appearing verbatim is a strong signal
                       that embeddings tend to dilute.
      * earliness   -- a match in the first sentence usually means the passage
                       is *about* the query, not merely mentioning it.
      * density     -- matches per token, so a short exact passage is not
                       beaten by a long one that mentions everything once.

    Blended with the retriever's own fused rank so a passage every retriever
    liked is not discarded on lexical grounds alone.
    """

    name = "lexical"

    W_COVERAGE = 0.50
    W_PHRASE = 0.15
    W_EARLY = 0.10
    W_DENSITY = 0.10
    W_PRIOR = 0.15

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return hits[:top_k]

        q_phrase = " ".join(tokenize(query))
        n = len(hits)

        scored: list[tuple[float, SearchHit]] = []
        for position, hit in enumerate(hits):
            text = hit.text or ""
            tokens = tokenize(text)
            if not tokens:
                scored.append((0.0, hit))
                continue

            present = q_terms & set(tokens)
            coverage = len(present) / len(q_terms)

            phrase = 1.0 if q_phrase and q_phrase in " ".join(tokens) else 0.0

            first = next((i for i, t in enumerate(tokens) if t in q_terms), None)
            earliness = 1.0 - (first / len(tokens)) if first is not None else 0.0

            matches = sum(1 for t in tokens if t in q_terms)
            # log-dampened so a long passage repeating a term is not rewarded
            # without limit
            density = min(1.0, math.log1p(matches) / math.log1p(max(len(tokens) / 8, 2)))

            # Prior: where fusion already placed it, normalised to [0, 1].
            prior = 1.0 - (position / max(n - 1, 1))

            score = (
                self.W_COVERAGE * coverage
                + self.W_PHRASE * phrase
                + self.W_EARLY * earliness
                + self.W_DENSITY * density
                + self.W_PRIOR * prior
            )
            scored.append((score, hit))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[SearchHit] = []
        for score, hit in scored[:top_k]:
            hit.meta = {**hit.meta, "rerank_score": round(score, 4), "reranker": self.name}
            out.append(hit)
        return out


class CrossEncoderReranker:
    """sentence-transformers cross-encoder. Loaded lazily and cached."""

    name = "cross_encoder"
    _model = None  # class-level: loading costs seconds, so do it once

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def _load(self):
        if CrossEncoderReranker._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "RERANKER=cross_encoder needs the optional extra:\n"
                    '    pip install -e ".[rerank]"\n'
                    "Or set RERANKER=lexical to use the dependency-free reranker."
                ) from exc
            log.info("loading_cross_encoder", model=self.model_name)
            CrossEncoderReranker._model = CrossEncoder(self.model_name)
        return CrossEncoderReranker._model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        candidates = [h for h in hits if h.text]
        if not candidates:
            return hits[:top_k]

        model = self._load()
        scores = model.predict([(query, h.text or "") for h in candidates])

        ranked = sorted(zip(scores, candidates, strict=True), key=lambda p: float(p[0]),
                        reverse=True)
        out: list[SearchHit] = []
        for score, hit in ranked[:top_k]:
            hit.meta = {**hit.meta, "rerank_score": round(float(score), 4),
                        "reranker": self.name}
            out.append(hit)
        return out


def get_reranker(settings: Settings) -> Reranker:
    match settings.reranker:
        case "none":
            return NoopReranker()
        case "lexical":
            return LexicalReranker()
        case "cross_encoder":
            return CrossEncoderReranker(settings.cross_encoder_model)
    raise ValueError(f"unknown RERANKER: {settings.reranker}")
