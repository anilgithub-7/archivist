"""BM25 and TF-IDF, implemented directly rather than pulled from a library.

Both are small enough to write honestly, and writing them means the scoring is
inspectable -- which matters when you have to explain why a passage ranked where
it did. They also complement dense retrieval in different ways:

  * BM25 rewards rare exact terms with saturation, so a product code or a
    surname that an embedding smooths away still retrieves.
  * TF-IDF cosine is length-normalised and smoother; it helps on longer, more
    descriptive queries where BM25's saturation discards signal.

Scale note: these build dense numpy matrices over the notebook's vocabulary.
For a personal corpus (thousands of chunks) that is fast and simple. Past
roughly 10^5 chunks, move to a sparse matrix or hand lexical search to a real
inverted index.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.retrieval.base import SearchHit

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_'][a-z0-9]+)*")

#: Deliberately short. An aggressive stop list hurts a question-answering
#: system, where "how", "why" and "not" carry real meaning.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "to", "was", "were", "will", "with",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class LexicalIndex:
    """Term statistics for one notebook, serving both BM25 and TF-IDF."""

    k1: float = 1.5
    b: float = 0.75

    chunk_ids: list[str] = None          # type: ignore[assignment]
    vocab: dict[str, int] = None         # type: ignore[assignment]
    tf: np.ndarray = None                # type: ignore[assignment]  (n_docs, n_terms)
    df: np.ndarray = None                # type: ignore[assignment]
    doc_len: np.ndarray = None           # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.chunk_ids is None:
            self.chunk_ids = []
            self.vocab = {}
            self.tf = np.zeros((0, 0), dtype=np.float32)
            self.df = np.zeros(0, dtype=np.float32)
            self.doc_len = np.zeros(0, dtype=np.float32)

    # ---- build ----------------------------------------------------------

    def fit(self, chunk_ids: list[str], texts: list[str]) -> LexicalIndex:
        if len(chunk_ids) != len(texts):
            raise ValueError("chunk_ids and texts must be the same length")

        tokenised = [tokenize(t) for t in texts]
        vocab: dict[str, int] = {}
        for toks in tokenised:
            for tok in toks:
                if tok not in vocab:
                    vocab[tok] = len(vocab)

        tf = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for i, toks in enumerate(tokenised):
            for tok in toks:
                tf[i, vocab[tok]] += 1.0

        self.chunk_ids = list(chunk_ids)
        self.vocab = vocab
        self.tf = tf
        self.df = (tf > 0).sum(axis=0).astype(np.float32)
        self.doc_len = tf.sum(axis=1).astype(np.float32)
        return self

    @property
    def n_docs(self) -> int:
        return len(self.chunk_ids)

    @property
    def avg_doc_len(self) -> float:
        return float(self.doc_len.mean()) if self.n_docs else 0.0

    def _query_columns(self, query: str) -> list[int]:
        return [self.vocab[t] for t in tokenize(query) if t in self.vocab]

    # ---- BM25 -----------------------------------------------------------

    def search_bm25(self, query: str, k: int) -> list[SearchHit]:
        cols = self._query_columns(query)
        if not cols or not self.n_docs:
            return []

        n = self.n_docs
        avgdl = self.avg_doc_len or 1.0
        # Robertson/Sparck-Jones IDF with the +1 guard, so a term appearing in
        # every document scores ~0 instead of going negative.
        idf = np.log(1.0 + (n - self.df[cols] + 0.5) / (self.df[cols] + 0.5))

        freqs = self.tf[:, cols]                                  # (n_docs, |q|)
        denom = freqs + self.k1 * (
            1.0 - self.b + self.b * (self.doc_len[:, None] / avgdl)
        )
        scores = ((freqs * (self.k1 + 1.0)) / np.maximum(denom, 1e-9)) @ idf
        return self._top_k(scores, k, "bm25")

    # ---- TF-IDF cosine --------------------------------------------------

    def search_tfidf(self, query: str, k: int) -> list[SearchHit]:
        cols = self._query_columns(query)
        if not cols or not self.n_docs:
            return []

        n = self.n_docs
        # Smoothed IDF, matching the usual sklearn-style formulation.
        idf_all = np.log((1.0 + n) / (1.0 + self.df)) + 1.0

        doc_w = self.tf * idf_all                                 # (n_docs, n_terms)
        doc_norm = np.linalg.norm(doc_w, axis=1)

        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for c in cols:
            q_vec[c] += 1.0
        q_w = q_vec * idf_all
        q_norm = float(np.linalg.norm(q_w))
        if q_norm == 0.0:
            return []

        scores = (doc_w @ q_w) / np.maximum(doc_norm * q_norm, 1e-9)
        return self._top_k(scores, k, "tfidf")

    def _top_k(self, scores: np.ndarray, k: int, source: str) -> list[SearchHit]:
        k = min(k, len(scores))
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [
            SearchHit(chunk_id=self.chunk_ids[i], score=float(scores[i]), source=source)
            for i in idx
            if scores[i] > 0.0
        ]

    # ---- persistence ----------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), tf=self.tf, df=self.df,
                            doc_len=self.doc_len)
        path.with_suffix(".json").write_text(
            json.dumps({"chunk_ids": self.chunk_ids, "vocab": self.vocab}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> LexicalIndex | None:
        npz, meta = path.with_suffix(".npz"), path.with_suffix(".json")
        if not (npz.exists() and meta.exists()):
            return None
        data = np.load(npz)
        blob = json.loads(meta.read_text(encoding="utf-8"))
        idx = cls()
        idx.chunk_ids = blob["chunk_ids"]
        idx.vocab = blob["vocab"]
        idx.tf = data["tf"]
        idx.df = data["df"]
        idx.doc_len = data["doc_len"]
        return idx
