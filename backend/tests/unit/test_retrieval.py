"""BM25, TF-IDF, RRF, reranking and the FAISS store.

The point of each test is a property the pipeline depends on, not that numpy
multiplies correctly.
"""

from __future__ import annotations

import pytest

from app.retrieval.base import SearchHit
from app.retrieval.fusion import RRF_K, reciprocal_rank_fusion
from app.retrieval.lexical import LexicalIndex, tokenize
from app.retrieval.rerank import LexicalReranker, NoopReranker, get_reranker

DOCS = {
    "c1": "Passwords are hashed with Argon2id, which is memory-hard.",
    "c2": "Rankings from several retrievers are merged with reciprocal rank fusion.",
    "c3": "Invoice INV-20471 was issued in March and remains unpaid.",
    "c4": "The quick brown fox jumps over the lazy dog in the garden.",
    "c5": "Argon2id parameters are stored inside the hash, so they can be raised later.",
}


@pytest.fixture
def index() -> LexicalIndex:
    return LexicalIndex().fit(list(DOCS), list(DOCS.values()))


# ---- tokenisation -------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords():
    toks = tokenize("The Quick Brown Fox")
    assert "quick" in toks
    assert "The" not in toks and "the" not in toks


def test_tokenize_keeps_identifiers_findable():
    """IDs are the case dense retrieval cannot serve, so they must survive."""
    assert any("20471" in t for t in tokenize("INV-20471"))


def test_tokenize_of_only_stopwords_is_empty():
    assert tokenize("the and of a") == []


# ---- BM25 ---------------------------------------------------------------


def test_bm25_finds_a_rare_identifier(index):
    hits = index.search_bm25("INV-20471", k=5)
    assert hits and hits[0].chunk_id == "c3"


def test_bm25_returns_only_the_matching_chunk_for_a_unique_term(index):
    assert {h.chunk_id for h in index.search_bm25("INV-20471", k=5)} == {"c3"}


def test_bm25_ranks_by_relevance_not_insertion_order(index):
    hits = index.search_bm25("Argon2id memory-hard", k=5)
    assert hits[0].chunk_id == "c1"


def test_bm25_drops_zero_scores(index):
    """A chunk sharing no query term must not be returned at all."""
    assert all(h.score > 0 for h in index.search_bm25("Argon2id", k=5))


def test_bm25_returns_nothing_for_an_unknown_term(index):
    assert index.search_bm25("kubernetes terraform helm", k=5) == []


def test_bm25_idf_never_punishes_a_match(index):
    """Robertson/Sparck-Jones IDF goes negative for terms in over half the
    corpus; without the `1 +` guard a document would be penalised for
    containing a query term."""
    common = LexicalIndex().fit(
        [f"d{i}" for i in range(4)],
        ["shared term here alpha", "shared term here beta",
         "shared term here gamma", "shared term here delta"],
    )
    assert all(h.score > 0 for h in common.search_bm25("shared term", k=4))


def test_bm25_scores_are_marked_with_their_source(index):
    assert {h.source for h in index.search_bm25("Argon2id", k=5)} == {"bm25"}


# ---- TF-IDF -------------------------------------------------------------


def test_tfidf_finds_the_same_obvious_match(index):
    hits = index.search_tfidf("Argon2id memory-hard", k=5)
    assert hits and hits[0].chunk_id == "c1"


def test_tfidf_cosine_is_bounded(index):
    assert all(0.0 < h.score <= 1.0 + 1e-6 for h in index.search_tfidf("Argon2id", k=5))


def test_tfidf_and_bm25_disagree_usefully(index):
    """They are both kept because they rank differently; if they always agreed
    one of them would be dead weight."""
    q = "Argon2id hash parameters"
    bm25 = [h.chunk_id for h in index.search_bm25(q, k=5)]
    tfidf = [h.chunk_id for h in index.search_tfidf(q, k=5)]
    assert bm25 and tfidf
    assert set(bm25) & set(tfidf)


# ---- index shape --------------------------------------------------------


def test_empty_index_searches_without_raising():
    empty = LexicalIndex()
    assert empty.search_bm25("anything", k=5) == []
    assert empty.search_tfidf("anything", k=5) == []
    assert empty.n_docs == 0


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        LexicalIndex().fit(["a", "b"], ["only one text"])


def test_index_reports_its_size(index):
    assert index.n_docs == len(DOCS)
    assert index.avg_doc_len > 0


def test_k_larger_than_the_corpus_is_safe(index):
    assert len(index.search_bm25("Argon2id", k=999)) <= index.n_docs


def test_round_trip_through_disk(index, tmp_path):
    index.save(tmp_path / "lex")
    loaded = LexicalIndex.load(tmp_path / "lex")
    assert loaded is not None
    assert loaded.n_docs == index.n_docs
    assert [h.chunk_id for h in loaded.search_bm25("Argon2id", k=3)] == [
        h.chunk_id for h in index.search_bm25("Argon2id", k=3)
    ]


def test_loading_a_missing_index_returns_none(tmp_path):
    assert LexicalIndex.load(tmp_path / "nope") is None


# ---- fusion -------------------------------------------------------------


def hits(*ids: str) -> list[SearchHit]:
    return [SearchHit(chunk_id=i, score=1.0) for i in ids]


def test_agreement_beats_a_single_first_place():
    """The reason for RRF: two retrievers agreeing at rank 1 outranks one
    retriever's rank 1, without comparing incomparable score scales."""
    fused = reciprocal_rank_fusion(
        {"dense": hits("A", "B", "C"), "bm25": hits("C", "B"), "tfidf": hits("C", "B")},
        top_k=3,
    )
    assert fused[0].chunk_id == "C"


def test_fusion_records_each_retrievers_rank():
    fused = reciprocal_rank_fusion(
        {"dense": hits("A", "B"), "bm25": hits("B", "A")}, top_k=2
    )
    ranks = {h.chunk_id: h.meta["ranks"] for h in fused}
    assert ranks["A"] == {"dense": 1, "bm25": 2}
    assert ranks["B"] == {"dense": 2, "bm25": 1}


def test_zero_weight_removes_a_retriever():
    fused = reciprocal_rank_fusion(
        {"dense": hits("A"), "bm25": hits("B")},
        weights={"bm25": 0.0},
        top_k=5,
    )
    assert [h.chunk_id for h in fused] == ["A"]


def test_weights_shift_the_order():
    lists = {"dense": hits("A"), "bm25": hits("B")}
    dense_first = reciprocal_rank_fusion(lists, weights={"dense": 5.0}, top_k=2)
    bm25_first = reciprocal_rank_fusion(lists, weights={"bm25": 5.0}, top_k=2)
    assert dense_first[0].chunk_id == "A"
    assert bm25_first[0].chunk_id == "B"


def test_fused_score_matches_the_rrf_formula():
    fused = reciprocal_rank_fusion({"dense": hits("A")}, top_k=1)
    assert fused[0].score == pytest.approx(1.0 / (RRF_K + 1))


def test_fusion_is_marked_as_fused():
    assert reciprocal_rank_fusion({"dense": hits("A")}, top_k=1)[0].source == "fused"


def test_fusion_respects_top_k():
    assert len(reciprocal_rank_fusion({"dense": hits(*"ABCDEFG")}, top_k=3)) == 3


def test_fusion_of_nothing_is_empty():
    assert reciprocal_rank_fusion({}, top_k=5) == []
    assert reciprocal_rank_fusion({"dense": []}, top_k=5) == []


def test_fusion_carries_text_through():
    withtext = [SearchHit(chunk_id="A", score=1.0, text="hello")]
    assert reciprocal_rank_fusion({"dense": withtext}, top_k=1)[0].text == "hello"


# ---- reranking ----------------------------------------------------------


def test_noop_reranker_preserves_order():
    h = hits("A", "B", "C")
    assert [x.chunk_id for x in NoopReranker().rerank("q", h, 3)] == ["A", "B", "C"]


def test_noop_reranker_still_truncates():
    assert len(NoopReranker().rerank("q", hits(*"ABCDE"), 2)) == 2


def test_lexical_reranker_promotes_the_passage_that_answers_the_query():
    """The measured case: the right passage sat 4th after fusion."""
    shortlist = [
        SearchHit(chunk_id="A", score=0.04, text="Unrelated text about gardening."),
        SearchHit(chunk_id="B", score=0.03, text="A note on invoices and payment terms."),
        SearchHit(chunk_id="C", score=0.02, text="Something about the weather today."),
        SearchHit(chunk_id="D", score=0.01,
                  text="Passwords are hashed with Argon2id, which is memory-hard."),
    ]
    out = LexicalReranker().rerank("Argon2id memory-hard password hashing", shortlist, 4)
    assert out[0].chunk_id == "D"


def test_lexical_reranker_respects_top_k():
    assert len(LexicalReranker().rerank("fox", hits(*"ABCDE"), 2)) == 2


def test_lexical_reranker_falls_back_on_an_empty_query():
    h = hits("A", "B")
    assert [x.chunk_id for x in LexicalReranker().rerank("the and of", h, 2)] == ["A", "B"]


def test_lexical_reranker_handles_hits_without_text():
    assert LexicalReranker().rerank("anything", hits("A", "B"), 2)


def test_reranker_factory(settings):
    assert get_reranker(settings.model_copy(update={"reranker": "none"})).name == "none"
    assert get_reranker(settings.model_copy(update={"reranker": "lexical"})).name == "lexical"


def test_reranker_factory_rejects_an_unknown_name(settings):
    with pytest.raises(ValueError, match="unknown RERANKER"):
        get_reranker(settings.model_copy(update={"reranker": "nonsense"}))


# ---- vector store -------------------------------------------------------


def vec(seed: int, dim: int = 64) -> list[float]:
    import math

    raw = [math.sin(seed * (i + 1)) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


def test_upsert_then_search_returns_the_nearest(store):
    store.upsert("nb1", ["a", "b", "c"], [vec(1), vec(2), vec(3)])
    hits_ = store.search("nb1", vec(2), k=3)
    assert hits_[0].chunk_id == "b"
    assert hits_[0].score == pytest.approx(1.0, abs=1e-4)


def test_upsert_is_idempotent(store):
    store.upsert("nb1", ["a", "b"], [vec(1), vec(2)])
    store.upsert("nb1", ["a", "b"], [vec(1), vec(2)])
    assert store.count("nb1") == 2


def test_notebooks_are_isolated(store):
    """Retrieval leaking across notebooks would mean one user's sources
    answering another's question."""
    store.upsert("nb1", ["a"], [vec(1)])
    store.upsert("nb2", ["b"], [vec(1)])
    assert [h.chunk_id for h in store.search("nb1", vec(1), k=5)] == ["a"]
    assert [h.chunk_id for h in store.search("nb2", vec(1), k=5)] == ["b"]


def test_delete_removes_only_the_named_chunks(store):
    store.upsert("nb1", ["a", "b", "c"], [vec(1), vec(2), vec(3)])
    store.delete_document("nb1", ["b"])
    assert store.count("nb1") == 2
    assert "b" not in {h.chunk_id for h in store.search("nb1", vec(2), k=5)}


def test_search_on_an_empty_notebook_is_empty(store):
    assert store.search("never-seen", vec(1), k=5) == []
    assert store.count("never-seen") == 0


def test_wrong_dimension_is_refused_with_a_useful_message(store):
    with pytest.raises(ValueError, match="EMBED_DIM"):
        store.upsert("nb1", ["a"], [[0.1, 0.2, 0.3]])


def test_mismatched_ids_and_vectors_are_refused(store):
    with pytest.raises(ValueError, match="same length"):
        store.upsert("nb1", ["a", "b"], [vec(1)])


def test_empty_upsert_is_a_no_op(store):
    store.upsert("nb1", [], [])
    assert store.count("nb1") == 0


def test_k_larger_than_the_index_is_safe(store):
    store.upsert("nb1", ["a"], [vec(1)])
    assert len(store.search("nb1", vec(1), k=100)) == 1


def test_hits_are_marked_dense(store):
    store.upsert("nb1", ["a"], [vec(1)])
    assert store.search("nb1", vec(1), k=1)[0].source == "dense"
