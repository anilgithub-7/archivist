"""Chunking, with the two regressions that mattered pinned down.

Both bugs here shipped wrong citations rather than crashing, which is why they
get explicit tests: nothing else in the system would have caught them.
"""

from __future__ import annotations

import pytest

from app.services.chunking import (
    PARA_SEP,
    ParsedPage,
    chunk_pages,
    estimate_tokens,
    normalise,
)


def page(n: int, *paragraphs: str) -> ParsedPage:
    return ParsedPage(page_number=n, text=PARA_SEP.join(paragraphs))


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


# ---- the token estimate is not additive --------------------------------


def test_estimate_is_not_additive():
    """The bug behind the budget overflow: estimate_tokens is a max() of a
    word-based and a char-based figure, so which term wins can differ between
    the parts and the whole. Summing per-part estimates is therefore wrong in
    either direction, and the packing loop must measure the joined text."""
    char_dominated = "x" * 400          # one "word", 100 tokens by characters
    word_dominated = words(100)         # 100 words, 130 tokens by words
    parts = estimate_tokens(char_dominated) + estimate_tokens(word_dominated)
    whole = estimate_tokens(f"{char_dominated} {word_dominated}")
    assert parts != whole


def test_estimate_grows_with_length():
    assert estimate_tokens(words(10)) < estimate_tokens(words(100))


def test_estimate_has_a_floor_of_one():
    """Never 0: a zero estimate would make `fits()` accept unbounded empty
    units and divide-by-zero style logic elsewhere."""
    assert estimate_tokens("") == 1
    assert estimate_tokens(" ") == 1


# ---- budget ------------------------------------------------------------


@pytest.mark.parametrize(
    ("budget", "overlap"), [(256, 48), (512, 64), (128, 16), (1024, 128)]
)
def test_no_chunk_exceeds_its_budget(budget: int, overlap: int):
    """Measured on the joined text, which is the only honest check."""
    pages = [page(i, words(300, f"p{i}a"), words(300, f"p{i}b")) for i in range(1, 6)]
    chunks = chunk_pages(pages, chunk_tokens=budget, overlap_tokens=overlap)
    assert chunks
    over = [(c.ordinal, c.token_count) for c in chunks if c.token_count > budget]
    assert over == [], f"chunks over budget: {over}"
    # token_count must describe the text actually stored, not a running total.
    for c in chunks:
        assert c.token_count == estimate_tokens(c.text)


def test_a_single_oversized_paragraph_is_split():
    chunks = chunk_pages([page(1, words(2000))], chunk_tokens=128, overlap_tokens=16)
    assert len(chunks) > 1
    assert all(c.token_count <= 128 for c in chunks)


def test_an_unbroken_run_of_characters_is_still_split():
    """No whitespace to split on, so the word-level wrap sees a single "word"
    and returns it whole. Before the character fallback this produced one
    5000-token chunk against a 128 budget."""
    chunks = chunk_pages([page(1, "x" * 20_000)], chunk_tokens=128, overlap_tokens=16)
    assert len(chunks) > 1
    assert all(c.token_count <= 128 for c in chunks)


def test_cjk_text_is_split():
    """CJK prose has no spaces at all, so it is the realistic version of the
    case above rather than a synthetic one."""
    chunks = chunk_pages([page(1, "\u6771\u4eac" * 4000)], chunk_tokens=128,
                         overlap_tokens=16)
    assert len(chunks) > 1
    assert all(c.token_count <= 128 for c in chunks)
    assert "\u6771" in chunks[0].text


# ---- pages, i.e. citations ---------------------------------------------


def test_pages_advance_past_the_overlap_tail():
    """Regression: page_from was tracked by hand and only advanced when the
    buffer emptied -- which the carried-over overlap tail prevented. Every
    chunk reported page 1, so every citation pointed at page 1."""
    pages = [page(n, words(400, f"p{n}")) for n in range(1, 6)]
    chunks = chunk_pages(pages, chunk_tokens=256, overlap_tokens=48)
    assert len({c.page_from for c in chunks}) > 1, "every chunk claims one page"
    assert max(c.page_to for c in chunks) == 5
    assert min(c.page_from for c in chunks) == 1


def test_page_range_is_within_the_document():
    pages = [page(n, words(200, f"p{n}")) for n in range(1, 4)]
    for c in chunk_pages(pages, chunk_tokens=256, overlap_tokens=48):
        assert 1 <= c.page_from <= c.page_to <= 3


def test_page_range_covers_what_the_chunk_actually_contains():
    """page_from/page_to are derived from the buffered units, so a chunk
    spanning a page boundary must report both pages."""
    pages = [page(1, words(100, "alpha")), page(2, words(100, "beta"))]
    chunks = chunk_pages(pages, chunk_tokens=512, overlap_tokens=32)
    spanning = [c for c in chunks if "alpha0" in c.text and "beta0" in c.text]
    assert spanning, "expected one chunk to span the boundary"
    assert spanning[0].page_from == 1
    assert spanning[0].page_to == 2


def test_single_page_single_paragraph_reports_that_page():
    chunks = chunk_pages([page(7, "A short paragraph.")], chunk_tokens=512)
    assert len(chunks) == 1
    assert chunks[0].page_from == chunks[0].page_to == 7


# ---- ordering and content ----------------------------------------------


def test_ordinals_are_dense_and_sequential():
    pages = [page(n, words(300, f"p{n}")) for n in range(1, 5)]
    chunks = chunk_pages(pages, chunk_tokens=256, overlap_tokens=48)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_no_content_is_dropped():
    pages = [page(1, "First paragraph here.", "Second paragraph here.")]
    joined = " ".join(c.text for c in chunk_pages(pages, chunk_tokens=512))
    assert "First paragraph" in joined
    assert "Second paragraph" in joined


def test_overlap_actually_overlaps():
    """Between paragraphs, consecutive chunks share text."""
    pages = [page(1, *[words(60, f"q{i}") for i in range(20)])]
    chunks = chunk_pages(pages, chunk_tokens=256, overlap_tokens=48)
    assert len(chunks) > 1
    shared = [
        len(set(a.text.split()) & set(b.text.split()))
        for a, b in zip(chunks, chunks[1:])  # noqa: B905 - lengths differ by one by design
    ]
    assert all(n > 0 for n in shared), f"boundaries without overlap: {shared}"


def test_overlap_survives_an_oversized_paragraph():
    """Regression: split pieces used to fill the budget exactly, so the
    carried tail never fitted beside the next one and the packing loop dropped
    it -- overlap was silently zero for long unbroken prose. Pieces now reserve
    headroom. It stays best-effort, because never exceeding `chunk_tokens` wins
    over carrying a tail when the two conflict."""
    chunks = chunk_pages([page(1, words(600, "tok"))], chunk_tokens=128,
                         overlap_tokens=32)
    shared = [
        len(set(a.text.split()) & set(b.text.split()))
        for a, b in zip(chunks, chunks[1:])  # noqa: B905 - lengths differ by one by design
    ]
    assert sum(1 for n in shared if n > 0) > len(shared) // 2, (
        f"overlap mostly absent: {shared}"
    )


def test_zero_overlap_is_allowed():
    chunks = chunk_pages([page(1, words(600))], chunk_tokens=128, overlap_tokens=0)
    assert all(c.token_count <= 128 for c in chunks)


def test_overlap_must_be_smaller_than_the_budget():
    with pytest.raises(ValueError, match="smaller"):
        chunk_pages([page(1, "text")], chunk_tokens=64, overlap_tokens=64)


# ---- degenerate input ---------------------------------------------------


def test_empty_pages_produce_no_chunks():
    assert chunk_pages([]) == []
    assert chunk_pages([page(1, "")]) == []
    assert chunk_pages([page(1, "   "), page(2, "\n\n")]) == []


def test_blank_pages_between_real_ones_do_not_break_attribution():
    pages = [page(1, "Real content on one."), page(2, ""), page(3, "Real content on three.")]
    chunks = chunk_pages(pages, chunk_tokens=512)
    assert chunks
    assert all(c.page_from in (1, 3) for c in chunks)


# ---- normalisation ------------------------------------------------------


def test_normalise_collapses_runaway_blank_lines():
    assert normalise("a\n\n\n\n\n\nb") == "a\n\nb"


def test_normalise_strips_trailing_whitespace_per_line():
    assert "   \n" not in normalise("line one   \nline two   ")


def test_normalise_of_whitespace_is_empty():
    assert normalise("   \n\n   \t  ") == ""


def test_paragraph_separator_is_the_one_chunking_splits_on():
    """PARA_SEP exists because a heredoc once mangled the literal."""
    assert PARA_SEP == "\n\n"
