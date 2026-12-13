"""Prompt assembly, leakage stripping and citation extraction.

The leakage stripper is the fiddliest code in the project: it was introduced to
fix one bug, caused another, and the second fix had to not truncate legitimate
answers. Hence the case list.
"""

from __future__ import annotations

import pytest

from app.retrieval.base import ScoredChunk
from app.services.chat import (
    build_context,
    build_turns,
    count_invented_markers,
    extract_citations,
    strip_prompt_leakage,
)


def chunk(n: int, text: str = "Some passage text.", page: int = 1) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"c{n}",
        document_id=f"d{n}",
        document_name=f"doc{n}.pdf",
        ordinal=n,
        page_from=page,
        page_to=page,
        text=text,
        score=0.04,
        contributions={"dense": 1},
    )


CHUNKS = [chunk(1), chunk(2), chunk(3)]


# ---- leakage stripping -------------------------------------------------


def test_a_clean_answer_is_untouched():
    answer = "He worked at RONB [1] from 2021 to 2022 [1]."
    assert strip_prompt_leakage(answer) == answer


def test_a_bare_answer_label_is_removed():
    assert strip_prompt_leakage("Answer: He worked at RONB [1].") == "He worked at RONB [1]."


def test_an_echoed_scaffold_block_is_removed():
    """The regression the first fix missed: stripping the label left the
    echoed block above it in place."""
    leaked = (
        "Sources:\n\n[1] doc1.pdf (p.1)\nSome passage text.\n\n"
        "Question: Where did he work?\n\n"
        "Answer: He worked at RONB [1]."
    )
    assert strip_prompt_leakage(leaked) == "He worked at RONB [1]."


def test_the_last_answer_label_wins():
    leaked = "Answer: a draft\n\nQuestion: restated\n\nAnswer: the real answer [1]."
    assert strip_prompt_leakage(leaked) == "the real answer [1]."


def test_a_legitimate_answer_containing_the_word_is_not_truncated():
    """The case that broke the naive fix. Nothing before the word looks like
    scaffolding, so nothing may be removed."""
    answer = "The document gives no answer: the section is blank [2]."
    assert strip_prompt_leakage(answer) == answer


def test_a_sentence_mentioning_sources_is_kept():
    answer = "Both sources: [1] and [2] agree on the date."
    assert strip_prompt_leakage(answer) == answer


def test_an_echoed_source_list_without_a_label_is_removed():
    leaked = "Sources:\n[1] doc1.pdf (p.1)\n[2] doc2.pdf (p.2)\n\nThe answer is yes [1]."
    assert "doc1.pdf" not in strip_prompt_leakage(leaked)


def test_stripping_is_idempotent():
    leaked = "Question: x\n\nAnswer: the answer [1]."
    once = strip_prompt_leakage(leaked)
    assert strip_prompt_leakage(once) == once


def test_stripping_never_empties_a_non_empty_answer():
    for case in [
        "Answer:",
        "Sources:",
        "Answer: [1]",
        "Question: what?\n\nAnswer: it depends [1].",
    ]:
        assert strip_prompt_leakage(case) is not None


def test_whitespace_is_trimmed():
    assert strip_prompt_leakage("  \n Answer:  spaced [1].  \n ") == "spaced [1]."


# ---- context building ---------------------------------------------------


def test_sources_are_numbered_from_one():
    ctx = build_context(CHUNKS)
    assert "[1] doc1.pdf" in ctx
    assert "[3] doc3.pdf" in ctx
    assert "[0]" not in ctx


def test_a_single_page_is_rendered_as_p():
    assert "(p.4)" in build_context([chunk(1, page=4)])


def test_a_page_range_is_rendered_as_pp():
    c = chunk(1)
    c.page_from, c.page_to = 2, 5
    assert "(pp.2-5)" in build_context([c])


def test_long_passages_are_truncated_on_a_word_boundary():
    ctx = build_context([chunk(1, "word " * 2000)], max_chars=100)
    assert ctx.endswith("...")
    assert len(ctx) < 400


def test_truncation_does_not_cut_mid_word():
    ctx = build_context([chunk(1, "alphabet " * 500)], max_chars=50)
    body = ctx.split("\n", 1)[1]
    assert "alphabe " not in body


def test_empty_context_is_empty():
    assert build_context([]) == ""


# ---- turn assembly ------------------------------------------------------


def test_turns_start_with_the_system_prompt():
    turns = build_turns("Where did he work?", CHUNKS)
    assert turns[0].role == "system"


def test_the_question_and_sources_ride_together():
    turns = build_turns("Where did he work?", CHUNKS)
    assert turns[-1].role == "user"
    assert "Where did he work?" in turns[-1].content
    assert "[1] doc1.pdf" in turns[-1].content


def test_history_is_trimmed_to_the_tail():
    from app.llm.base import ChatTurn

    history = [ChatTurn("user", f"q{i}") for i in range(20)]
    turns = build_turns("latest", CHUNKS, history, max_history=4)
    bodies = [t.content for t in turns]
    assert "q19" in bodies
    assert "q0" not in bodies


def test_no_history_is_fine():
    assert len(build_turns("q", CHUNKS)) == 2


# ---- citations ----------------------------------------------------------


def test_markers_map_to_their_chunks():
    cites = extract_citations("Yes [1] and also [3].", CHUNKS)
    assert [c.marker for c in cites] == [1, 3]
    assert [c.chunk_id for c in cites] == ["c1", "c3"]


def test_citation_order_follows_the_answer():
    assert [c.marker for c in extract_citations("First [3], then [1].", CHUNKS)] == [3, 1]


def test_repeated_markers_are_deduplicated():
    assert [c.marker for c in extract_citations("[1] and [1] again [1].", CHUNKS)] == [1]


def test_out_of_range_markers_are_dropped():
    """Surfacing one would be a fabricated reference."""
    cites = extract_citations("Supported [1], invented [9], also [99].", CHUNKS)
    assert [c.marker for c in cites] == [1]


def test_marker_zero_is_dropped():
    assert extract_citations("See [0].", CHUNKS) == []


def test_an_uncited_answer_yields_no_citations():
    assert extract_citations("No sources used at all.", CHUNKS) == []


def test_citations_carry_what_the_ui_needs():
    c = extract_citations("Yes [2].", CHUNKS)[0]
    assert c.document_name == "doc2.pdf"
    assert c.page_from == 1 and c.page_to == 1
    assert c.snippet
    assert c.retrievers == {"dense": 1}


def test_snippets_are_whitespace_normalised():
    c = extract_citations("Yes [1].", [chunk(1, "ragged\n\n  text   here")])[0]
    assert c.snippet == "ragged text here"


def test_long_snippets_are_truncated():
    c = extract_citations("Yes [1].", [chunk(1, "word " * 500)])[0]
    assert c.snippet.endswith("...")
    assert len(c.snippet) <= 330


def test_citations_against_no_chunks_are_empty():
    assert extract_citations("Yes [1].", []) == []


# ---- invented markers ---------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "n_sources", "expected"),
    [
        ("All good [1] [2].", 3, 0),
        ("Invented [7].", 3, 1),
        ("Two bad [7] [8], one good [1].", 3, 2),
        ("Repeated bad [7] [7].", 3, 2),   # occurrences, not distinct markers
        ("Nothing cited.", 3, 0),
        ("Cited [1].", 0, 1),
    ],
)
def test_invented_markers_are_counted(answer: str, n_sources: int, expected: int):
    """Counts occurrences rather than distinct markers: the metric exists to
    track how often the model points at nothing, and twice is worse than once."""
    assert count_invented_markers(answer, n_sources) == expected
