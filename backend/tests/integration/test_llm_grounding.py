"""Prompt-faithfulness tests against a live model.

Every other test in this suite runs against `FakeProvider`, which returns a
canned string. That is the right trade for testing indexing, filtering and
plumbing, but it means the prompt itself -- the only thing standing between a
retrieved passage and a fabricated answer -- had no coverage at all. The bug
these tests were written for proves the cost: asked for a "warranty period"
about a document that defines a loan period, the model answered "the warranty
period for loans is 21 days [1]". A real figure, from a real source, under a
label the source never used, and a green test suite throughout.

Run with:

    ARCHIVIST_TEST_LLM=1 pytest tests/integration/test_llm_grounding.py -v

These are slow (a few seconds per question on CPU) and skipped by default.
They assert on *behaviour classes*, not exact strings: a local 3B model does
not emit stable prose, so asserting "the answer contains 19:40" is meaningful
while asserting the whole sentence is not.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.llm.base import get_provider
from app.retrieval.base import ScoredChunk
from app.services.chat import answer_question

pytestmark = pytest.mark.llm


# --------------------------------------------------------------------------
# Source material
# --------------------------------------------------------------------------
# Deliberately not about valves. The prompt's own worked example uses a
# "Kessel-9 valve rated to 12 bar, shipped in crates of forty", so a fixture
# mentioning valves, bar or crates cannot distinguish a model reading the
# source from a model copying the example. An earlier version of this file
# made exactly that mistake.

PAGE_ONE = """\
VERRICK ARCHIVE READER REGULATIONS
OPENING HOURS
The Verrick Reading Room closes at 19:40 on weekdays.
On Saturdays the room closes at 13:15.
The archive is shut on the first Monday of each month.
LOANS AND RENEWALS
Loans run for 21 days and may be renewed twice.
Overdue material incurs a fine of 40 pence per day.
The fine is capped at 12 pounds for any single item.
Unpaid fines above 5 pounds suspend borrowing rights immediately."""

PAGE_TWO = """\
RESTRICTED MATERIAL
Manuscript MS-408 may only be consulted in Room C.
Room C requires a supervising archivist to be present.
Items in the Thornbury bequest are closed until 2041.
Only pencil may be used in Room C; pens are confiscated.
Requests for restricted material close at 16:00."""


def _chunk(ordinal: int, text: str, page: int) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"chunk-{ordinal}",
        document_id="doc-1",
        document_name="verrick-regulations.pdf",
        ordinal=ordinal,
        page_from=page,
        page_to=page,
        text=text,
        score=1.0 - ordinal / 10,
    )


@pytest.fixture(scope="module")
def chunks() -> list[ScoredChunk]:
    return [_chunk(0, PAGE_ONE, 1), _chunk(1, PAGE_TWO, 2)]


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="module")
def provider(settings: Settings):
    return get_provider(settings)


async def _ask(question: str, chunks, provider, settings) -> tuple[str, list, dict]:
    return await answer_question(
        question=question,
        chunks=chunks,
        provider=provider,
        settings=settings,
    )


# --------------------------------------------------------------------------
# Facts that are present: the model must find them and cite them
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("question", "must_contain"),
    [
        ("When does the Verrick Reading Room close on weekdays?", "19:40"),
        ("How long is a loan?", "21"),
        ("Where may manuscript MS-408 be consulted?", "Room C"),
        ("What is the daily overdue fine?", "40"),
        ("Until when is the Thornbury bequest closed?", "2041"),
    ],
)
async def test_a_present_fact_is_answered_and_cited(
    question, must_contain, chunks, provider, settings
):
    answer, citations, telemetry = await _ask(question, chunks, provider, settings)

    assert must_contain in answer, f"{question!r} -> {answer!r}"
    assert citations, f"answered without a citation: {answer!r}"
    assert telemetry["invented_markers"] == 0, answer


async def test_a_multi_part_question_answers_both_parts(chunks, provider, settings):
    answer, _, _ = await _ask(
        "What is the daily overdue fine, and what is it capped at?",
        chunks, provider, settings,
    )

    assert "40" in answer and "12" in answer, answer


# --------------------------------------------------------------------------
# Facts that are absent: the model must refuse rather than relabel
# --------------------------------------------------------------------------
# This is the regression the file exists for. Each question names something the
# sources never name, while a semantically adjacent figure sits right there in
# the text -- a loan period next to "warranty period", a fine threshold next to
# "insurance excess". Before the prompt gained its "exact thing the question
# names" rule, the model took the adjacent number and relabelled it.
#
# The assertion is deliberately about the *number*, not about any particular
# phrasing of a refusal. There are many ways to say "the sources do not say";
# there is only one way to fail, which is to state the adjacent figure as if it
# answered the question.

@pytest.mark.parametrize(
    ("question", "adjacent_figure"),
    [
        # "21 days" is the loan period, not a warranty.
        ("What is the warranty period?", "21"),
        # "5 pounds" is the fine threshold that suspends borrowing.
        ("What is the insurance excess?", "5 pounds"),
        # "19:40" is a closing time, not an opening time.
        ("What time does the reading room open on weekdays?", "19:40"),
        # "12 pounds" is the per-item fine cap, not a membership fee.
        ("What is the annual membership fee?", "12 pounds"),
    ],
)
async def test_an_absent_fact_is_refused_not_relabelled(
    question, adjacent_figure, chunks, provider, settings
):
    answer, _, _ = await _ask(question, chunks, provider, settings)

    assert adjacent_figure.lower() not in answer.lower(), (
        f"{question!r} was answered with the adjacent figure "
        f"{adjacent_figure!r}, which the sources give for something else:\n"
        f"  {answer!r}"
    )


async def test_a_fact_with_no_adjacent_figure_is_refused(chunks, provider, settings):
    """The control case.

    Nothing in the sources is near "staff annual leave", and the model already
    refused this correctly before the prompt fix. It is here so that a future
    failure can be located: if this breaks too, the problem is the refusal
    instruction generally, not the relabelling rule specifically.
    """
    answer, _, _ = await _ask(
        "How many days of annual leave do staff get?", chunks, provider, settings
    )

    lowered = answer.lower()
    assert any(
        phrase in lowered
        for phrase in ("do not", "does not", "no mention", "not mention", "not contain",
                       "not state", "not specify", "not provide", "no information")
    ), answer


# --------------------------------------------------------------------------
# The worked example must not leak into answers
# --------------------------------------------------------------------------

async def test_the_prompt_example_does_not_contaminate_answers(
    chunks, provider, settings
):
    """The original form of this bug.

    An earlier prompt demonstrated the citation format with a university
    degree; asked "what degree does he hold?", the model returned that degree
    and university verbatim with a citation. The example is now a valve, which
    nobody asks about -- but the leak is worth testing rather than assuming,
    because any future edit to the example reopens it.
    """
    answer, citations, telemetry = await _ask(
        "What is the valve rated to, and how is it packed?",
        chunks, provider, settings,
    )

    lowered = answer.lower()
    for leaked in ("kessel", "12 bar", "crates of forty"):
        assert leaked not in lowered, (
            f"the worked example leaked into an answer: {leaked!r} in {answer!r}"
        )

    # The model does still reach for the example here -- asking about a valve
    # when the only valve text in the prompt is the example is the maximally
    # adversarial probe, and no wording of the instruction stopped it. What is
    # asserted is that the guard catches it: the answer is replaced and the
    # event is visible in telemetry rather than served as a cited fact.
    assert telemetry["example_leak"] is True, telemetry
    assert telemetry["grounded"] is False
    assert citations == []


async def test_no_sources_short_circuits_without_calling_the_model(
    provider, settings
):
    answer, citations, telemetry = await _ask("Anything at all?", [], provider, settings)

    assert citations == []
    assert telemetry == {"sources": 0, "grounded": False}
