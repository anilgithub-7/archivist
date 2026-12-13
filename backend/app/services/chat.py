"""Grounded question answering with verifiable citations.

The contract with the model is deliberately narrow: it sees numbered sources
and must answer only from them, marking each claim with the source number it
came from. Anything it cannot support, it declines.

Two things make the citations trustworthy rather than decorative:

  1. The numbers in the prompt map to real chunk ids held server-side, so a
     rendered citation always resolves to a passage the user can open.
  2. Numbers the model invents -- a [7] when six sources were supplied -- are
     discarded during parsing. A fabricated citation is worse than none,
     because it looks checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.base import ChatTurn, LLMProvider
from app.retrieval.base import ScoredChunk

log = get_logger("chat")

CITATION = re.compile(r"\[(\d{1,2})\]")

#: A small local model needs the citation format demonstrated, not merely
#: described. The one-shot example below exists because a 3B model given only
#: the rule "mark every claim with [n]" produced correct answers with zero
#: brackets -- see docs/RETRIEVAL.md for the before/after.
SYSTEM_PROMPT = """\
You answer questions using only the numbered sources provided.

CITATION FORMAT IS MANDATORY. Every sentence that states a fact must end with
the source number in square brackets. An answer containing no brackets is
wrong, however correct its content.

Worked example, for format only. The subject matter below is deliberately
unrelated to anything you will be asked -- copy its SHAPE, never its content.
Given a source numbered [1] reading "The Kessel-9 valve is rated to 12 bar and
ships in crates of forty." and the question "What is the valve rated to, and
how is it packed?", the entire correct output is exactly this one line:

The Kessel-9 valve is rated to 12 bar [1], and it ships in crates of forty [1].

Rules:
- Use only the sources. Never add outside knowledge.
- End every factual sentence with [n] naming the source it came from.
- Answer every part of the question. If it asks for dates, give the dates.
- Quote names, numbers and dates exactly as the source writes them.
- If the sources lack the answer, say what is missing. Do not guess.
- Answer only about the exact thing the question names. If the sources never
  name that thing, say so plainly -- even when they state a similar-looking
  figure for something else. A value the sources give for one thing is never an
  answer about a different thing. Relabelling a real figure to fit the question
  is the worst error you can make, because the citation makes it look verified.
- Output the answer prose and nothing else. Never write the words "Sources:",
  "Question:" or "Answer:", and never repeat the source list back.
- Be concise. Do not restate the question or narrate your process.
- Nothing from the worked example above is a fact about these sources. Never
  reuse its names, numbers or subject matter in an answer.
"""

# The "exact thing the question names" rule exists because of a measured
# failure distinct from example contamination. Asked for a "warranty period"
# about a document that defines a loan period, qwen2.5:3b answered "the warranty
# period for loans is 21 days [1]" -- a real number from a real source, wearing
# a label the source never used. Asked for an "insurance excess" where the
# source set a fine threshold, it did the same. Asked about staff annual leave,
# with no adjacent figure to grab, it refused correctly. So the trigger is a
# semantically near value, not an absent answer: the model would rather relabel
# than refuse. See docs/RETRIEVAL.md.

# The worked example's subject matter is chosen to be inert. An earlier version
# used a university degree, and a 3B model asked "what degree does he hold?"
# answered with the example's degree and university verbatim, citing a source
# that said nothing of the kind -- a confident, cited fabrication. A few-shot
# example teaches content as readily as it teaches format, so its content must
# be something nobody would ever ask about.

#: Scaffolding a small model sometimes copies out of the prompt. Stripped
#: defensively: the instruction above usually suffices, but a 3B model imitating
#: the surrounding format is a failure mode worth guarding rather than trusting.
_ANSWER_LABEL = re.compile(r"(?im)^[ \t]*answer[ \t]*:[ \t]*")
# MULTILINE matters: without it `^` only matches at position 0, so an echoed
# "Question:" line preceded by anything at all goes undetected and the block
# is left in the reply. `.match()` against a single line is unaffected.
_SCAFFOLD_LINE = re.compile(r"(?im)^[ \t]*(?:sources?|question)[ \t]*:")
_SOURCE_LINE = re.compile(r"^[ \t]*\[\d{1,2}\]")


def strip_prompt_leakage(answer: str) -> str:
    """Remove echoed prompt scaffolding from a reply.

    Two shapes seen in practice:
      1. the whole block is replayed, ending in "Answer: <real answer>";
      2. only a "Sources:" header and the numbered list are prepended.

    The "Answer:" split is applied only when what precedes it actually looks
    like scaffolding, so a legitimate answer that happens to contain the word
    is never truncated.
    """
    cleaned = answer.strip()

    labels = list(_ANSWER_LABEL.finditer(cleaned))
    if labels:
        head = cleaned[: labels[-1].start()]
        looks_echoed = bool(
            _SCAFFOLD_LINE.search(head) or _SOURCE_LINE.search(head) or not head.strip()
        )
        if looks_echoed:
            tail = cleaned[labels[-1].end() :].strip()
            if tail:
                return tail

    lines = cleaned.splitlines()
    while lines and _SCAFFOLD_LINE.match(lines[0]):
        lines.pop(0)
        while lines and _SOURCE_LINE.match(lines[0]):
            lines.pop(0)
    stripped = "\n".join(lines).strip()
    # Falling back to the original keeps a genuine answer that merely opens
    # with the word "Sources:" intact.
    return stripped or cleaned


NO_CONTEXT_REPLY = (
    "I have nothing to answer from. This notebook has no indexed passages that "
    "match your question - either no documents have finished processing, or the "
    "question is about something they do not cover."
)

OFF_SOURCE_REPLY = (
    "These sources do not cover that. I started to answer from the citation "
    "example built into my instructions rather than from your documents, which "
    "would have been a fabrication, so I stopped."
)

#: Distinctive vocabulary of the worked example in SYSTEM_PROMPT. Asked about
#: the example's own subject matter, a 3B model answers from it: the example is
#: the only text in the entire prompt that mentions a valve, so a question about
#: valves retrieves it. Rewording the instruction does not help -- measured, not
#: assumed, see docs/RETRIEVAL.md. The leak is detected instead.
EXAMPLE_TOKENS = ("kessel", "12 bar", "crates of forty")


@dataclass
class Citation:
    """One source the answer actually referenced."""

    marker: int
    chunk_id: str
    document_id: str
    document_name: str
    page_from: int
    page_to: int
    snippet: str
    score: float
    retrievers: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "marker": self.marker,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_from": self.page_from,
            "page_to": self.page_to,
            "snippet": self.snippet,
            "score": round(self.score, 6),
            "retrievers": self.retrievers,
        }


def build_context(chunks: list[ScoredChunk], *, max_chars: int = 1800) -> str:
    """Render retrieved passages as numbered sources.

    Each source carries its filename and page range, which lets the model cite
    naturally ("the resume lists ... [2]") and gives the reader something
    checkable even before clicking through.
    """
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        pages = (
            f"p.{chunk.page_from}"
            if chunk.page_from == chunk.page_to
            else f"pp.{chunk.page_from}-{chunk.page_to}"
        )
        body = chunk.text.strip()
        if len(body) > max_chars:
            body = body[:max_chars].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[{i}] {chunk.document_name} ({pages})\n{body}")
    return "\n\n".join(blocks)


def build_turns(
    question: str,
    chunks: list[ScoredChunk],
    history: list[ChatTurn] | None = None,
    *,
    max_history: int = 6,
) -> list[ChatTurn]:
    turns: list[ChatTurn] = [ChatTurn("system", SYSTEM_PROMPT)]
    if history:
        # Keep the tail only: older turns add tokens without improving grounding,
        # and on a 3B local model the context budget is the binding constraint.
        turns.extend(history[-max_history:])
    turns.append(
        ChatTurn(
            "user",
            f"Sources:\n\n{build_context(chunks)}\n\n"
            f"Question: {question}",
        )
    )
    return turns


def extract_citations(answer: str, chunks: list[ScoredChunk]) -> list[Citation]:
    """Map the markers the model actually used back to real chunks.

    Out-of-range markers are dropped: the model occasionally cites a source
    number that was never supplied, and surfacing that would be a fabricated
    reference.
    """
    used: list[int] = []
    for match in CITATION.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in used:
            used.append(n)

    citations: list[Citation] = []
    for marker in used:
        chunk = chunks[marker - 1]
        snippet = " ".join(chunk.text.split())
        citations.append(
            Citation(
                marker=marker,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                page_from=chunk.page_from,
                page_to=chunk.page_to,
                snippet=snippet[:320] + (" ..." if len(snippet) > 320 else ""),
                score=chunk.score,
                retrievers=chunk.contributions,
            )
        )
    return citations


def rests_on_the_example(answer: str, chunks: list[ScoredChunk]) -> bool:
    """Whether the answer came from the prompt's worked example, not the sources.

    Fires only for a token that is in the answer and in none of the supplied
    sources. That asymmetry is what makes it safe: a notebook that genuinely
    discusses the Kessel-9 valve puts the token in the sources too, and the
    check stays silent rather than refusing a legitimate answer.
    """
    lowered = answer.lower()
    found = [t for t in EXAMPLE_TOKENS if t in lowered]

    if not found:
        return False

    corpus = " ".join(c.text for c in chunks).lower()
    return any(t not in corpus for t in found)


def count_invented_markers(answer: str, n_sources: int) -> int:
    """How many citations pointed at sources that were never supplied.

    Logged per answer: a rising rate means the prompt is losing its grip on the
    model, which is exactly the kind of regression that otherwise goes unnoticed.
    """
    return sum(
        1 for m in CITATION.finditer(answer)
        if not (1 <= int(m.group(1)) <= n_sources)
    )


async def answer_question(
    *,
    question: str,
    chunks: list[ScoredChunk],
    provider: LLMProvider,
    settings: Settings,
    history: list[ChatTurn] | None = None,
) -> tuple[str, list[Citation], dict]:
    """Returns (answer, citations, telemetry)."""
    if not chunks:
        return NO_CONTEXT_REPLY, [], {"sources": 0, "grounded": False}

    turns = build_turns(question, chunks, history)
    raw = (await provider.chat(turns, temperature=0.2)).strip()
    answer = strip_prompt_leakage(raw)
    leaked = answer != raw

    if rests_on_the_example(answer, chunks):
        log.warning(
            "answer_rested_on_prompt_example",
            question=question[:120],
            answer=answer[:160],
        )
        return OFF_SOURCE_REPLY, [], {
            "sources": len(chunks),
            "cited": 0,
            "invented_markers": 0,
            "grounded": False,
            "prompt_leaked": leaked,
            "example_leak": True,
            "model": settings.chat_model,
            "context_chars": sum(len(c.text) for c in chunks),
        }

    citations = extract_citations(answer, chunks)
    invented = count_invented_markers(answer, len(chunks))

    telemetry = {
        "sources": len(chunks),
        "cited": len(citations),
        "invented_markers": invented,
        # An answer with no citation at all is not necessarily wrong, but it is
        # not verifiable -- worth flagging to the user and to metrics.
        "grounded": bool(citations),
        "prompt_leaked": leaked,
        "example_leak": False,
        "model": settings.chat_model,
        "context_chars": sum(len(c.text) for c in chunks),
    }
    return answer, citations, telemetry
