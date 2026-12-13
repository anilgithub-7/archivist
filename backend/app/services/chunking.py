"""Document parsing and chunking.

Chunking is the highest-leverage, least-glamorous decision in a RAG system: the
chunk is the unit of retrieval *and* the unit of citation, so getting it wrong
caps answer quality no matter how good the retriever is.

Strategy here is structure-aware with a hard size bound:
  1. split on blank lines into paragraphs, which is where documents already
     mark their own semantic boundaries;
  2. pack paragraphs into chunks up to CHUNK_TOKENS;
  3. split any single oversized paragraph on sentence boundaries;
  4. carry CHUNK_OVERLAP tokens of tail into the next chunk, so an answer
     spanning a boundary is still retrievable from one side.

Token counting is a word-count approximation, not a real tokeniser. That is a
deliberate trade: a true BPE count would mean shipping a tokeniser per model,
and the ~25% error does not change retrieval quality when the bound is a
soft target. Documented so it is a known approximation, not a hidden one.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

#: Rough chars-per-token for English prose. Used only for size bounds.
CHARS_PER_TOKEN = 4

#: Separator between packed paragraphs inside one chunk.
PARA_SEP = "\n\n"

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{2,}")


@dataclass
class ParsedPage:
    page_number: int
    text: str


@dataclass
class TextChunk:
    ordinal: int
    text: str
    token_count: int
    page_from: int
    page_to: int


class UnsupportedDocument(ValueError):
    """The file type cannot be parsed."""


def estimate_tokens(text: str) -> int:
    """Approximate token count. See the module note on why this is not exact."""
    words = len(text.split())
    chars = len(text) / CHARS_PER_TOKEN
    return max(1, int(max(words * 1.3, chars)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def normalise(text: str) -> str:
    """Tidy extracted text while keeping the document's line structure.

    Line structure is content. A CV, an invoice or a table says what it means
    through its layout, and a run of lines welded into one paragraph loses the
    association between a label and the value under it.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    # Strip spaces sitting before a newline. PDF extraction leaves them on
    # nearly every line, and they defeat any lookbehind applied afterwards --
    # the character before the newline is a space, never the punctuation the
    # rule is trying to test.
    text = re.sub(r" +\n", "\n", text)
    # Join hyphenated line breaks that PDF extraction leaves behind.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Unwrap only a line that is plainly mid-sentence: lowercase or a comma
    # before the break, lowercase after. An earlier version joined every
    # newline that was not preceded by punctuation, which flattened a CV's
    # education block -- "Bachelor's in ...", "04/2022", "Kathford
    # International College" -- into one run, so chunk boundaries landed
    # mid-record and a retrieved chunk could open with a value whose label had
    # been left behind.
    text = re.sub(r"(?<=[a-z,])\n(?=[a-z])", " ", text)
    return _MULTI_NEWLINE.sub("\n\n", text).strip()


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------

def parse_document(path: Path, content_type: str) -> list[ParsedPage]:
    suffix = path.suffix.lower()

    if suffix == ".pdf" or content_type == "application/pdf":
        return _parse_pdf(path)
    if suffix == ".docx" or "wordprocessingml" in content_type:
        return _parse_docx(path)
    if suffix in {".txt", ".md", ".markdown"} or content_type.startswith("text/"):
        return [ParsedPage(1, path.read_text(encoding="utf-8", errors="replace"))]

    raise UnsupportedDocument(
        f"cannot parse '{path.name}' ({content_type}). Supported: PDF, DOCX, TXT, MD."
    )


def _parse_pdf(path: Path) -> list[ParsedPage]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[ParsedPage] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one bad page must not kill ingestion
            text = ""
        pages.append(ParsedPage(i, text))
    return pages


def _parse_docx(path: Path) -> list[ParsedPage]:
    import docx

    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # DOCX has no reliable page concept without rendering; treat it as one page.
    return [ParsedPage(1, "\n\n".join(parts))]


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------

def chunk_pages(
    pages: list[ParsedPage], *, chunk_tokens: int = 512, overlap_tokens: int = 64
) -> list[TextChunk]:
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    # Keep each paragraph tied to the page it came from, for citations.
    units: list[tuple[str, int]] = []
    for page in pages:
        text = normalise(page.text)
        if not text:
            continue
        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if estimate_tokens(para) <= chunk_tokens:
                units.append((para, page.page_number))
            else:
                # Leave room for the overlap tail. Without this, split pieces
                # fill the budget exactly, the carried tail never fits beside
                # the next one, and the packing loop drops it -- overlap
                # silently becomes zero for exactly the long unbroken prose
                # that needs it most.
                for piece in _split_oversized(
                    para, chunk_tokens, overlap_tokens=overlap_tokens
                ):
                    units.append((piece, page.page_number))

    chunks: list[TextChunk] = []
    # Each buffered entry keeps its own page number, so page_from/page_to are
    # derived from what is actually in the chunk rather than tracked by hand --
    # the carried-over overlap tail included. Citations depend on this being
    # right, so it should not rely on bookkeeping that a later edit can desync.
    buffer: list[tuple[str, int]] = []

    def body_of(entries: list[tuple[str, int]]) -> str:
        return PARA_SEP.join(text for text, _ in entries).strip()

    def fits(entries: list[tuple[str, int]]) -> bool:
        # Measure the joined text, never the sum of per-unit estimates:
        # estimate_tokens is a max() of a word- and a char-based figure, so it
        # is non-additive and summing it lets chunks drift over budget.
        return estimate_tokens(body_of(entries)) <= chunk_tokens

    def emit() -> None:
        nonlocal buffer
        body = body_of(buffer)
        if not body:
            buffer = []
            return
        pages_in = [page for _, page in buffer]
        chunks.append(
            TextChunk(
                ordinal=len(chunks),
                text=body,
                token_count=estimate_tokens(body),
                page_from=min(pages_in),
                page_to=max(pages_in),
            )
        )
        # Carry a tail forward so a fact straddling the boundary stays
        # findable from either side.
        buffer = _overlap_tail(buffer, overlap_tokens) if overlap_tokens else []

    for text, page_no in units:
        if buffer and not fits([*buffer, (text, page_no)]):
            emit()
            # If the carried tail cannot sit alongside this unit either, drop
            # the tail rather than let the chunk exceed its budget.
            if buffer and not fits([*buffer, (text, page_no)]):
                buffer = []
        buffer.append((text, page_no))

    emit()
    # emit() leaves only an overlap tail behind; discarding it is correct.
    return chunks


def _overlap_tail(
    entries: list[tuple[str, int]], overlap_tokens: int
) -> list[tuple[str, int]]:
    """The tail of a finished chunk, to be carried into the next one.

    Whole units wherever possible, not a slice of the joined text. A unit is a
    paragraph: the smallest span that still means something on its own. Slicing
    the joined text by word count cuts wherever the budget happens to land, and
    a chunk that opens mid-record has lost the words that gave the record its
    sense.

    Measured on a real CV: the education entry reads "Bachelor's in Electronics
    And Communication Engineering, 04/2022, Kathford ...". A word-level tail
    began at "Electronics And Communication Engineering", stranding "Bachelor's
    in" in the previous chunk. Retrieval returned the tail-led copy, so the only
    qualification word the model could see was "High School Diploma:" further
    down -- and that is what it answered with.

    Falls back to a word-level slice only when no whole unit fits the overlap
    budget, which is better than carrying nothing.
    """
    if not entries:
        return []

    # Never carry the entire chunk forward: the next chunk would repeat it
    # wholesale, and a chunk whose every unit is carried makes no progress.
    carried: list[tuple[str, int]] = []
    for entry in reversed(entries[1:] if len(entries) > 1 else []):
        candidate = [entry, *carried]
        joined = PARA_SEP.join(text for text, _ in candidate).strip()
        if estimate_tokens(joined) > overlap_tokens:
            break
        carried = candidate

    if carried:
        return carried

    # No whole unit fits. Slice the last one, which at least keeps the words
    # nearest the boundary reachable from both sides.
    last_text, last_page = entries[-1]
    tail = _tail_tokens(last_text, overlap_tokens)
    return [(tail, last_page)] if tail else []


def _looks_like_heading(line: str) -> bool:
    """A short, fully upper-case line, as sections are written in CVs and forms.

    Deliberately narrow. A heuristic that fires too readily would fragment
    ordinary prose, and the cost of missing one is only the old behaviour.
    """
    words = line.split()
    if not (1 <= len(words) <= 6):
        return False
    if not any(c.isalpha() for c in line):
        return False
    return line == line.upper() and not line.endswith((".", "!", "?", ","))


def _heading_cut(lines: list[str], budget: int) -> int | None:
    """Where to break `lines` so a heading starts the next piece, or None.

    Only worth doing if enough content stays behind -- cutting at a heading two
    lines in would leave a stub and push nearly a full budget's worth forward,
    which costs more than the tidier boundary is worth.
    """
    for i in range(len(lines) - 1, 0, -1):
        if not _looks_like_heading(lines[i]):
            continue
        kept = estimate_tokens("\n".join(lines[:i]))
        deferred = estimate_tokens("\n".join(lines[i:]))
        if kept >= budget // 2 and deferred <= budget:
            return i
    return None


def _split_oversized(
    paragraph: str, chunk_tokens: int, *, overlap_tokens: int = 0
) -> list[str]:
    """Break a too-large paragraph into pieces that each fit the budget.

    Lines first. A line break is the strongest boundary a document gives after
    a blank line, and in a CV, an invoice or a table it is the only one -- the
    records carry no sentence punctuation at all. Cutting elsewhere leaves a
    piece opening on a value whose label stayed behind.

    A line too large on its own then falls to sentences, words and finally raw
    characters; see `_split_long_line`.

    `overlap_tokens` is reserved headroom, not a budget increase: pieces are
    cut to `chunk_tokens - overlap_tokens` so a carried tail can still sit
    beside one without breaching `chunk_tokens`.
    """
    budget = max(1, chunk_tokens - overlap_tokens)
    out: list[str] = []
    current: list[str] = []

    for raw_line in paragraph.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        # Measure the joined candidate, never a running sum of per-line
        # estimates: estimate_tokens is a max() of a word- and a char-based
        # figure, so it is non-additive and summing it drifts over budget.
        if current and estimate_tokens("\n".join([*current, line])) > budget:
            # Prefer to break before a heading rather than wherever the budget
            # happens to run out, so a section stays whole.
            cut = _heading_cut(current, budget)
            if cut is None:
                out.append("\n".join(current))
                current = []
            else:
                out.append("\n".join(current[:cut]))
                current = current[cut:]

        if estimate_tokens(line) > budget:
            if current:
                out.append("\n".join(current))
                current = []
            out.extend(_split_long_line(line, budget))
            continue

        current.append(line)

    if current:
        out.append("\n".join(current))
    return [piece.strip() for piece in out if piece.strip()]


def _split_long_line(line: str, budget: int) -> list[str]:
    """One line that exceeds the budget: sentences, then words, then characters."""
    out: list[str] = []
    current: list[str] = []

    for sentence in _SENTENCE.split(line):
        sentence = sentence.strip()
        if not sentence:
            continue

        if current and estimate_tokens(" ".join([*current, sentence])) > budget:
            out.append(" ".join(current))
            current = []

        if estimate_tokens(sentence) > budget:
            # A single sentence longer than the budget: hard-wrap on words,
            # trimming each window until it genuinely fits.
            words = sentence.split()
            start = 0
            while start < len(words):
                take = min(len(words) - start, max(1, int(budget / 1.3)))
                while take > 1 and estimate_tokens(
                    " ".join(words[start : start + take])
                ) > budget:
                    take -= 1
                window = " ".join(words[start : start + take])
                # take == 1 and still over budget means one unbreakable run of
                # characters. Cut it on character count instead of emitting it
                # whole; a 20k-character chunk would overflow the embedding
                # model and swamp the prompt.
                if estimate_tokens(window) > budget:
                    out.extend(_split_on_characters(window, budget))
                else:
                    out.append(window)
                start += take
            continue

        current.append(sentence)

    if current:
        out.append(" ".join(current))
    return [piece.strip() for piece in out if piece.strip()]


def _split_on_characters(text: str, budget: int) -> list[str]:
    """Last resort for text with no whitespace to break on."""
    width = max(1, budget * CHARS_PER_TOKEN)
    pieces = [text[i : i + width] for i in range(0, len(text), width)]
    # CHARS_PER_TOKEN is an approximation, so verify rather than trust it.
    while pieces and any(estimate_tokens(p) > budget for p in pieces) and width > 1:
        width = max(1, width // 2)
        pieces = [text[i : i + width] for i in range(0, len(text), width)]
    return pieces


def _tail_tokens(text: str, overlap_tokens: int) -> str:
    """The last ~overlap_tokens worth of `text`, cut at a boundary if there is one.

    Whole trailing lines wherever they fit, because a chunk that opens halfway
    through a record has lost the label that record hung on. Falls back to a
    word-level slice, trimmed against `estimate_tokens` rather than an assumed
    words-per-token ratio: long words make a fixed word count overshoot, which
    was pushing finished chunks past `chunk_tokens`.
    """
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) > 1:
        carried: list[str] = []
        # Never the whole text: the next chunk would repeat it wholesale.
        for line in reversed(lines[1:]):
            candidate = [line, *carried]
            if estimate_tokens("\n".join(candidate)) > overlap_tokens:
                break
            carried = candidate
        if carried:
            # Start the tail at a section heading when one falls inside it.
            # Otherwise the carried copy opens partway through a record and
            # competes with the complete copy in the previous chunk -- and it
            # tends to win, being shorter and denser in the query's terms.
            # Measured: a chunk opening at "04/2022 / Kathford International
            # College" outranked the chunk holding "Bachelor's in Electronics
            # And Communication Engineering, 04/2022, Kathford ...", so the
            # model never saw the qualification.
            for i, line in enumerate(carried):
                if _looks_like_heading(line):
                    return "\n".join(carried[i:])
            return "\n".join(carried)

    words = text.split()
    if not words:
        return ""
    take = min(len(words), max(1, int(overlap_tokens / 1.3)))
    while take > 1 and estimate_tokens(" ".join(words[-take:])) > overlap_tokens:
        take -= 1
    return " ".join(words[-take:]) if take < len(words) else ""
