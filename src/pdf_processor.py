"""PDF text extraction and cleaning (Role 2).

Turns the bytes of a lecture PDF into clean, structured text that
``src/text_chunker.py`` can split into ``LectureChunk`` objects.

What it does
------------
* Reads every page with PyMuPDF, line by line, keeping each line's font size
  and boldness (the chunker uses these to find headings and topics).
* Groups lines into *blocks* (roughly paragraphs or bullets).
* Repairs text: Unicode normalisation (ligatures), soft hyphens, words split
  across lines ("recur-\\nsion" -> "recursion"), runs of whitespace.
* Removes boilerplate: page numbers and headers/footers that repeat on many
  pages (e.g. a course name printed on every slide).
* Reports problems with a ``PDFProcessingError`` carrying a short ``reason``
  code, so the UI can show a helpful message instead of crashing.

Known limits (worth stating in the report)
------------------------------------------
* Scanned or image-only PDFs have no text layer. There is no OCR here, so
  they raise ``PDFProcessingError(reason="no_text")``.
* Tables are flattened to text, and multi-column pages are read in the
  order the PDF stores them, which is not always the visual order.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

import pymupdf

__all__ = [
    "Block",
    "Page",
    "PDFProcessingError",
    "ProcessedPDF",
    "extract_pdf",
    "is_heading",
    "is_topic_metadata",
    "numbered_heading",
]

# MuPDF documents are not thread-safe, and Streamlit runs sessions in threads.
_pdf_access = Lock()

_MARGIN_FRACTION = 0.12  # top/bottom share of the page where headers/footers live
_BOILERPLATE_SHARE = 0.4  # a small margin line on >= 40 % of pages (and >= 3) is boilerplate
_LARGE_SHARE = 0.8  # heading-sized margin text must be on >= 80 % of pages
_PAGE_NUMBER = re.compile(
    r"^(?:page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?(?:\s*(?:/|of)\s*\d{1,4})?$", re.IGNORECASE
)
_BULLET = re.compile(r"^(?:[•●◦▪▫■□‣·–—*-]\s|\(?\d{1,2}[.)]\s|\(?[a-zA-Z][.)]\s)")
_ENUMERATOR = re.compile(r"(?:\(\d{1,3}\)|\d{1,3}[.)])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class PDFProcessingError(ValueError):
    """A PDF could not be turned into text. ``reason`` is a stable code:

    ``empty``, ``not_pdf``, ``locked``, ``corrupt`` or ``no_text``.
    The message is written for the student and says how to recover.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Block:
    """A paragraph, bullet or heading: consecutive lines of the same style."""

    text: str
    size: float  # font size in points (largest span on the first line)
    bold: bool
    lines: int
    y0: float
    y1: float
    line_texts: tuple[str, ...] = ()  # the block's lines before they were joined
    x0: float = 0.0
    x1: float = 0.0


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    height: float
    blocks: tuple[Block, ...]  # cleaned, boilerplate removed, in reading order


@dataclass(frozen=True)
class ProcessedPDF:
    filename: str
    title: str  # Display title from meaningful metadata, the cover or the file name.
    page_count: int
    pages: tuple[Page, ...]  # every page, including ones without text
    bookmarks: dict[int, tuple[str, ...]]  # page number -> outline labels
    body_size: float  # typical body-text font size
    removed_boilerplate: tuple[str, ...]  # example texts that were dropped
    sha256: str  # hash of the file bytes

    @property
    def text_pages(self) -> int:
        """Number of pages that kept any text."""
        return sum(1 for page in self.pages if page.blocks)


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\xad", "")
    text = _CONTROL.sub(" ", text)
    return " ".join(text.split())


def _join_lines(lines: list[str] | tuple[str, ...]) -> str:
    """Join the lines of one paragraph, repairing words hyphenated at line ends."""
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line  # "recur-" + "sion" -> "recursion"
        else:
            out = f"{out} {line}"
    return out


def _normalise_key(text: str) -> str:
    """Key used to spot text repeated on many pages ("Page 3" == "Page 7")."""
    return re.sub(r"\d+", "#", text.casefold()).strip()


# --------------------------------------------------------------------------- #
# Reading one page
# --------------------------------------------------------------------------- #
@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    y0: float
    y1: float
    block_no: int
    x0: float = 0.0
    x1: float = 0.0


def _read_lines(page: pymupdf.Page, sort: bool) -> list[_Line]:
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT, sort=sort)
    lines: list[_Line] = []
    for block_no, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text, 1 = image
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            text = _clean_text("".join(s["text"] for s in spans))
            if not text:
                continue
            total = sum(len(s["text"]) for s in spans)
            bold_chars = sum(
                len(s["text"])
                for s in spans
                if s.get("flags", 0) & 16 or "bold" in s.get("font", "").casefold()
            )
            x0, y0, x1, y1 = line["bbox"]
            lines.append(
                _Line(
                    text=text,
                    size=round(max(s["size"] for s in spans), 1),
                    bold=bold_chars * 2 >= total,
                    y0=y0,
                    y1=y1,
                    block_no=block_no,
                    x0=x0,
                    x1=x1,
                )
            )
    return lines


# Names that PowerPoint / LibreOffice give to slides that have no title: not real topics.
_PAGE_WORD = r"(?:slide|page|folie|diapositiva|slayt|sayfa)"
_SLIDE_NUMBER = re.compile(_PAGE_WORD + r"\s*\d+(?:\s*(?:/|of)\s*\d+)?\s*[:.\-]?", re.I)
_PLACEHOLDER_LABEL = re.compile(
    _SLIDE_NUMBER.pattern + "|" + _PAGE_WORD + r"|untitled\b.*|(?:microsoft\s+)?powerpoint presentation", re.I,
)
_COVER_LABEL = re.compile(r"covers?|cover slide|title slide", re.I)
_SLIDE_PREFIX = re.compile(r"^slide\s+\d+\s*[:\u2013\u2014-]\s*", re.I)
_EXPORT_PREFIX = re.compile(r"^(?:microsoft\s+)?powerpoint\s*[-\u2013\u2014:]\s*", re.I)
_GENERIC_EXPORT_NAME = re.compile(r"(?:presentation|lec(?:ture)?|slides?)\s*\d*", re.I)
_BARE_NUMBER = re.compile(r"(?:page\s+)?\d{1,4}(?:\s*/\s*\d{1,4})?", re.IGNORECASE)


def _column_gaps(row: list[_Line]) -> list[tuple[float, float]]:
    ordered = sorted(row, key=lambda line: line.x0)
    return [(left.x1, right.x0) for left, right in zip(ordered, ordered[1:])]


def _drop_number_rows(lines: list[_Line], height: float) -> list[_Line]:
    """Keep numeric table cells in content order while filtering slide numbers and badges."""
    labels = [line for line in lines if not _BARE_NUMBER.fullmatch(line.text)]

    def row_at(line: _Line) -> list[_Line]:
        return [other for other in lines if other.y0 < line.y1 and line.y0 < other.y1]

    def keep(line: _Line) -> bool:
        if not _BARE_NUMBER.fullmatch(line.text):
            return True
        row = row_at(line)
        if any(not _BARE_NUMBER.fullmatch(cell.text) for cell in row):
            return True
        if len(row) < 2 or _in_margin(line, height):
            return False
        above = (label for label in labels if label.y1 <= line.y0 + 1)
        nearest = max(above, key=lambda label: label.y1, default=None)
        if nearest is None:
            return False
        # Right-aligned numbers can share columns with left-aligned headers
        # even when their text boxes never touch. Match the gaps in order.
        header_gaps = iter(_column_gaps(row_at(nearest)))
        for left, right in _column_gaps(row):
            if not any(max(left, start) < min(right, end) for start, end in header_gaps):
                return False
        return True

    return [line for line in lines if keep(line)]


def _label_key(text: str) -> str:
    return " ".join(text.casefold().split())


def numbered_heading(text: str) -> tuple[str, str] | None:
    """Split a numbered label from any body after its colon, retaining the source wording."""
    marker = _ENUMERATOR.match(text)
    if not marker:
        return None
    label, _, rest = text[marker.end():].strip().partition(":")
    if (not label or not label[0].isalpha() or len(label) > 80 or len(label.split()) > 12
            or re.search(r"[.!?;]\s|[.,;!]$", label) or is_topic_metadata(label)):
        return None
    return label.strip(), rest.strip()


def _soft_wrap(previous: _Line, line: _Line) -> bool:
    """A nearby line continuing unfinished prose, even across text boxes or font weights."""
    return (
        abs(line.size - previous.size) <= 0.5
        and line.y0 >= previous.y0 + 0.5 * previous.size
        and line.y0 - previous.y1 <= 0.75 * previous.size
        and abs(line.x0 - previous.x0) <= 2 * previous.size
        and previous.x0 < line.x1 and line.x0 < previous.x1
        and not previous.text.endswith((".", "!", "?", ":", ";"))
        and not _BULLET.match(line.text)
        and (line.text[:1].islower() or previous.text.endswith((",", "-")) and line.text[:1].isalpha())
    )


def _group_lines(lines: list[_Line], standalone: frozenset[str] = frozenset()) -> list[Block]:
    """Group lines into blocks: a new block starts when the style, the layout
    block or the vertical spacing changes, or when a bullet begins.

    A line whose text is in ``standalone`` (the page's bookmark labels, as
    ``_label_key`` strings) always forms a block of its own, so a heading that
    has the same style as the body text is still separated from it."""
    blocks: list[Block] = []
    group: list[_Line] = []

    def flush() -> None:
        if not group:
            return
        first = group[0]
        blocks.append(
            Block(
                text=_join_lines([ln.text for ln in group]),
                size=first.size,
                bold=first.bold,
                lines=len(group),
                y0=first.y0,
                y1=group[-1].y1,
                line_texts=tuple(ln.text for ln in group),
                x0=min(ln.x0 for ln in group),
                x1=max(ln.x1 for ln in group),
            )
        )
        group.clear()

    for line in lines:
        # A slide number prefix can be drawn as a separate glyph next to its title.
        if len(group) == 1 and _ENUMERATOR.fullmatch(group[0].text):
            marker = group[0]
            if (abs(marker.y0 - line.y0) <= 0.3 * line.size
                    and -1 <= line.x0 - marker.x1 <= 2 * line.size and line.text[:1].isalpha()):
                group.clear()
                line = replace(line, text=f"{marker.text} {line.text}", x0=marker.x0)
        numbered = numbered_heading(line.text) if standalone else None
        if _label_key(line.text) in standalone or (numbered and not numbered[1] and _label_key(numbered[0]) in standalone):
            flush()
            group.append(line)
            flush()
            continue
        if group:
            prev = group[-1]
            new_block = (
                line.block_no != prev.block_no
                or abs(line.size - prev.size) > 0.5
                or line.bold != prev.bold
                or line.y0 - prev.y1 > 0.6 * prev.size
                or bool(_BULLET.match(line.text))
            )
            if new_block and not _soft_wrap(prev, line):
                flush()
        group.append(line)
    flush()
    return blocks


# --------------------------------------------------------------------------- #
# Boilerplate removal
# --------------------------------------------------------------------------- #
def _in_margin(block: Block | _Line, height: float) -> bool:
    return block.y1 <= height * _MARGIN_FRACTION or block.y0 >= height * (1 - _MARGIN_FRACTION)


def _drop_boilerplate(
    pages: list[tuple[float, list[Block]]],
) -> tuple[list[list[Block]], tuple[str, ...]]:
    """Remove page numbers and margin text repeated on many pages.

    Small margin text (a running header or footer) is removed when it repeats
    on 40 % of the pages. Text as large as a heading is a slide title more
    often than a header, so it is removed only if it is on 80 % of the pages.
    """
    count = len(pages)
    body = _body_size(pages)
    seen: Counter[str] = Counter()
    large: set[str] = set()
    for height, blocks in pages:
        margin_blocks = [b for b in blocks if _in_margin(b, height)]
        seen.update({_normalise_key(b.text) for b in margin_blocks})
        large.update(_normalise_key(b.text) for b in margin_blocks if body and b.size >= body * 1.15)
    repeated = {
        key
        for key, n in seen.items()
        if count >= 3 and n >= max(3, math.ceil((_LARGE_SHARE if key in large else _BOILERPLATE_SHARE) * count))
    }

    kept: list[list[Block]] = []
    removed: dict[str, str] = {}
    for height, blocks in pages:
        page_blocks: list[Block] = []
        for block in blocks:
            margin = _in_margin(block, height)
            if margin and _PAGE_NUMBER.match(block.text):
                continue
            key = _normalise_key(block.text)
            if margin and key in repeated:
                removed.setdefault(key, block.text)
                continue
            page_blocks.append(block)
        kept.append(page_blocks)
    return kept, tuple(removed.values())


def _body_size(pages: list[tuple[float, list[Block]]]) -> float:
    """Font size that carries the most characters (the body text size).

    Text in the page margins is ignored (a leftover header or footer is not
    body text) and ties go to the smaller size, so that a heading with as many
    characters as its body text is not mistaken for the body.
    """
    chars: Counter[float] = Counter()
    for height, blocks in pages:
        for block in blocks:
            if not _in_margin(block, height):
                chars[block.size] += len(block.text)
    if not chars:  # only margin text: use all of it
        for _height, blocks in pages:
            for block in blocks:
                chars[block.size] += len(block.text)
    if not chars:
        return 0.0
    return max(chars, key=lambda size: (chars[size], -size))


# --------------------------------------------------------------------------- #
# Headings
# --------------------------------------------------------------------------- #
_MONTHS = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
)
_DAYS = r"mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
# Text that is lecture metadata, not a topic: dates, terms, people, contact details.
_NOT_A_TOPIC = re.compile(
    r"^(?:"
    r"(?:(?:" + _DAYS + r")[,.]?\s+)?\d{1,4}[./\-]\d{1,2}[./\-]\d{1,4}"  # 12.11.2026, 2026-11-12
    r"|(?:(?:" + _DAYS + r")[,.]?\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:" + _MONTHS + r")\.?,?"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?"  # 12 November 2026, Nov 12, 2026, November 2026
    r"|(?:fall|spring|summer|winter|autumn|güz|bahar)\s+(?:semester\s+)?\d{4}(?:\s*[-/]\s*\d{2,4})?"
    r"|\d{4}\s*[-/–]\s*\d{2,4}(?:\s+(?:academic\s+year|fall|spring|semester))?"
    r"|(?:(?:assoc(?:iate)?|asst|assist(?:ant)?)\.?\s+)?(?:prof|dr|doç|öğr|ögr)\b\.?.*"  # Dr. X, Prof. Dr. Y
    r"|(?:presented|prepared|taught|written)\s+by\b.*"
    r"|(?:instructor|lecturer|presenter|speaker|teacher|professor|author|date|course|semester|term|"
    r"department|faculty)\s*:.*"
    r"|.*(?:@|https?://|www\.).*"
    r"|slide\s+\d+(?:\s*(?:/|of)\s*\d+)?"
    r")$",
    re.IGNORECASE,
)


# A full date inside longer text ("Week 3 - 12.11.2026"). Bare years stay: "IEEE 754-2008".
_DATE_INLINE = re.compile(
    r"\(?\b(?:"
    r"(?:(?:" + _DAYS + r")[,.]?\s+)?\d{1,4}[./]\d{1,2}[./]\d{2,4}"
    r"|\d{4}-\d{1,2}-\d{1,2}"
    r"|(?:(?:" + _DAYS + r")[,.]?\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:" + _MONTHS + r")\.?,?"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?,?\s+\d{4}"
    r"|(?:fall|spring|summer|winter|autumn|güz|bahar)\s+(?:semester\s+)?\d{4}(?:\s*[-/]\s*\d{2,4})?"
    r")\b\)?",
    re.IGNORECASE,
)


def strip_dates(text: str) -> str:
    """Remove dates and term names from a title; tidy the separators left behind."""
    cleaned = _DATE_INLINE.sub(" ", text)
    cleaned = re.sub(r"\s*[|,;:\u2013\u2014-]\s*(?=[|,;:\u2013\u2014-]|$)", " ", cleaned)
    cleaned = re.sub(r"^\s*[|,;:\u2013\u2014-]\s*", "", cleaned)
    return " ".join(cleaned.split()) or text


def is_topic_metadata(text: str) -> bool:
    """Recognize page labels, dates, terms, and attribution lines that cannot name a topic."""
    return bool(_PAGE_NUMBER.fullmatch(text) or _PLACEHOLDER_LABEL.fullmatch(text) or _NOT_A_TOPIC.fullmatch(text))


def is_heading(block: Block, body_size: float) -> bool:
    """Is this block a heading, judged by size, boldness and shape?

    A heading is short, does not end like a sentence (full stop, comma, semicolon),
    contains letters, is not a date, term, person or contact line,
    and is either clearly larger than the body text or bold. A compact numbered
    label followed by a colon can introduce the body in the same text box.
    """
    text = block.text.strip()
    numbered = numbered_heading(text)
    if numbered:
        text, _ = numbered
        if ":" in block.text:
            return True
    if block.lines > 3 or not text or len(text) > 100 or len(text.split()) > 14:
        return False
    if not any(ch.isalpha() for ch in text) or is_topic_metadata(text):
        return False
    if text.endswith((".", ",", ";")) or _BULLET.match(text):
        return False
    if body_size <= 0:
        return False
    if block.size >= body_size * 1.15:
        return True
    return block.bold and block.lines == 1 and len(text) <= 70 and block.size >= body_size * 0.98


def _document_title(metadata: str, filename: str, cover: Page, body_size: float, cover_labels: list[str]) -> str:
    fallback = _clean_text(Path(filename).stem.replace("_", " "))
    if not metadata and not _PLACEHOLDER_LABEL.fullmatch(fallback):
        return fallback or "Lecture"
    title = _EXPORT_PREFIX.sub("", metadata)
    exported = title != metadata
    if exported:
        title = re.sub(r"\.pptx?$", "", Path(title.replace("\\", "/")).name, flags=re.I).replace("_", " ")
    if title and not is_topic_metadata(title) and not (exported and _GENERIC_EXPORT_NAME.fullmatch(title)):
        return title
    headings = [b for b in cover.blocks if is_heading(b, body_size)]
    if headings:
        title = max(headings, key=lambda b: (b.size, -b.y0)).text
        numbered = numbered_heading(title)
        return strip_dates(numbered[0] if numbered else title)
    if cover_labels:
        return strip_dates(cover_labels[0])
    return fallback if fallback and not is_topic_metadata(fallback) else "Lecture"


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def extract_pdf(
    source: str | Path | bytes,
    filename: str | None = None,
    *,
    sort_blocks: bool = False,
    on_page: Callable[[int, int], None] | None = None,
) -> ProcessedPDF:
    """Read and clean a lecture PDF.

    ``source`` is a file path or the raw bytes of an upload. ``filename`` is
    used for display and citations (defaults to the path's name). Raises
    ``PDFProcessingError`` for empty, non-PDF, locked, corrupt or text-less
    (scanned) files. When supplied, on_page reports each page as it is read.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise PDFProcessingError("corrupt", f"The file {path.name} could not be opened.") from exc
        filename = filename or path.name
    else:
        data = bytes(source)
    filename = Path((filename or "lecture.pdf").replace("\\", "/")).name or "lecture.pdf"

    if not data:
        raise PDFProcessingError("empty", "This file is empty. Choose a PDF that contains lecture text.")
    if not data.lstrip()[:1024].startswith(b"%PDF"):
        raise PDFProcessingError(
            "not_pdf", "This file could not be read as a PDF. Export a fresh PDF and try again."
        )

    raw_pages: list[tuple[int, float, list[Block]]] = []
    bookmarks: dict[int, list[str]] = {}
    try:
        with _pdf_access, pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise PDFProcessingError("locked", "This PDF is locked. Upload an unlocked copy.")
            page_count = len(document)
            metadata_title = _clean_text((document.metadata or {}).get("title") or "")
            for _level, label, page_number in document.get_toc():
                label = _SLIDE_PREFIX.sub("", _clean_text(label))
                if page_number == 1 and _COVER_LABEL.fullmatch(label):
                    continue
                if page_number > 0 and label and not is_topic_metadata(label):
                    bookmarks.setdefault(page_number, []).append(label)
            for number, page in enumerate(document, start=1):
                standalone = frozenset(_label_key(label) for label in bookmarks.get(number, ()))
                lines = _drop_number_rows(_read_lines(page, sort_blocks), page.rect.height)
                # An image-only slide can still contain an automatic label. It
                # cannot supply quiz evidence. A later heading "Covers" can.
                lines = [line for line in lines if not _SLIDE_NUMBER.fullmatch(line.text)
                         and not (number == 1 and _COVER_LABEL.fullmatch(line.text))]
                blocks = _group_lines(lines, standalone)
                raw_pages.append((number, page.rect.height, blocks))
                if on_page is not None:
                    on_page(number, page_count)
    except PDFProcessingError:
        raise
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as exc:
        raise PDFProcessingError(
            "corrupt", "This PDF could not be read. Export a fresh PDF and upload it again."
        ) from exc

    cleaned, removed = _drop_boilerplate([(height, blocks) for _n, height, blocks in raw_pages])
    pages = tuple(
        Page(number=number, height=height, blocks=tuple(blocks))
        for (number, height, _), blocks in zip(raw_pages, cleaned)
    )
    if not any(page.blocks for page in pages):
        raise PDFProcessingError(
            "no_text",
            "No selectable lecture text was found. For scanned slides, run text recognition "
            "(OCR) and upload the searchable PDF.",
        )
    body_size = _body_size([(p.height, list(p.blocks)) for p in pages])
    title = _document_title(metadata_title, filename, pages[0], body_size, bookmarks.get(1, []))
    return ProcessedPDF(
        filename=filename,
        title=title,
        page_count=page_count,
        pages=pages,
        bookmarks={n: tuple(labels) for n, labels in bookmarks.items()},
        body_size=body_size,
        removed_boilerplate=removed,
        sha256=hashlib.sha256(data).hexdigest(),
    )
