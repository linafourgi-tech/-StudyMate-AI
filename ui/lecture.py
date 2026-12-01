"""Convert an uploaded PDF to the team's LectureChunk contract."""

from __future__ import annotations

import hashlib
import re
import textwrap
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pymupdf

from src.prompts import DEFAULT_MAX_CONTEXT_CHARS, build_lecture_context, chunks_for_topics
from src.schemas import LectureChunk

_pdf_access = Lock()
_page_number = re.compile(r"(?:page\s+)?\d+(?:\s*/\s*\d+)?", re.I)
_sentence_end = re.compile(r"(?<=[.!?])\s+")
_list_marker = re.compile(r"\(?(?:\d{1,3}|[A-Za-z])[.)]")
_item_start = re.compile(r"\(?(?:\d{1,3}|[A-Za-z])[.)]\s")
_PAGE_MARGIN = 0.08  # top and bottom share of the page that holds running headers and footers
_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE
_PASSAGE_CHARS = 1100


class LectureInputError(ValueError):
    """A PDF problem with a student-facing recovery instruction."""


@dataclass(frozen=True)
class Lecture:
    lecture_id: str
    filename: str
    title: str
    pages: int
    text_pages: int
    chunks: tuple[LectureChunk, ...]


def _clean_line(line: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", line).replace("\xad", "").split())


def _page_sections(
    lines: list[str], bookmarks: list[str], section: str, fallback: str,
) -> tuple[list[tuple[str, str]], str]:
    labels = {label.casefold(): label for label in bookmarks}
    if bookmarks and not any(line.casefold() in labels for line in lines):
        section = bookmarks[0]  # Some PDFs use outline labels absent from the page text.
    first = lines[0] if lines else ""
    heading = first if len(first) <= 80 and not first.endswith((".", "?", "!")) else ""
    topic = section or heading or fallback
    parts: list[tuple[str, str]] = []
    paragraph: list[str] = []
    for line in lines:
        matched = labels.get(line.casefold())
        if matched:
            if paragraph:
                parts.append((topic, "\n".join(paragraph)))
            section = topic = matched
            paragraph = []
        paragraph.append(line)
    if paragraph:
        parts.append((topic, "\n".join(paragraph)))
    return parts, section


def _same_row(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
    return a.y0 < b.y1 and b.y0 < a.y1


def _same_column(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1


def _share_column_gaps(header: list[pymupdf.Rect], cells: list[pymupdf.Rect]) -> bool:
    """A vertical separator can fit between every pair of columns in both rows."""
    if len(header) != len(cells) or len(cells) < 2:
        return False
    header = sorted(header, key=lambda box: box.x0)
    cells = sorted(cells, key=lambda box: box.x0)
    return all(
        max(header[i].x1, cells[i].x1) < min(header[i + 1].x0, cells[i + 1].x0)
        for i in range(len(cells) - 1)
    )


def _page_lines(page: pymupdf.Page, bookmarks: list[str]) -> list[str]:
    """Clean text lines of a page in reading order.

    Lines follow the PDF's content order, which keeps table cells and text
    columns intact (sorting by position interleaves side-by-side columns).
    A row of bare numbers is dropped as a running page number or a row of
    decorative badges, unless it has at least two cells, sits below a table
    header in the same column and lies outside the page margins: then it is
    table data ("1 | 12" under "Trial | Score"). When bookmarked
    headings appear on the page, each line is grouped under the nearest
    heading above it in its column, since some PDFs draw headings after the
    text they introduce.
    """
    rows: list[tuple[str, pymupdf.Rect]] = []
    for block in page.get_text("dict", flags=_TEXT_FLAGS)["blocks"]:
        for line in block.get("lines", ()):
            text = _clean_line("".join(span["text"] for span in line["spans"]))
            if text:
                rows.append((text, pymupdf.Rect(line["bbox"])))
    height = page.rect.height

    def under_table_header(box: pymupdf.Rect, cells: list[pymupdf.Rect]) -> bool:
        labels = [other for text, other in rows if other.y1 <= box.y0 + 1 and not _page_number.fullmatch(text)]
        if not labels:
            return False
        # The ink of a right-aligned value need not overlap its left-aligned label.
        nearest = max(labels, key=lambda other: other.y1)
        header = [cell for _, cell in rows if _same_row(cell, nearest)]
        if _share_column_gaps(header, cells):
            return True
        # Keep the per-cell check for sparse tables with missing cells.
        return any(
            _same_column(other, box)
            and sum(1 for _, cell in rows if _same_row(cell, other)) >= 2
            for other in labels
        )

    def running_number(text: str, box: pymupdf.Rect) -> bool:
        if not _page_number.fullmatch(text):
            return False
        row = [(value, cell) for value, cell in rows if _same_row(box, cell)]
        if any(not _page_number.fullmatch(value) for value, _ in row):
            return False
        in_margin = box.y1 <= height * _PAGE_MARGIN or box.y0 >= height * (1 - _PAGE_MARGIN)
        # Table data has at least two cells per row; a lone number beside a text
        # column is a slide number, even with a two-column block above it.
        return in_margin or len(row) < 2 or not under_table_header(box, [cell for _, cell in row])

    rows = [(text, box) for text, box in rows if not running_number(text, box)]
    labels = {label.casefold() for label in bookmarks}
    headings = [(text, box) for text, box in rows if text.casefold() in labels]
    if not headings:
        return _with_visual_title(rows)

    def owner(box: pymupdf.Rect) -> int | None:
        above = [i for i, (_, h) in enumerate(headings) if h.y0 <= box.y0 + 1]
        in_column = [i for i in above if _same_column(headings[i][1], box)]
        candidates = in_column or above
        return max(candidates, key=lambda i: headings[i][1].y0, default=None)

    preamble = [text for text, box in rows if owner(box) is None]
    sections = sorted(range(len(headings)), key=lambda i: (headings[i][1].y0, headings[i][1].x0))
    ordered = list(preamble)
    for index in sections:
        ordered.append(headings[index][0])
        ordered.extend(
            text for text, box in rows
            if (text, box) != headings[index] and owner(box) == index
            and not any((text, box) == heading for heading in headings)
        )
    return ordered


def _single_column(rows: list[tuple[str, pymupdf.Rect]]) -> bool:
    """No two text lines sit side by side (columns, table cells)."""
    return not any(
        _same_row(a, b) and not _same_column(a, b)
        for index, (_, a) in enumerate(rows) for _, b in rows[index + 1:]
    )


def _with_visual_title(rows: list[tuple[str, pymupdf.Rect]]) -> list[str]:
    """Content order, but with a single-column page's visible title first.

    Some PDFs draw a slide's body before its title. Without bookmarks the
    title is then not the first line, and the page loses its topic. Only
    single-column pages are changed; columns and tables keep content order.
    """
    texts = [text for text, _ in rows]
    if len(rows) < 2 or not _single_column(rows):
        return texts
    top = min(range(len(rows)), key=lambda index: (rows[index][1].y0, rows[index][1].x0))
    title = texts[top]
    if top == 0 or len(title) > 80 or title.endswith((".", "?", "!")):
        return texts
    return [title] + texts[:top] + texts[top + 1:]


def _passages(body: str, width: int = _PASSAGE_CHARS) -> list[str]:
    """Split a section into passages of at most ``width`` characters at sentence ends.

    ``body`` keeps the PDF's line breaks. A citation then covers whole
    sentences and list items; only a sentence longer than ``width`` is
    wrapped at word boundaries.
    """
    # A line that starts with a list marker ("15. Measure ...") begins a new
    # item; other line breaks are only wrapping. A number that ends a sentence
    # ("The maximum score is 120.") therefore stays with its claim.
    items: list[str] = []
    for line in body.split("\n"):
        if items and not _item_start.match(line):
            items[-1] = f"{items[-1]} {line}"
        else:
            items.append(line)
    sentences: list[str] = []
    for item in items:
        for sentence in _sentence_end.split(item):
            if sentences and _list_marker.fullmatch(sentences[-1]):
                sentences[-1] = f"{sentences[-1]} {sentence}"  # keep "7." with its item
            else:
                sentences.append(sentence)
    passages: list[str] = []
    current = ""
    for sentence in sentences:
        pieces = textwrap.wrap(sentence, width=width, break_on_hyphens=False) if len(sentence) > width else [sentence]
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > width:
                passages.append(current)
                current = piece
            else:
                current = f"{current} {piece}" if current else piece
    if current:
        passages.append(current)
    return passages


def read_lecture(
    filename: str, data: bytes, on_page: Callable[[int, int], None] | None = None,
) -> Lecture:
    if not data:
        raise LectureInputError("This file is empty. Choose a PDF that contains lecture text.")
    filename = Path(filename.replace("\\", "/")).name or "lecture.pdf"
    lecture_id = hashlib.sha256(data).hexdigest()
    chunks: list[LectureChunk] = []
    text_pages = 0
    try:
        # MuPDF document operations must be serialized across Streamlit sessions.
        with _pdf_access, pymupdf.open(stream=data, filetype="pdf") as document:
            if not document.is_pdf:
                raise LectureInputError("This file could not be read as a PDF. Export a fresh PDF and try again.")
            if document.needs_pass:
                raise LectureInputError("This PDF is locked. Upload an unlocked copy.")
            pages = len(document)
            title = _clean_line((document.metadata or {}).get("title") or Path(filename).stem.replace("_", " "))
            bookmarks: dict[int, list[str]] = defaultdict(list)
            for _, label, page_number in document.get_toc():
                if page_number > 0 and label.strip():
                    bookmarks[page_number].append(_clean_line(label))
            section = ""
            for number, page in enumerate(document, start=1):
                lines = _page_lines(page, bookmarks[number])
                parts, section = _page_sections(lines, bookmarks[number], section, title or f"Page {number}")
                index = 0
                for topic, body in parts:
                    if not any(char.isalnum() for char in body):
                        continue
                    for passage in _passages(body):
                        index += 1
                        chunks.append(LectureChunk(
                            chunk_id=f"p{number}-c{index}", text=passage, page=number,
                            topic=topic[:90], source=filename, lecture_id=lecture_id,
                        ))
                if index:
                    text_pages += 1
                if on_page:
                    on_page(number, pages)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise LectureInputError("This PDF could not be read. Export a fresh PDF and upload it again.") from exc
    if not chunks:
        raise LectureInputError(
            "No selectable lecture text was found. For scanned slides, run text recognition (OCR) "
            "and upload the searchable PDF."
        )
    return Lecture(lecture_id, filename, title, pages, text_pages, tuple(chunks))


def _spread(items: Sequence[LectureChunk], count: int) -> list[LectureChunk]:
    if count == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def select_passages(
    chunks: Sequence[LectureChunk], topics: Sequence[str] = (),
) -> list[LectureChunk]:
    """Fit the existing model budget while covering the document or every planned topic."""
    eligible = chunks_for_topics(chunks, topics) if topics else list(chunks)
    if not eligible:
        raise ValueError("No passages match the requested topics.")
    # A single-chunk context includes its real header and delimiters. Summing
    # these sizes is conservative, including if the grader reorders the chunks.
    sizes = [len(build_lecture_context([chunk]).text) for chunk in eligible]
    if sum(sizes) <= DEFAULT_MAX_CONTEXT_CHARS:
        return eligible
    capacity = DEFAULT_MAX_CONTEXT_CHARS // max(sizes)
    groups = [chunks_for_topics(eligible, topic) for topic in topics] if topics else [eligible]
    if capacity < len(groups) or any(not group for group in groups):
        raise ValueError("The planned topics could not all be represented in one prompt.")
    # Give each topic a slot before allocating additional passages in rounds.
    counts = [1] * len(groups)
    remaining = capacity - len(groups)
    while remaining:
        for i, group in enumerate(groups):
            if remaining and counts[i] < len(group):
                counts[i] += 1
                remaining -= 1
    chosen = {c.chunk_id for group, count in zip(groups, counts) for c in _spread(group, count)}
    return [chunk for chunk in eligible if chunk.chunk_id in chosen]
