"""Split a processed lecture PDF into ``LectureChunk`` objects (Role 2).

This produces the format that ``docs/INTEGRATION.md`` section 1 requires:
a list of ``LectureChunk`` in lecture order, every content chunk tagged with a
``topic`` (needed by personalization), unique ``chunk_id`` values and the
source file name and page number (needed for citations).

How topics are chosen
---------------------
1. Headings found by font size or boldness (``is_heading``) start a new topic.
   The topic stays the same until the next heading, even across pages.
   Marks such as "(cont.)" are removed so a continued slide keeps its topic.
2. PDF bookmarks (the outline) are used when a page has one that no heading
   on that page matches.
3. Text before the first heading gets the document title as its topic.
4. If the PDF has no headings and no bookmarks at all, pages are grouped
   (``pages_per_topic`` at a time) so personalization still has topics.

How text is split
-----------------
Chunks never cross a page or a topic. Paragraphs are packed into chunks of at
most ``max_chars`` characters; a paragraph that is too long is split at
sentence boundaries. When a section needs several chunks, each new chunk
starts with the last sentence of the previous one (``overlap_chars``) so an
idea cut at a boundary is still whole in one chunk. The heading text is put at
the start of the section's first chunk, which also helps retrieval.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

from .pdf_processor import Block, Page, ProcessedPDF, extract_pdf, is_heading
from .schemas import LectureChunk

__all__ = ["chunk_lecture", "chunk_pdf"]

MAX_TOPIC_CHARS = 90
_CONTINUED = re.compile(r"\s*[\(\[]?\s*(?:cont(?:inued|'d|\.)?)\s*[\)\]]?\s*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _clean_heading(text: str) -> str:
    """Topic name from heading text: no trailing colon or '(cont.)', bounded length."""
    cleaned = _CONTINUED.sub("", " ".join(text.split())).rstrip(":").strip()
    cleaned = cleaned or " ".join(text.split())
    if len(cleaned) > MAX_TOPIC_CHARS:
        cleaned = cleaned[:MAX_TOPIC_CHARS].rsplit(" ", 1)[0].rstrip() or cleaned[:MAX_TOPIC_CHARS]
    return cleaned


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


# --------------------------------------------------------------------------- #
# Splitting text
# --------------------------------------------------------------------------- #
def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Cut a paragraph longer than ``max_chars`` at sentence (then word) boundaries."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(paragraph):
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(
                textwrap.wrap(sentence, width=max_chars, break_long_words=True, break_on_hyphens=False)
            )
        elif current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """The end of ``text`` (up to ``overlap_chars``), starting at a sentence or word start."""
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return ""
    tail = text[-overlap_chars:]
    cut = _SENTENCE_END.search(tail)
    if cut:
        return tail[cut.end():].strip()
    space = tail.find(" ")
    return tail[space + 1:].strip() if space != -1 else ""


def _pack(pieces: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack pieces (one per line) into chunks of at most ``max_chars``."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        added = len(piece) + (1 if current else 0)
        if current and size + added > max_chars:
            text = "\n".join(current)
            chunks.append(text)
            tail = _overlap_tail(text, overlap_chars)
            current, size = [], 0
            if tail and len(tail) + 1 + len(piece) <= max_chars:
                current, size = [tail], len(tail)
            added = len(piece) + (1 if current else 0)
        current.append(piece)
        size += added
    if current:
        chunks.append("\n".join(current))
    return chunks


# --------------------------------------------------------------------------- #
# Sections: (topic, heading shown on this page, paragraphs)
# --------------------------------------------------------------------------- #
def _fallback_topic(pdf: ProcessedPDF, page_number: int, pages_per_topic: int) -> str:
    start = ((page_number - 1) // pages_per_topic) * pages_per_topic + 1
    end = min(start + pages_per_topic - 1, pdf.page_count)
    label = f"pages {start}-{end}" if end > start else f"page {start}"
    return f"{pdf.title[:MAX_TOPIC_CHARS - len(label) - 2].rstrip()}, {label}"


_TITLE_MAX_CHARS = 80
_TITLE_MAX_WORDS = 12
_TITLE_MIN_SHARE = 0.6


def _title_line(block: Block) -> tuple[str, str] | None:
    """Split a page-title line off the start of a block, if it looks like one.

    Used only for PDFs without styled headings. The first line must be short,
    have no sentence punctuation and no bullet, and (when more lines follow) be
    at most half as long as the longest of them, so the first line of an
    ordinary wrapped paragraph is not mistaken for a title.
    Returns ``(title, rest_of_block)``, or ``None``.
    """
    lines = block.line_texts or (block.text,)
    first = lines[0].strip()
    words = first.split()
    if (
        not first
        or len(first) > _TITLE_MAX_CHARS
        or len(words) > _TITLE_MAX_WORDS
        or not any(ch.isalpha() for ch in first)
        or first.endswith((".", ",", ";", ":", "?", "!"))
        or first[0] in "\u2022\u25cf\u25e6\u25aa-*\u2013\u2014"
    ):
        return None
    if len(lines) == 1:
        return first, ""
    if len(first) > 0.5 * max(len(line) for line in lines[1:]):
        return None
    return first, " ".join(lines[1:])


def _page_title_mode(pdf: ProcessedPDF) -> bool:
    """True when no heading is styled but most pages start with a title line."""
    if pdf.bookmarks or any(
        is_heading(block, pdf.body_size) for page in pdf.pages for block in page.blocks
    ):
        return False
    pages = [page for page in pdf.pages if page.blocks]
    titled = sum(1 for page in pages if _title_line(page.blocks[0]))
    return len(pages) >= 2 and titled >= _TITLE_MIN_SHARE * len(pages)


def _page_items(
    pdf: ProcessedPDF, page: Page, title_mode: bool
) -> list[tuple[bool, str]]:
    """The page's blocks as ``(is_heading, text)``, in reading order."""
    labels = {_key(label) for label in pdf.bookmarks.get(page.number, ())}
    items: list[tuple[bool, str]] = []
    for index, block in enumerate(page.blocks):
        text = block.text
        if is_heading(block, pdf.body_size) or _key(text) in labels:
            items.append((True, text))
        elif title_mode and index == 0 and (split := _title_line(block)):
            items.append((True, split[0]))
            if split[1]:
                items.append((False, split[1]))
        else:
            items.append((False, text))
    return items


def _sections(
    pdf: ProcessedPDF, pages_per_topic: int
) -> Iterator[tuple[Page, str, str | None, list[str]]]:
    title_mode = _page_title_mode(pdf)
    structured = title_mode or bool(pdf.bookmarks) or any(
        is_heading(block, pdf.body_size) for page in pdf.pages for block in page.blocks
    )
    topic = _clean_heading(pdf.title)
    for page in pdf.pages:
        if not page.blocks:
            continue
        if not structured:
            yield page, _fallback_topic(pdf, page.number, pages_per_topic), None, [
                block.text for block in page.blocks
            ]
            continue

        items = _page_items(pdf, page, title_mode)
        labels = {_key(label): label for label in pdf.bookmarks.get(page.number, ())}
        on_page = {_key(_clean_heading(text)) for is_head, text in items if is_head}
        unmatched = [label for key, label in labels.items() if key not in on_page]
        if unmatched:  # a bookmark with no matching heading text on this page
            topic = _clean_heading(unmatched[0])

        heading: str | None = None
        paragraphs: list[str] = []
        for is_head, text in items:
            if is_head and not (heading and not paragraphs):
                if paragraphs:  # close the section that this heading ends
                    yield page, topic, heading, paragraphs
                label = _clean_heading(text)
                topic = _clean_heading(labels.get(_key(label), label))
                heading, paragraphs = topic, []
            else:  # body text, or a subtitle right under the heading
                paragraphs.append(text)
        if paragraphs:
            yield page, topic, heading, paragraphs


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def chunk_pdf(
    pdf: ProcessedPDF,
    lecture_id: str | None = None,
    *,
    max_chars: int = 900,
    overlap_chars: int = 120,
    pages_per_topic: int = 5,
    id_prefix: str = "",
) -> list[LectureChunk]:
    """Turn a ``ProcessedPDF`` into ``LectureChunk`` objects, in lecture order.

    ``chunk_id`` is ``"<id_prefix>p<page>-c<n>"`` (for example ``p4-c2``), unique
    within a lecture. ``lecture_id`` defaults to the first 16 hex digits of the
    file's SHA-256.
    """
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    if not 0 <= overlap_chars < max_chars // 2:
        raise ValueError("overlap_chars must be between 0 and max_chars / 2")
    if pages_per_topic < 1:
        raise ValueError("pages_per_topic must be at least 1")
    lecture_id = lecture_id or pdf.sha256[:16]

    counters: dict[int, int] = {}
    chunks: list[LectureChunk] = []
    for page, topic, heading, paragraphs in _sections(pdf, pages_per_topic):
        pieces = [heading] if heading else []
        for paragraph in paragraphs:
            pieces.extend(_split_long(paragraph, max_chars))
        for text in _pack(pieces, max_chars, overlap_chars):
            if not any(ch.isalnum() for ch in text) or (heading and text == heading):
                continue  # nothing but punctuation, or a heading with no content
            counters[page.number] = counters.get(page.number, 0) + 1
            chunks.append(
                LectureChunk(
                    chunk_id=f"{id_prefix}p{page.number}-c{counters[page.number]}",
                    text=text,
                    source=pdf.filename,
                    page=page.number,
                    topic=topic,
                    lecture_id=lecture_id,
                )
            )
    return chunks


def chunk_lecture(
    source: str | Path | bytes,
    lecture_id: str | None = None,
    *,
    filename: str | None = None,
    **options: int | str,
) -> list[LectureChunk]:
    """Read a lecture PDF and return its chunks: the Role 2 entry point.

    ``source`` is a path or the bytes of an upload. Options (``max_chars``,
    ``overlap_chars``, ``pages_per_topic``, ``id_prefix``) are passed to
    ``chunk_pdf``. Raises ``PDFProcessingError`` for unreadable PDFs.
    """
    return chunk_pdf(extract_pdf(source, filename), lecture_id, **options)
