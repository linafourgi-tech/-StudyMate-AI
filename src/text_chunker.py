"""Split a processed lecture PDF into ``LectureChunk`` objects (Role 2).

This produces the format that ``docs/INTEGRATION.md`` section 1 requires:
a list of ``LectureChunk`` in lecture order, every content chunk tagged with a
``topic`` (needed by personalization), unique ``chunk_id`` values and the
source file name and page number (needed for citations).

How topics are chosen
---------------------
1. A topic is a page's *title*: the largest heading-like text on the page.
   Smaller headings on the same page (table column labels, sub-headings) stay
   inside the section as ordinary text, so one slide is one topic. A title that
   wraps over several text boxes is joined back together. Dates, terms,
   lecturer names, e-mail addresses and slide numbers are never titles
   (see ``is_heading``).
2. The topic stays the same until the next title, even across pages. Marks such
   as "(cont.)" are removed so a continued slide keeps its topic.
3. PDF bookmarks (the outline) also start topics. Text on a page that has
   bookmarks belongs to the nearest bookmarked heading above it, even when the
   PDF draws the heading after its text.
4. Text before the first title gets the document title as its topic.
5. If the PDF has no headings and no bookmarks at all, pages are grouped
   (``pages_per_topic`` at a time) so personalization still has topics.

How text is split
-----------------
Chunks never cross a page or a topic, and never cut a sentence: paragraphs are
packed into chunks of at most ``max_chars`` characters, and a paragraph that is
too long is split at sentence ends (a list number such as "7." always stays with
its item). Whole-sentence chunks keep every quotable statement inside one chunk,
which the quiz evidence check needs. ``overlap_chars`` can repeat the end of the
previous chunk at the start of the next one; it is off by default because
repeated text makes a citation ambiguous. The title is placed at the start of
the section's first chunk, which also helps retrieval.
"""

from __future__ import annotations

import re
import textwrap
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .pdf_processor import (
    Block, Page, ProcessedPDF, _join_lines, extract_pdf, is_heading, is_topic_metadata, numbered_heading, strip_dates,
)
from .schemas import LectureChunk

__all__ = ["chunk_lecture", "chunk_pdf", "split_passages"]

MAX_TOPIC_CHARS = 90
DEFAULT_MAX_CHARS = 1100  # the passage size the app was already built around
_CONTINUED = re.compile(r"\s*[\(\[]?\s*(?:cont(?:inued|'d|\.)?)\s*[\)\]]?\s*$", re.IGNORECASE)
_PART_TITLE = re.compile(r"(.+?)\s+\((\d+)\s*(?:/|of)\s*(\d+)\)$", re.I)
_LEADING_GLYPH = re.compile(r"^[+\u2022\u25cf\u25aa\u25a0*\u00b7\u2013\u2014-]+\s*")  # "+ Chapter 10", "* Heading"
_LABEL_NUMBER = re.compile(r"\d+(?:[.\-]\d+)*[a-z]?")
_LABEL_START = re.compile(r"(?:table|figure|fig\.|tablo|şekil)\s+\d", re.I)
_LABEL_WORD = re.compile(r"(?:table|figure|fig\.|tablo|şekil)", re.I)
_EDITION = re.compile(r"\s+\d{1,2}(?:st|nd|rd|th)(?:\s+edition|\s+ed\.?)?$", re.I)
_CHAPTER_LABEL = re.compile(r"(?:chapter|unit|part|week|lecture|ders|b\u00f6l\u00fcm)\s*\d+", re.I)
_NAME_LINE = re.compile(r"[A-Z\u00c7\u011e\u0130\u00d6\u015e\u00dc][\w'.-]+(?: [A-Z\u00c7\u011e\u0130\u00d6\u015e\u00dc][\w'.-]+){1,2}")
_NAME_STOP = {"and", "of", "the", "to", "for", "in", "on", "with", "a", "an", "vs"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LIST_MARKER = re.compile(r"\(?(?:\d{1,3}|[A-Za-z])[.)]")
_ITEM_LINE_BREAK = re.compile(r"\r?\n[ \t]*(?=" + _LIST_MARKER.pattern + r"\s)")
_NUMBERED_MARKER = re.compile(r"(?<!\S)\(?(\d{1,3})[.)](?=\s)")


def _clean_heading(text: str) -> str:
    """Topic name from heading text: no trailing colon or '(cont.)', bounded length."""
    text = strip_dates(_LEADING_GLYPH.sub("", " ".join(text.split())))
    numbered = numbered_heading(text)
    if numbered:
        text = numbered[0]
    cleaned = _EDITION.sub("", _CONTINUED.sub("", text)).rstrip(":").strip()
    cleaned = cleaned or " ".join(text.split())
    if len(cleaned) > MAX_TOPIC_CHARS:
        cleaned = cleaned[:MAX_TOPIC_CHARS].rsplit(" ", 1)[0].rstrip() or cleaned[:MAX_TOPIC_CHARS]
    return cleaned


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


# --------------------------------------------------------------------------- #
# Splitting text
# --------------------------------------------------------------------------- #
def _inline_items(text: str, width: int) -> list[str]:
    """Recover consecutive list items when a PDF has flattened the whole list onto one line."""
    if not _NUMBERED_MARKER.match(text):
        return [text]
    markers = list(_NUMBERED_MARKER.finditer(text))
    if len(markers) < 2 or any(int(b[1]) != int(a[1]) + 1 for a, b in zip(markers, markers[1:])):
        return [text]
    if len(markers) == 2:
        # With only two numbers this could be a numbered statement ending in a
        # quantity. Keep that sentence whole whenever it fits in a passage.
        first_body = text[markers[0].end():markers[1].start()].strip()
        if markers[1].end() <= width or _SENTENCE_END.search(first_body):
            return [text]
    starts = [marker.start() for marker in markers] + [len(text)]
    return [text[start:end].strip() for start, end in zip(starts, starts[1:])]


def _sentences(paragraph: str, width: int) -> list[str]:
    """Keep a list marker with its item and a sentence-final number with its claim."""
    sentences: list[str] = []
    items = _ITEM_LINE_BREAK.split(paragraph)
    if len(items) == 1:
        items = _inline_items(paragraph, width)
    for item in items:
        for sentence in _SENTENCE_END.split(item):
            if sentences and _LIST_MARKER.fullmatch(sentences[-1]):
                sentences[-1] = f"{sentences[-1]} {sentence}"
            else:
                sentences.append(sentence)
    return sentences


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Cut a paragraph longer than ``max_chars`` at sentence (then word) ends."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for sentence in _sentences(paragraph, max_chars):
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


def split_passages(text: str, width: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split ``text`` into passages of at most ``width`` characters at sentence ends."""
    return _split_long(text, width)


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
    """Greedily pack pieces into chunks of at most ``max_chars`` characters."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        added = len(piece) + (1 if current else 0)
        if current and size + added > max_chars:
            text = " ".join(current)
            chunks.append(text)
            tail = _overlap_tail(text, overlap_chars)
            current, size = [], 0
            if tail and len(tail) + 1 + len(piece) <= max_chars:
                current, size = [tail], len(tail)
            added = len(piece) + (1 if current else 0)
        current.append(piece)
        size += added
    if current:
        chunks.append(" ".join(current))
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
        or is_topic_metadata(first)
        or first.endswith((".", ",", ";", ":", "?", "!"))
        or first[0] in "\u2022\u25cf\u25e6\u25aa-*\u2013\u2014"
    ):
        return None
    if len(lines) == 1:
        return first, ""
    numbered = numbered_heading(first)
    numbered_title = numbered and numbered[0][:1].isupper() and lines[1][:1].isupper()
    if not numbered_title and len(first) > 0.5 * max(len(line) for line in lines[1:]):
        return None
    return first, _join_lines(lines[1:])


def _title_first(blocks: tuple[Block, ...], body_size: float) -> tuple[Block, ...]:
    """Move a late-drawn title above its body, leaving columns in PDF content order."""
    content = [(i, block) for i, block in enumerate(blocks) if not is_topic_metadata(block.text)]
    if not content:
        return blocks
    top, title = min(content, key=lambda pair: pair[1].y0)
    if top == 0 or not (is_heading(title, body_size) or _title_line(title)):
        return blocks
    body_top = min((block.y0 for i, block in content if i < top), default=float("inf"))
    bottom = title.y1
    end = top + 1
    # Keep a wrapped title and any note on the same line together.
    while end < len(blocks):
        block = blocks[end]
        if block.y1 > body_top + 1 or block.y0 > bottom + title.size / 2 or block.y0 < title.y0 - 1:
            break
        if block.y0 >= bottom and not (is_heading(block, body_size) or _title_line(block)):
            break
        bottom = max(bottom, block.y1)
        end += 1
    if any(block.y0 < bottom - 1 for i, block in content if not top <= i < end):
        return blocks
    return blocks[top:end] + blocks[:top] + blocks[end:]


def _plain_title_pages(pdf: ProcessedPDF) -> set[int]:
    """Recognize repeated plain slide layouts and individually numbered slide titles."""
    pages = [page for page in pdf.pages if page.blocks and page.number not in pdf.bookmarks
             and not any(is_heading(block, pdf.body_size) for block in page.blocks)]
    titles = set()
    numbered = set()
    for page in pages:
        blocks = _title_first(page.blocks, pdf.body_size)
        split = _title_line(blocks[0])
        if not split:
            continue
        if split[0][:1].islower() and " " in split[0]:
            # Lowercase titles occur in slide decks too. They need a visible
            # break before the next paragraph to distinguish them from prose.
            if split[1] or len(blocks) < 2 or blocks[1].y0 - blocks[0].y1 < 0.6 * blocks[0].size:
                continue
        if numbered_heading(split[0]):
            # Two consecutive enumerated items are a list. A slide title
            # introduces body text in the same box or the following one.
            if not split[1] and (len(blocks) < 2 or _NUMBERED_MARKER.match(blocks[1].text)):
                continue
            numbered.add(page.number)
        titles.add(page.number)
    return titles if len(pages) >= 2 and len(titles) >= _TITLE_MIN_SHARE * len(pages) else numbered


def _author_lines(page: Page) -> set[str]:
    """Person-name lines at the top of a cover block ("William Stallings" over the title).

    Only the first line of a block of three or more lines counts, and only on the
    first page, so a two-word title such as "Operating Systems" is not removed.
    """
    names: set[str] = set()
    if page.number != 1:
        return names
    for block in page.blocks:
        lines = block.line_texts
        if len(lines) >= 3 and _NAME_LINE.fullmatch(lines[0]):
            if not any(word.lower() in _NAME_STOP for word in lines[0].split()):
                names.add(lines[0])
    return names


@dataclass
class _Item:
    text: str
    block: Block
    heading: bool = False  # starts a new topic
    bookmark: bool = False  # the text is a bookmark label of this page


def _table_row_labels(blocks: tuple[Block, ...], headings: list[bool]) -> set[Block]:
    """Find repeated heading-sized row labels alongside a column of ordinary text."""
    def aligned(a: Block, b: Block) -> bool:
        tolerance = max(a.size, b.size)
        return abs(a.x0 - b.x0) <= tolerance or abs(a.x1 - b.x1) <= tolerance

    body = [block for block, heading in zip(blocks, headings) if not heading]
    rows = []
    for label, heading in zip(blocks, headings):
        if not heading:
            continue
        for cell in body:
            side_by_side = label.x1 <= cell.x0 or cell.x1 <= label.x0
            same_row = abs(label.y0 - cell.y0) <= max(label.size, cell.size) / 2
            if side_by_side and same_row:
                rows.append((label, cell))
    return {
        label for label, cell in rows if any(
            (peer.y1 <= label.y0 or label.y1 <= peer.y0)
            and aligned(label, peer) and aligned(cell, peer_cell)
            for peer, peer_cell in rows
        )
    }


def _page_items(pdf: ProcessedPDF, page: Page, title_mode: bool) -> list[tuple[bool, str]]:
    """The page's blocks as ``(is_heading, text)``, in reading order.

    Only the largest heading-like text on a page is a topic heading; smaller
    headings stay as text. Consecutive heading blocks of the same style that
    touch each other are one title wrapped over several text boxes and are
    joined. A page's bookmarked headings take the text below them (see module
    docstring).
    """
    labels = {_key(_clean_heading(label)) for label in pdf.bookmarks.get(page.number, ())}
    blocks = _title_first(page.blocks, pdf.body_size)
    marked = [_key(b.text) in labels or _key(_clean_heading(b.text)) in labels for b in blocks]
    headings = [is_heading(b, pdf.body_size) for b in blocks]
    row_labels = _table_row_labels(blocks, headings)
    headings = [heading and block not in row_labels for heading, block in zip(headings, blocks)]
    top = max((b.size for b, h, m in zip(blocks, headings, marked) if h or m), default=0.0)

    items: list[_Item] = []
    for index, block in enumerate(blocks):
        previous = items[-1] if items else None
        same_style = (
            previous is not None
            and previous.heading
            and not previous.bookmark
            and abs(previous.block.size - block.size) <= 0.5
            and previous.block.bold == block.bold
        )
        if same_style and _LABEL_WORD.fullmatch(previous.text) and _LABEL_NUMBER.fullmatch(block.text):
            previous.text = f"{previous.text} {block.text}"  # "Table" / "12.9" in separate boxes
            previous.block = block
            continue
        if (
            previous is not None
            and previous.heading
            and not marked[index]
            and headings[index]
            and _CHAPTER_LABEL.fullmatch(previous.text.lstrip("+\u2022* ").strip())
        ):  # "Chapter 10" over "Computer Arithmetic": the chapter's subject is part of the title
            previous.text = f"{previous.text} {block.text}"
            previous.block = block
            continue
        topic_level = marked[index] or (headings[index] and block.size >= top - 0.5)
        if topic_level:
            gap = block.y0 - previous.block.y1 if previous is not None else 0.0
            loose = _LABEL_START.match(previous.text) if previous is not None else None
            numbered = numbered_heading(block.text)
            if same_style and not marked[index] and not numbered and gap <= (1.6 if loose else 0.4) * block.size:
                previous.text = f"{previous.text} {block.text}"  # the title wrapped into another box
                previous.block = block
                continue
            if numbered and numbered[1]:
                items.append(_Item(block.text.partition(":")[0] + ":", block, heading=True, bookmark=marked[index]))
                items.append(_Item(numbered[1], block))
            else:
                items.append(_Item(block.text, block, heading=True, bookmark=marked[index]))
        elif title_mode and not labels and not top and index == 0 and (split := _title_line(block)):
            items.append(_Item(split[0], block, heading=True))
            if split[1]:
                items.append(_Item(split[1], block))
        else:
            items.append(_Item(block.text, block))

    anchors = [i for i, item in enumerate(items) if item.bookmark]
    if anchors:
        items = _group_under_bookmarks(items, anchors)
    return [(item.heading, item.text) for item in items]


def _group_under_bookmarks(items: list[_Item], anchors: list[int]) -> list[_Item]:
    """Order items so that each bookmarked heading is followed by the text it owns.

    The owner of a block is the nearest bookmarked heading above it (in its own
    column if there is one). Some PDFs draw a heading after the text it
    introduces, so the order in the file cannot be trusted.
    """

    def owner(item: _Item) -> int | None:
        box = item.block
        above = [a for a in anchors if items[a].block.y0 <= box.y0 + 1]
        in_column = [a for a in above if items[a].block.x0 < box.x1 and box.x0 < items[a].block.x1]
        return max(in_column or above, key=lambda a: items[a].block.y0, default=None)

    owned: dict[int, list[_Item]] = {a: [] for a in anchors}
    preamble: list[_Item] = []
    for index, item in enumerate(items):
        if index in owned:
            continue
        target = owner(item)
        (preamble if target is None else owned[target]).append(item)
    anchors = sorted(anchors, key=lambda a: (items[a].block.y0, items[a].block.x0))
    if preamble and all(is_topic_metadata(item.text) for item in preamble):
        owned[anchors[0]][:0] = preamble
        preamble = []
    ordered = preamble
    for anchor in anchors:
        ordered.append(items[anchor])
        ordered.extend(owned[anchor])
    return ordered


def _drop_author(text: str, authors: set[str]) -> str:
    for name in authors:
        if text.startswith(name + " "):
            return text[len(name) :].strip()
    return text


def _sections(
    pdf: ProcessedPDF, pages_per_topic: int
) -> Iterator[tuple[Page, str, str | None, list[str]]]:
    title_pages = _plain_title_pages(pdf)
    structured = bool(title_pages or pdf.bookmarks) or any(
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

        items = _page_items(pdf, page, page.number in title_pages)
        authors = _author_lines(page)
        if authors:
            items = [(h, _drop_author(t, authors) if h else t) for h, t in items]
        labels = {_key(_clean_heading(label)): label for label in pdf.bookmarks.get(page.number, ())}
        on_page = {_key(_clean_heading(text)) for is_head, text in items if is_head}
        unmatched = [label for key, label in labels.items() if key not in on_page]
        if unmatched:  # a bookmark with no matching heading text on this page
            topic = _clean_heading(_drop_author(unmatched[0], authors))

        heading: str | None = None
        paragraphs: list[str] = []
        for is_head, text in items:
            if is_head and not (heading and not paragraphs):
                if paragraphs:  # close the section that this heading ends
                    yield page, topic, heading, paragraphs
                label = _clean_heading(text)
                topic = _clean_heading(labels.get(_key(label), label))
                heading = text if numbered_heading(text) else topic
                paragraphs = []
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
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = 0,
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
    # A counter is a continuation only if another part of the same series exists.
    # A stand-alone title such as "Probability (1/2)" keeps its fraction.
    numbered = {}
    parts = defaultdict(set)
    for label in dict.fromkeys(chunk.topic for chunk in chunks):
        match = _PART_TITLE.fullmatch(label)
        if match:
            subject, part, total = match.groups()
            if 1 <= int(part) <= int(total):
                numbered[label] = (subject, total)
                parts[subject, total].add(int(part))
    shared = {label: key[0] for label, key in numbered.items() if len(parts[key]) > 1}
    return [chunk.model_copy(update={"topic": shared[chunk.topic]}) if chunk.topic in shared else chunk
            for chunk in chunks]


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
