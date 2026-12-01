"""Convert an uploaded PDF to the team's LectureChunk contract."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.pdf_processor import PDFProcessingError, extract_pdf
from src.prompts import DEFAULT_MAX_CONTEXT_CHARS, build_lecture_context, chunks_for_topics
from src.schemas import LectureChunk
from src.text_chunker import chunk_pdf, split_passages as _passages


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


def read_lecture(
    filename: str, data: bytes, on_page: Callable[[int, int], None] | None = None,
) -> Lecture:
    try:
        pdf = extract_pdf(data, filename, on_page=on_page)
    except PDFProcessingError as exc:
        raise LectureInputError(str(exc)) from exc
    chunks = tuple(chunk_pdf(pdf, lecture_id=pdf.sha256))
    if not chunks:
        raise LectureInputError("No study passages were found. Choose a PDF with lecture text beyond its headings.")
    return Lecture(pdf.sha256, pdf.filename, pdf.title, pdf.page_count, pdf.text_pages, chunks)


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
