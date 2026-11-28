"""Tests for Role 2: ``src/pdf_processor.py`` and ``src/text_chunker.py``.

All PDFs are generated in memory with PyMuPDF, so the tests need no fixture
files, no network and no API key.
"""

from __future__ import annotations

import re

import pymupdf
import pytest

from src.pdf_processor import (
    Block,
    PDFProcessingError,
    _clean_text,
    _join_lines,
    extract_pdf,
    is_heading,
)
from src.prompts import chunks_for_topics, lecture_topics, prepare_grounded_request
from src.schemas import LectureChunk
from src.text_chunker import chunk_lecture, chunk_pdf

PARAGRAPH = (
    "A binary search tree keeps its keys in sorted order. Searching starts at the root and moves "
    "left or right depending on the comparison. In a balanced tree the height is logarithmic, so "
    "search, insert and delete take logarithmic time. An unbalanced tree can degrade to a linked "
    "list, which makes every operation linear. "
)
SAFE_ID = re.compile(r"^[A-Za-z0-9_.:\-]{1,100}$")


def make_pdf(
    pages: list[list[tuple[str, str]]],
    *,
    header: str | None = None,
    numbers: bool = True,
    toc: list[list] | None = None,
    title: str | None = None,
) -> bytes:
    """Build a PDF. Each page is a list of ("h" | "p" | "b", text) items:
    heading, paragraph or bullet."""
    doc = pymupdf.open()
    for number, items in enumerate(pages, start=1):
        page = doc.new_page()  # A4: 595 x 842
        if header:
            page.insert_text((72, 30), header, fontsize=9)
        y = 90.0
        for kind, text in items:
            if kind == "h":
                page.insert_text((72, y), text, fontsize=22, fontname="hebo")
                y += 40
            elif kind == "b":
                page.insert_text((72, y), "\u2022 " + text, fontsize=11)
                y += 18
            else:
                rect = pymupdf.Rect(72, y, 520, y + 300)
                left = page.insert_textbox(rect, text, fontsize=11)
                y += 300 - left + 14
        if numbers:
            page.insert_text((300, 820), str(number), fontsize=9)
    if toc:
        doc.set_toc(toc)
    if title:
        doc.set_metadata({"title": title})
    return doc.tobytes()


HEADER = "CS201 Data Structures, Fall 2026"


@pytest.fixture
def slides() -> bytes:
    return make_pdf(
        [
            [("h", "Binary Search Trees"), ("b", "Ordering property"), ("p", PARAGRAPH)],
            [("h", "Binary Search Trees (cont.)"), ("p", "Insertion walks down from the root.")],
            [("h", "Hash Tables"), ("p", "Collisions are resolved by chaining or open addressing.")],
            [("h", "Graphs"), ("p", "Breadth-first search uses a queue to find shortest paths.")],
        ],
        header=HEADER,
    )


# --------------------------------------------------------------------------- #
# pdf_processor
# --------------------------------------------------------------------------- #
class TestExtraction:
    def test_reads_pages_and_text(self, slides):
        pdf = extract_pdf(slides, "trees.pdf")
        assert pdf.page_count == 4
        assert pdf.text_pages == 4
        assert pdf.filename == "trees.pdf"
        assert pdf.title == "trees"  # no metadata title: the file name
        all_text = " ".join(b.text for p in pdf.pages for b in p.blocks)
        assert "Collisions are resolved" in all_text

    def test_metadata_title_wins(self):
        pdf = extract_pdf(make_pdf([[("p", PARAGRAPH)]], title="Lecture 3: Trees"), "x.pdf")
        assert pdf.title == "Lecture 3: Trees"

    def test_accepts_a_path(self, slides, tmp_path):
        path = tmp_path / "week3.pdf"
        path.write_bytes(slides)
        pdf = extract_pdf(path)
        assert pdf.filename == "week3.pdf"
        assert pdf.page_count == 4

    def test_windows_style_filename_is_reduced_to_its_name(self, slides):
        assert extract_pdf(slides, "C:\\Users\\me\\week3.pdf").filename == "week3.pdf"

    def test_repeated_header_and_page_numbers_are_removed(self, slides):
        pdf = extract_pdf(slides, "t.pdf")
        text = " ".join(b.text for p in pdf.pages for b in p.blocks)
        assert "Fall 2026" not in text
        assert not any(b.text.strip() in {"1", "2", "3", "4"} for p in pdf.pages for b in p.blocks)
        assert any("Fall 2026" in removed for removed in pdf.removed_boilerplate)

    def test_repeated_slide_titles_are_not_mistaken_for_a_header(self):
        pages = [[("h", "Stacks" if n % 2 else "Queues"), ("p", f"Slide {n} body text.")] for n in range(6)]
        pdf = extract_pdf(make_pdf(pages), "x.pdf")
        titles = [b.text for p in pdf.pages for b in p.blocks if b.size > 15]
        assert len(titles) == 6  # a title on half of the slides is a title, not a header

    def test_heading_sized_banner_on_every_page_is_still_removed(self):
        pages = [[("p", f"Slide {n} body text.")] for n in range(5)]
        data = make_pdf(pages, header=None)
        doc = pymupdf.open(stream=data, filetype="pdf")
        for page in doc:
            page.insert_text((72, 60), "COURSE BANNER", fontsize=20)
        pdf = extract_pdf(doc.tobytes(), "x.pdf")
        assert not any("BANNER" in b.text for p in pdf.pages for b in p.blocks)

    def test_text_that_appears_once_is_kept(self):
        data = make_pdf([[("p", PARAGRAPH)]], header="Only on this page", numbers=False)
        text = " ".join(b.text for b in extract_pdf(data, "x.pdf").pages[0].blocks)
        assert "Only on this page" in text  # one page: nothing is "repeated"

    def test_bullets_become_separate_blocks(self):
        data = make_pdf([[("b", "first point"), ("b", "second point"), ("b", "third point")]])
        texts = [b.text for b in extract_pdf(data, "x.pdf").pages[0].blocks]
        assert len([t for t in texts if "point" in t]) == 3

    def test_ligatures_soft_hyphens_and_spacing_are_normalised(self):
        assert _clean_text("e\ufb03cient \ufb01le") == "efficient file"
        assert _clean_text("recur\xadsion   and\t\x07more") == "recursion and more"

    def test_hyphenated_line_breaks_are_repaired(self):
        assert _join_lines(["a recur-", "sion step"]) == "a recursion step"
        assert _join_lines(["well-", "Known"]) == "well- Known"  # capital: a real hyphen
        assert _join_lines(["one", "two"]) == "one two"


class TestHeadings:
    @staticmethod
    def block(text, size=11.0, bold=False, lines=1):
        return Block(text=text, size=size, bold=bold, lines=lines, y0=100, y1=120)

    def test_larger_text_is_a_heading(self):
        assert is_heading(self.block("Hash Tables", size=22), body_size=11)

    def test_bold_short_line_is_a_heading(self):
        assert is_heading(self.block("Collision handling", bold=True), body_size=11)

    @pytest.mark.parametrize(
        "text",
        ["This is a sentence that ends with a full stop.", "12", "Why do we need this?", "\u2022 a bullet"],
    )
    def test_sentences_numbers_and_bullets_are_not_headings(self, text):
        assert not is_heading(self.block(text, size=22), body_size=11)

    def test_long_text_is_not_a_heading(self):
        assert not is_heading(self.block("word " * 30, size=22), body_size=11)

    def test_same_size_plain_text_is_not_a_heading(self):
        assert not is_heading(self.block("Plain body line"), body_size=11)


class TestErrors:
    @pytest.mark.parametrize(
        ("data", "reason"),
        [
            (b"", "empty"),
            (b"just some text, not a pdf", "not_pdf"),
            (b"%PDF-1.7\nthis is not really a pdf", "corrupt"),
        ],
    )
    def test_bad_input(self, data, reason):
        with pytest.raises(PDFProcessingError) as error:
            extract_pdf(data, "bad.pdf")
        assert error.value.reason == reason
        assert isinstance(error.value, ValueError)

    def test_locked_pdf(self):
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 100), "secret", fontsize=11)
        locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
        with pytest.raises(PDFProcessingError) as error:
            extract_pdf(locked, "locked.pdf")
        assert error.value.reason == "locked"

    def test_pdf_without_a_text_layer_explains_ocr(self):
        doc = pymupdf.open()
        doc.new_page().draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0.5, 0.5, 0.5))  # image-like
        doc.new_page()
        with pytest.raises(PDFProcessingError, match="OCR") as error:
            extract_pdf(doc.tobytes(), "scan.pdf")
        assert error.value.reason == "no_text"

    def test_missing_file(self, tmp_path):
        with pytest.raises(PDFProcessingError) as error:
            extract_pdf(tmp_path / "nope.pdf")
        assert error.value.reason == "corrupt"

    def test_page_without_text_is_skipped_not_fatal(self):
        doc = pymupdf.open()
        doc.new_page()  # blank page
        doc.new_page().insert_text((72, 100), "Real content on page two.", fontsize=11)
        pdf = extract_pdf(doc.tobytes(), "x.pdf")
        assert (pdf.page_count, pdf.text_pages) == (2, 1)


# --------------------------------------------------------------------------- #
# text_chunker
# --------------------------------------------------------------------------- #
class TestChunkContract:
    def test_returns_valid_lecture_chunks(self, slides):
        chunks = chunk_lecture(slides, "lec3", filename="trees.pdf")
        assert chunks
        assert all(isinstance(c, LectureChunk) for c in chunks)
        assert {c.lecture_id for c in chunks} == {"lec3"}
        assert {c.source for c in chunks} == {"trees.pdf"}

    def test_ids_are_unique_and_safe(self, slides):
        ids = [c.chunk_id for c in chunk_lecture(slides)]
        assert len(ids) == len(set(ids))
        assert all(SAFE_ID.match(i) for i in ids)

    def test_pages_are_valid_and_in_lecture_order(self, slides):
        pages = [c.page for c in chunk_lecture(slides)]
        assert pages == sorted(pages)
        assert min(pages) >= 1 and max(pages) <= 4

    def test_default_lecture_id_is_stable_for_the_same_file(self, slides):
        first = chunk_lecture(slides)[0].lecture_id
        assert first == chunk_lecture(slides)[0].lecture_id
        assert len(first) == 16

    def test_id_prefix(self, slides):
        assert chunk_lecture(slides, id_prefix="lec3-")[0].chunk_id.startswith("lec3-p1-c")

    def test_every_chunk_has_a_topic(self, slides):
        assert all(c.topic for c in chunk_lecture(slides))

    def test_headings_become_topics_and_cont_is_merged(self, slides):
        chunks = chunk_lecture(slides)
        assert lecture_topics(chunks) == ["Binary Search Trees", "Hash Tables", "Graphs"]
        assert {c.page for c in chunks if c.topic == "Binary Search Trees"} == {1, 2}

    def test_topic_text_is_at_the_start_of_its_first_chunk(self, slides):
        first = chunk_lecture(slides)[0]
        assert first.text.startswith("Binary Search Trees")

    def test_works_with_role_1_helpers(self, slides):
        chunks = chunk_lecture(slides)
        trees = chunks_for_topics(chunks, "  binary search TREES ")
        assert trees and all(c.topic == "Binary Search Trees" for c in trees)
        prepared = prepare_grounded_request("Summarise.", chunks, "Go.")
        assert set(prepared.context.included_ids) == {c.chunk_id for c in chunks}


class TestSplitting:
    def test_long_paragraph_is_split_within_the_limit(self):
        data = make_pdf([[("h", "Trees"), ("p", PARAGRAPH * 3)]])
        chunks = chunk_lecture(data, max_chars=400, overlap_chars=60)
        assert len(chunks) > 2
        assert all(len(c.text) <= 400 for c in chunks)
        assert {c.topic for c in chunks} == {"Trees"}
        assert [c.chunk_id for c in chunks] == [f"p1-c{i}" for i in range(1, len(chunks) + 1)]

    def test_consecutive_chunks_overlap(self):
        data = make_pdf([[("h", "Trees"), ("p", PARAGRAPH * 3)]])
        chunks = chunk_lecture(data, max_chars=400, overlap_chars=100)
        for before, after in zip(chunks, chunks[1:]):
            tail = before.text.split("\n")[-1].split(". ")[-1]
            assert tail[:20] in after.text, "each chunk should repeat the end of the previous one"

    def test_no_overlap_when_disabled(self):
        data = make_pdf([[("h", "Trees"), ("p", PARAGRAPH * 3)]])
        chunks = chunk_lecture(data, max_chars=400, overlap_chars=0)
        joined = " ".join(c.text for c in chunks)
        assert joined.count("Searching starts at the root") == 3  # three copies in, three out

    def test_chunks_do_not_cross_pages(self):
        data = make_pdf([[("h", "A"), ("p", "First page text.")], [("p", "Second page text.")]])
        chunks = chunk_lecture(data)
        assert [(c.page, "Second" in c.text) for c in chunks] == [(1, False), (2, True)]

    def test_topic_carries_over_to_a_page_without_a_heading(self):
        data = make_pdf([[("h", "Sorting"), ("p", "Quicksort picks a pivot.")], [("p", "Mergesort splits in half.")]])
        assert [c.topic for c in chunk_lecture(data)] == ["Sorting", "Sorting"]

    def test_title_only_slide_creates_no_chunk(self):
        data = make_pdf([[("h", "Agenda")], [("h", "Trees"), ("p", "Content here.")]])
        chunks = chunk_lecture(data)
        assert [(c.page, c.topic) for c in chunks] == [(2, "Trees")]

    def test_subtitle_under_a_heading_is_kept_as_text(self):
        data = make_pdf([[("h", "Chapter 3"), ("h", "Binary trees"), ("p", "Content here.")]])
        (chunk,) = chunk_lecture(data)
        assert chunk.topic == "Chapter 3"
        assert "Binary trees" in chunk.text


class TestTopicFallbacks:
    def test_bookmarks_are_used_when_text_has_no_headings(self):
        data = make_pdf(
            [[("p", "Intro text for the course.")], [("p", "Tree text.")], [("p", "More tree text.")]],
            toc=[[1, "Introduction", 1], [1, "Trees", 2]],
        )
        assert [c.topic for c in chunk_lecture(data)] == ["Introduction", "Trees", "Trees"]

    def test_pages_are_grouped_when_there_is_no_structure(self):
        data = make_pdf([[("p", f"Plain text on page {n}.")] for n in range(1, 8)], title="Notes")
        topics = [c.topic for c in chunk_lecture(data, pages_per_topic=3)]
        assert topics == [
            "Notes, pages 1-3", "Notes, pages 1-3", "Notes, pages 1-3",
            "Notes, pages 4-6", "Notes, pages 4-6", "Notes, pages 4-6",
            "Notes, page 7",
        ]

    def test_long_heading_is_trimmed_to_a_valid_topic(self):
        data = make_pdf([[("h", "Considerations on the " + "very " * 14 + "long title"), ("p", "Body.")]])
        (chunk,) = chunk_lecture(data)
        assert 0 < len(chunk.topic) <= 90


class TestOptions:
    @pytest.mark.parametrize(
        "options",
        [{"max_chars": 50}, {"overlap_chars": 600}, {"overlap_chars": -1}, {"pages_per_topic": 0}],
    )
    def test_invalid_options(self, slides, options):
        with pytest.raises(ValueError):
            chunk_pdf(extract_pdf(slides, "t.pdf"), **options)

    def test_errors_propagate_from_extraction(self):
        with pytest.raises(PDFProcessingError):
            chunk_lecture(b"")
