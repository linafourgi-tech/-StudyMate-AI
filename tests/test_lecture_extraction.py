"""Regression tests: PDF text extraction must keep quotable, citable passages.

They reproduce two slides of a real engineering-ethics lecture whose quizzes
failed evidence validation: a two-column comparison table, and a slide longer
than one passage whose sentence was split between two chunks.
"""

from __future__ import annotations

import json
import re

import pymupdf
import pytest

from src.personalization import Difficulty, QuizPlan
from src.prompts import prepare_grounded_request
from src.question_validator import _evidence_is_cited_quote, fill_missing_evidence, validate_quiz
from src.quiz_generator import generate_quiz, make_quiz_schema
from tests.test_llm_service import make_completion, make_service
from ui.lecture import _passages, read_lecture

RIGOUR = ["The thoroughness, consistency,", "and strictness in applying", "methods or standards."]
ACCURACY = ["The degree to which results or", "statements are correct and free", "from error."]
BODIES = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India",
          "Juliett", "Kilo", "Lima"]
STANDARDS = [
    f"{n}. {name} Council develops and publishes standards for its sector, including guidance for "
    f"design, testing, and safe operation of systems in that industry." for n, name in enumerate(BODIES, 1)
] + ["13. ASME provides standards for mechanical engineering, including codes for boilers and "
     "pressure vessels, piping, and mechanical systems."]


def _table_slide(doc: pymupdf.Document) -> None:
    """Two table columns, drawn column by column as PowerPoint exports them."""
    page = doc.new_page()
    page.insert_text((72, 60), "Accuracy vs. Rigour", fontsize=20)
    for x, heading, lines in ((330, "Rigour", RIGOUR), (72, "Accuracy", ACCURACY)):
        page.insert_text((x, 100), heading, fontsize=12)
        for row, line in enumerate(lines):
            page.insert_text((x, 120 + 15 * row), line, fontsize=10)


def _long_slide(doc: pymupdf.Document) -> None:
    page = doc.new_page()
    page.insert_text((40, 40), "Engineering Standards", fontsize=16)
    box = pymupdf.Rect(40, 60, 560, 800)
    assert page.insert_textbox(box, " ".join(STANDARDS), fontsize=8) >= 0


@pytest.fixture(scope="module")
def lecture():
    with pymupdf.open() as doc:
        _table_slide(doc)
        _long_slide(doc)
        data = doc.tobytes()
    return read_lecture("ethics.pdf", data)


def _context(chunks):
    return prepare_grounded_request(
        "Generate a quiz.", list(chunks), "plan", response_format="json", on_overflow="error",
    ).context


def test_table_cells_stay_contiguous_instead_of_interleaving_columns(lecture):
    table = lecture.chunks[0]

    assert " ".join(RIGOUR) in table.text
    assert " ".join(ACCURACY) in table.text
    assert "The degree to which results or The thoroughness" not in table.text


def test_table_cell_quote_is_accepted_but_a_cross_column_splice_is_not(lecture):
    table = lecture.chunks[0]
    context = _context([table])

    assert _evidence_is_cited_quote(" ".join(RIGOUR), {table.chunk_id}, context)
    assert not _evidence_is_cited_quote(
        "The degree to which results or The thoroughness, consistency", {table.chunk_id}, context,
    )


def test_long_slide_is_split_into_passages_at_sentence_ends(lecture):
    passages = [c for c in lecture.chunks if c.page == 2]

    assert len(passages) > 1
    assert all(len(c.text) <= 1100 and c.text.rstrip().endswith(".") for c in passages)
    assert all(not re.search(r"\s\d+\.$", c.text) for c in passages)  # no stranded "7."
    assert all(any(item in c.text for c in passages) for item in STANDARDS)


def test_single_sentence_longer_than_a_passage_is_wrapped_at_word_boundaries():
    sentence = " ".join(["word"] * 400) + "."

    passages = _passages(f"Short opener. {sentence}", width=1100)

    assert passages[0] == "Short opener."
    assert all(len(p) <= 1100 for p in passages)
    assert " ".join(passages[1:]) == sentence


def test_quiz_on_table_and_long_slide_passes_with_verbatim_quotes(lecture):
    table = lecture.chunks[0]
    asme = next(c for c in lecture.chunks if STANDARDS[-1] in c.text)
    topics = {table.topic: 1, asme.topic: 1} if table.topic != asme.topic else {table.topic: 2}
    plan = QuizPlan(difficulty=Difficulty.MEDIUM, focus_topics=list(topics), num_questions=2,
                    reason="Test plan", topic_allocation=topics)
    questions = [
        {"question_id": "q1", "topic": table.topic, "difficulty": "medium", "question_type": "short",
         "question": f"How does the lecture define rigour? [{table.chunk_id}]", "options": [],
         "correct_answer": "The thoroughness, consistency, and strictness in applying methods or standards",
         "cited_chunks": [table.chunk_id],
         "question_evidence": " ".join(RIGOUR), "answer_evidence": " ".join(RIGOUR)},
        {"question_id": "q2", "topic": asme.topic, "difficulty": "medium", "question_type": "mcq",
         "question": f"Which body provides codes for boilers and pressure vessels? [{asme.chunk_id}]",
         "options": ["ASME", "IEEE", "ASTM", "ISO"], "correct_answer": "ASME",
         "cited_chunks": [asme.chunk_id],
         "question_evidence": STANDARDS[-1][4:], "answer_evidence": STANDARDS[-1][4:]},
    ]
    service, _, _ = make_service([make_completion(json.dumps({"questions": questions}))])

    result = generate_quiz(plan, lecture.chunks, service=service, short_answer_count=1)

    assert [q.question_id for q in result.questions] == ["q1", "q2"]


def test_answer_outside_the_cited_passage_is_still_rejected(lecture):
    """A sentence cut by the old chunker left 'ASME' in the uncited chunk; that must still fail."""
    first, second = lecture.chunks[1], lecture.chunks[2]
    plan = QuizPlan(difficulty=Difficulty.MEDIUM, focus_topics=[second.topic], num_questions=1,
                    reason="Test plan", topic_allocation={second.topic: 1})
    context = _context([first, second])
    quiz = make_quiz_schema(plan)(questions=[{
        "question_id": "q1", "topic": second.topic, "difficulty": "medium", "question_type": "short",
        "question": f"Which council is listed first? [{second.chunk_id}]", "options": [],
        "correct_answer": "Alpha Council", "cited_chunks": [second.chunk_id],
        "question_evidence": STANDARDS[0][3:], "answer_evidence": STANDARDS[0][3:],
    }])
    assert STANDARDS[0] in first.text and STANDARDS[0] not in second.text

    fill_missing_evidence(quiz, context)
    codes = {issue.code for issue in validate_quiz(quiz, plan, context)}

    assert "answer_evidence_not_cited" in codes


# --- PR #11 review: Mohammad Bashli's reader findings ---------------------------------

def _pdf(build) -> bytes:
    with pymupdf.open() as doc:
        build(doc)
        return doc.tobytes()


def _score_table(doc: pymupdf.Document) -> None:
    """A Trial | Score table with each cell a separate text object, plus a page footer."""
    page = doc.new_page()
    page.insert_text((72, 60), "Results", fontsize=18)
    for row, (trial, score) in enumerate((("Trial", "Score"), ("Alpha", "12"), ("Beta", "34"))):
        page.insert_text((72, 110 + 20 * row), trial, fontsize=11)
        page.insert_text((250, 110 + 20 * row), score, fontsize=11)
    page.insert_text((300, 820), "1", fontsize=9)


def test_review_numeric_table_cells_survive_while_the_page_footer_is_removed():
    chunk, = read_lecture("scores.pdf", _pdf(_score_table)).chunks

    assert "Alpha 12" in chunk.text and "Beta 34" in chunk.text
    assert not chunk.text.rstrip().endswith(" 1")


def test_review_quiz_citing_a_numeric_table_cell_is_accepted():
    chunk, = read_lecture("scores.pdf", _pdf(_score_table)).chunks
    plan = QuizPlan(difficulty=Difficulty.MEDIUM, focus_topics=[chunk.topic], num_questions=1,
                    reason="Test plan", topic_allocation={chunk.topic: 1})
    question = {
        "question_id": "q1", "topic": chunk.topic, "difficulty": "medium", "question_type": "short",
        "question": f"What score did trial Alpha get in the results? [{chunk.chunk_id}]", "options": [],
        "correct_answer": "12", "cited_chunks": [chunk.chunk_id],
        "question_evidence": "Alpha 12", "answer_evidence": "Alpha 12",
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    result = generate_quiz(plan, [chunk], service=service, short_answer_count=1)

    assert result.questions[0].answer_evidence == "Alpha 12"


def test_review_row_of_bare_number_badges_is_dropped_like_a_footer():
    def badges(doc: pymupdf.Document) -> None:
        page = doc.new_page()
        for column, name in enumerate(("Product", "Process", "Service")):
            x = 72 + 150 * column
            page.insert_text((x, 160), f"{name} innovation improves value.", fontsize=9)
            page.insert_text((x, 130), f"0{column + 1}", fontsize=16)  # drawn after its text

    chunk, = read_lecture("badges.pdf", _pdf(badges)).chunks

    assert not re.search(r"\b0[123]\b", chunk.text)
    assert "Process innovation improves value." in chunk.text


def _bookmarked_slide(doc: pymupdf.Document) -> None:
    """Both paragraphs are drawn first; each heading is placed above its paragraph afterwards."""
    page = doc.new_page()
    page.insert_text((72, 140), "A stack removes the most recently added item first.", fontsize=11)
    page.insert_text((72, 260), "A queue removes the earliest added item first.", fontsize=11)
    page.insert_text((72, 110), "Stacks", fontsize=16)
    page.insert_text((72, 230), "Queues", fontsize=16)
    doc.set_toc([[1, "Stacks", 1], [1, "Queues", 1]])


def test_review_bookmarked_headings_drawn_after_their_text_keep_their_paragraphs():
    chunks = read_lecture("bookmarked.pdf", _pdf(_bookmarked_slide)).chunks

    assert [(c.topic, c.text) for c in chunks] == [
        ("Stacks", "Stacks A stack removes the most recently added item first."),
        ("Queues", "Queues A queue removes the earliest added item first."),
    ]


def test_review_topic_filtered_quiz_keeps_the_bookmarked_source_paragraph():
    from src.prompts import chunks_for_topics

    chunks = read_lecture("bookmarked.pdf", _pdf(_bookmarked_slide)).chunks

    stacks, = chunks_for_topics(chunks, "Stacks")
    assert "most recently added item" in stacks.text


def test_review_numbered_marker_stays_with_its_item_at_a_passage_split():
    def steps(doc: pymupdf.Document) -> None:
        page = doc.new_page()
        for n in range(1, 31):
            page.insert_text(
                (40, 40 + 24 * n),
                f"{n}. Measure the sample at station {n} and record the reading in the logbook",
                fontsize=7,
            )

    passages = [c.text for c in read_lecture("steps.pdf", _pdf(steps)).chunks]

    assert len(passages) > 1
    assert not any(re.search(r"\s\d{1,3}\.$", p) for p in passages)
    for n in range(1, 31):
        assert sum(f"{n}. Measure the sample at station {n} " in p for p in passages) == 1


# --- PR #11 second review (a9bc164): Mohammad Bashli's reader findings ---------------

def _numeric_table(doc: pymupdf.Document, footer_x: float = 300) -> None:
    """Trial | Score headers, all-numeric data rows, separate cell objects, and a footer."""
    page = doc.new_page()
    page.insert_text((72, 60), "Measurements", fontsize=18)
    for row, (trial, score) in enumerate((("Trial", "Score"), ("1", "12"), ("2", "34"))):
        page.insert_text((72, 110 + 20 * row), trial, fontsize=11)
        page.insert_text((250, 110 + 20 * row), score, fontsize=11)
    page.insert_text((footer_x, 820), "3", fontsize=9)


@pytest.mark.parametrize("footer_x", [300, 250])  # also a footer aligned under the Score column
def test_review2_numeric_only_table_rows_survive_while_the_footer_is_removed(footer_x):
    chunk, = read_lecture("measurements.pdf", _pdf(lambda doc: _numeric_table(doc, footer_x))).chunks

    assert "Trial Score 1 12 2 34" in chunk.text
    assert not re.search(r"\b3\b", chunk.text)


@pytest.mark.parametrize("ruled", [True, False])
def test_right_aligned_numeric_columns_remain_citable(ruled):
    def table(doc):
        page = doc.new_page()
        page.insert_text((72, 55), "Measurements", fontsize=16)
        if ruled:
            for x in (72, 212, 352):
                page.draw_line((x, 90), (x, 174))
            for y in (90, 118, 146, 174):
                page.draw_line((72, y), (352, y))
        page.insert_text((80, 110), "Trial", fontsize=11)
        page.insert_text((220, 110), "Score", fontsize=11)
        for y, trial, score in [(137, "1", "12"), (165, "2", "34")]:
            for right, value in [(204, trial), (344, score)]:
                x = right - pymupdf.get_text_length(value, fontsize=11)
                page.insert_text((x, y), value, fontsize=11)
        page.insert_text((344, 810), "1", fontsize=9)

    chunk, = read_lecture("measurements.pdf", _pdf(table)).chunks

    assert chunk.text == "Measurements Trial Score 1 12 2 34"
    assert _evidence_is_cited_quote("1 12", {chunk.chunk_id}, _context([chunk]))


def test_review2_quiz_citing_a_numeric_only_table_row_is_accepted():
    chunk, = read_lecture("measurements.pdf", _pdf(_numeric_table)).chunks
    plan = QuizPlan(difficulty=Difficulty.MEDIUM, focus_topics=[chunk.topic], num_questions=1,
                    reason="Test plan", topic_allocation={chunk.topic: 1})
    question = {
        "question_id": "q1", "topic": chunk.topic, "difficulty": "medium", "question_type": "short",
        "question": f"Which score did trial 1 get in the measurements? [{chunk.chunk_id}]", "options": [],
        "correct_answer": "12", "cited_chunks": [chunk.chunk_id],
        "question_evidence": "Trial Score 1 12", "answer_evidence": "Trial Score 1 12",
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    result = generate_quiz(plan, [chunk], service=service, short_answer_count=1)

    assert result.questions[0].correct_answer == "12"


def test_review2_sentence_final_number_stays_with_its_claim():
    passages = _passages("The maximum score is 120. A second tutor verifies every result.", width=28)

    assert passages[0] == "The maximum score is 120."
    assert all(not p.startswith("120") for p in passages)


def test_review2_sentence_final_number_at_a_full_size_passage_boundary():
    claim, follow = "The maximum score is 120.", "A second tutor verifies every result."
    sentences = []
    while len(" ".join(sentences + [f"Sentence {len(sentences) + 1} describes the grading.", claim])) <= 1100:
        sentences.append(f"Sentence {len(sentences) + 1} describes the grading.")
    body = " ".join(sentences + [claim, follow])

    passages = _passages(body)

    assert passages == [" ".join(sentences + [claim]), follow]


def test_review2_sentence_final_number_at_the_boundary_of_an_extracted_pdf_passage():
    claim, follow = "The maximum score is 120.", "A second tutor verifies every result."
    lines = ["Grading"]
    n = 1
    # Add one-sentence lines until the claim is the last sentence that fits in a passage.
    while len(" ".join(lines + [f"Rule {n} explains how a tutor checks one answer.", claim])) <= 1100:
        lines.append(f"Rule {n} explains how a tutor checks one answer.")
        n += 1
    lines += [claim, follow]
    assert len(" ".join(lines[:-1])) <= 1100 < len(" ".join(lines))

    def page(doc: pymupdf.Document) -> None:
        sheet = doc.new_page()
        for row, line in enumerate(lines):
            sheet.insert_text((40, 30 + 12 * row), line, fontsize=7)

    passages = [c.text for c in read_lecture("rules.pdf", _pdf(page)).chunks]

    assert passages[0].endswith(claim)
    assert passages[1].startswith(follow)


def _titled_page(doc: pymupdf.Document, title: str, body: str) -> None:
    """Single-column page that draws its body first, then the visible title above it."""
    page = doc.new_page()
    page.insert_text((72, 140), body, fontsize=11)
    page.insert_text((72, 100), title, fontsize=20)


def test_review2_visual_titles_are_topics_without_bookmarks():
    def build(doc: pymupdf.Document) -> None:
        _titled_page(doc, "Stacks", "A stack removes the most recently added item first.")
        _titled_page(doc, "Queues", "A queue removes the earliest added item first.")

    chunks = read_lecture("structures.pdf", _pdf(build)).chunks

    assert [(c.topic, c.text) for c in chunks] == [
        ("Stacks", "Stacks A stack removes the most recently added item first."),
        ("Queues", "Queues A queue removes the earliest added item first."),
    ]
    from src.prompts import chunks_for_topics
    assert [c.chunk_id for c in chunks_for_topics(chunks, "Stacks")] == ["p1-c1"]


def test_audit_lone_slide_number_below_a_two_column_block_is_dropped():
    # Ethics slide 19: a margin slide number sits under a text block whose row
    # also holds the right column; that is not a table header.
    def page(doc: pymupdf.Document) -> None:
        sheet = doc.new_page()
        sheet.insert_text((66, 590), "Standards and", fontsize=12)
        sheet.insert_text((260, 590), "ASME provides standards for mechanical engineering.", fontsize=9)
        sheet.insert_text((66, 610), "Organizations", fontsize=12)
        sheet.insert_text((260, 610), "ANSI oversees voluntary consensus standards.", fontsize=9)
        sheet.insert_text((58, 752), "38", fontsize=9)

    chunk, = read_lecture("standards.pdf", _pdf(page)).chunks

    assert "38" not in chunk.text
    assert "ASME provides standards for mechanical engineering." in chunk.text


@pytest.mark.parametrize("slide_bookmarks", [False, True])
def test_late_plain_titles_keep_their_own_pages_and_date_free_topics(slide_bookmarks):
    with pymupdf.open() as doc:
        for title, body in [("Stacks", "Remove the newest item first."), ("Queues", "Remove the oldest item first.")]:
            page = doc.new_page()
            page.insert_text((72, 170), body, fontsize=12)
            page.insert_text((72, 105), f"{title} - 12.11.2026", fontsize=12)
            page.insert_text((72, 60), "Fall 2026", fontsize=12)
        if slide_bookmarks:
            doc.set_toc([[1, "Slide 1: Stacks", 1], [1, "Slide 2: Queues", 2]])
        lecture = read_lecture("notes.pdf", doc.tobytes())

    assert [(c.topic, c.chunk_id) for c in lecture.chunks] == [("Stacks", "p1-c1"), ("Queues", "p2-c1")]
    assert "newest" in lecture.chunks[0].text and "oldest" in lecture.chunks[1].text
    assert all(c.lecture_id == lecture.lecture_id for c in lecture.chunks)


@pytest.mark.parametrize("bookmarked", [False, True])
def test_table_labels_preserve_row_evidence_and_explicit_bookmark_sections(bookmarked):
    with pymupdf.open() as doc:
        page = doc.new_page()
        rows = [(200, 18, "ASME", "Mechanical standards."), (245, 15, "ANSI", "Consensus standards.")]
        for y, size, label, definition in rows:
            page.insert_text((70, y), label, fontsize=size)
            page.insert_text((240, y), definition, fontsize=11)
        if bookmarked:
            doc.set_toc([[1, "ASME", 1], [1, "ANSI", 1]])
        else:
            page.insert_text((70, 120), "Standards bodies", fontsize=18)
            page.insert_text((370, 120), "Course notes.", fontsize=9)
        lecture = read_lecture("lecture.pdf", doc.tobytes())

    if bookmarked:
        assert [(c.topic, c.text) for c in lecture.chunks] == [
            ("ASME", "ASME Mechanical standards."), ("ANSI", "ANSI Consensus standards."),
        ]
    else:
        chunk, = lecture.chunks
        assert chunk.topic == "Standards bodies"
        assert chunk.text.endswith("ASME Mechanical standards. ANSI Consensus standards.")
