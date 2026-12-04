"""Ethics slide layouts and adaptive plans reproduced from the team's review."""
from __future__ import annotations

import json

import pymupdf
import pytest

from src.llm_service import LLMNotInMaterialError
from src.pdf_processor import extract_pdf
from src.personalization import PersonalizationEngine, StudentProfile
from src.prompts import NOT_IN_MATERIAL_JSON, lecture_topics
from src.question_validator import QuizValidationError
from src.quiz_generator import _allocate_short_answers, generate_quiz, question_sources
from src.schemas import LectureChunk
from src.text_chunker import chunk_pdf
from tests.test_gemini_backend import make_gemini_service, ok_body
from ui.components import diagnostic
from ui.lecture import read_lecture
from ui.study import new_practice


# These sentences also appear in the team's archived Ethics validation cases.
FACTS = {
    "Honesty and Integrity": ("Engineers must uphold the highest standards of honesty and integrity.",
                             "What standards must engineers uphold?", "Honesty and integrity"),
    "Confidentiality": ("This includes protecting intellectual property and personal data.",
                        "What must engineers protect under confidentiality?", "Intellectual property and personal data"),
    "Sustainability": ("Engineers should consider the environmental impact of their work.",
                       "What impact should engineers consider?", "Environmental impact"),
    "Institutional Review Boards": ("IRBs are committees that review and monitor research involving human subjects "
                                   "to ensure ethical standards are met.",
                                   "Who reviews research involving human subjects?", "IRBs"),
}
COMMUNICATION = ("This includes being truthful in all professional communications, avoiding deception, "
                 "and taking steps to prevent or report corrupt practices.")


@pytest.fixture(scope="module")
def ethics_pdf():
    with pymupdf.open() as doc:
        # PowerPoint writes the body as individual text boxes and sometimes draws
        # the title last. A bold run in a sentence is still part of its evidence.
        first = doc.new_page()
        first.insert_text((48, 139), FACTS["Honesty and Integrity"][0], fontsize=12)
        first.insert_text((48, 164), "This includes being truthful in all professional", fontsize=12)
        first.insert_text((48, 181), "communications, avoiding deception, and taking steps", fontsize=12, fontname="hebo")
        first.insert_text((48, 198), "to prevent or report corrupt practices.", fontsize=12)
        first.insert_text((48, 90), "1. Honesty and Integrity", fontsize=22, fontname="hebo")

        second = doc.new_page()
        second.insert_text((48, 90), "4.", fontsize=22, fontname="hebo")
        second.insert_text((78, 90), "Confidentiality", fontsize=22, fontname="hebo")
        second.insert_text((48, 140), "Engineers must respect the confidentiality of information obtained", fontsize=11)
        second.insert_text((48, 156), "in the course of their professional duties.", fontsize=11)
        second.insert_text((48, 181), FACTS["Confidentiality"][0], fontsize=11)

        # The numbered label and the start of the first sentence share a box.
        third = doc.new_page()
        third.insert_text((48, 100), "7. Sustainability: Engineers should consider the environmental", fontsize=12)
        third.insert_text((64, 118), "impact of their work.", fontsize=12)
        third.insert_text((64, 147), "This involves minimizing waste, conserving resources, and designing", fontsize=12)
        third.insert_text((64, 164), "solutions that are environmentally friendly.", fontsize=12)

        fourth = doc.new_page()
        fourth.insert_textbox(pymupdf.Rect(48, 90, 560, 300),
                              "8. Institutional Review Boards\n" + FACTS["Institutional Review Boards"][0],
                              fontsize=12)
        return doc.tobytes()


def test_numbered_ethics_headings_own_their_complete_evidence(ethics_pdf):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    assert lecture_topics(lecture.chunks) == list(FACTS)
    for page, (topic, (fact, _, _)) in enumerate(FACTS.items(), 1):
        assert any(c.page == page and c.topic == topic and fact in c.text for c in lecture.chunks)
    assert any(COMMUNICATION in c.text and c.topic == "Honesty and Integrity" for c in lecture.chunks)
    assert all(len(c.text.split()) > 1 for c in lecture.chunks)


def test_wrapped_sentence_moves_whole_to_the_next_passage():
    prefix = "Engineers review the professional code and its principles before selecting a response. "
    first, second = COMMUNICATION.split(" avoiding", 1)
    with pymupdf.open() as doc:
        page = doc.new_page(width=880, height=600)
        page.insert_text((42, 65), "1. Honesty and Integrity", fontsize=22)
        page.insert_text((42, 119), prefix.strip(), fontsize=11)
        page.insert_text((42, 142), first, fontsize=11)
        page.insert_text((42, 158), "avoiding" + second, fontsize=11, fontname="hebo")
        passages = chunk_pdf(extract_pdf(doc.tobytes(), "ethics.pdf"), max_chars=200)
    assert len(passages) >= 2
    assert any(COMMUNICATION in c.text for c in passages)
    assert {c.topic for c in passages} == {"Honesty and Integrity"}
    assert all(len(c.text) <= 200 for c in passages)


def test_numbered_procedural_steps_stay_in_their_own_slide():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((45, 80), "Risk assessment", fontsize=24)
        for i, text in enumerate(["1. Identify risks.", "2. Record the impact: use the project register.",
                                  "3. Review risks. Escalate: inform the project board."]):
            page.insert_text((45, 125 + 25 * i), text, fontsize=12)
        chunk, = read_lecture("project-management.pdf", doc.tobytes()).chunks
    assert chunk.topic == "Risk assessment" and "1. Identify risks." in chunk.text
    assert "2. Record the impact: use the project register." in chunk.text
    assert "3. Review risks. Escalate: inform the project board." in chunk.text


def test_wrapped_bookmark_with_no_body_supplies_no_quiz_evidence():
    with pymupdf.open() as doc:
        overview = doc.new_page()
        overview.insert_text((46, 80), "Research methods", fontsize=22)
        overview.insert_text((46, 130), "Methods describe how observations are collected.", fontsize=14)
        title_only = doc.new_page()
        title_only.insert_text((46, 120), "Where we", fontsize=26)
        title_only.insert_text((46, 149), "are?", fontsize=26.1)
        doc.set_toc([[1, "Research methods", 1], [1, "Where we are?", 2]])
        lecture = read_lecture("seminar.pdf", doc.tobytes())
    assert [(c.page, c.topic) for c in lecture.chunks] == [(1, "Research methods")]


def test_plain_lowercase_titles_separated_from_their_paragraphs_still_work():
    with pymupdf.open() as doc:
        for topic in ("data quality", "study design"):
            page = doc.new_page()
            page.insert_text((46, 80), topic, fontsize=13)
            page.insert_text((46, 141), "The lecture gives examples and explains the approach.", fontsize=13)
        lecture = read_lecture("seminar.pdf", doc.tobytes())
    assert lecture_topics(lecture.chunks) == ["data quality", "study design"]


def test_numbered_plain_heading_keeps_a_hyphenated_word_in_its_source():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(45, 70, 540, 300),
                            "8) Clinical Review\nResearch requires inde-\npendent oversight.", fontsize=12)
        chunk, = read_lecture("ethics.pdf", doc.tobytes()).chunks
    assert chunk.topic == "Clinical Review"
    assert "Research requires independent oversight." in chunk.text


def test_bookmarked_inline_heading_keeps_evidence_with_its_topic():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((48, 91), "4. Confidentiality: Engineers must respect the confidentiality", fontsize=12)
        page.insert_text((61, 108), "of information obtained in the course of their professional duties.", fontsize=12)
        next_page = doc.new_page()
        next_page.insert_text((48, 91), "(5) Who reviews research?", fontsize=20)
        next_page.insert_text((48, 155), "Boards review research involving human subjects.", fontsize=12)
        doc.set_toc([[1, "Confidentiality", 1]])
        lecture = read_lecture("ethics.pdf", doc.tobytes())
    first, second = lecture.chunks
    assert first.topic == "Confidentiality" and second.topic == "Who reviews research?"
    assert "respect the confidentiality of information obtained" in first.text


def test_project_management_quiz_still_accepts_the_recorded_pmp_evidence():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((46, 80), "3. Exam Structure", fontsize=20, fontname="hebo")
        page.insert_text((46, 136), "180 questions", fontsize=12)
        page.insert_text((46, 160), "Covers threedomains: People, Process and Business Environment", fontsize=12)
        lecture = read_lecture("project-management.pdf", doc.tobytes())
    plan = PersonalizationEngine().plan_next_quiz(StudentProfile("pmp"), lecture_topics(lecture.chunks), num_questions=1)
    chunk, = lecture.chunks
    question = {
        "question_id": "q1", "topic": "Exam Structure", "difficulty": plan.difficulty.value,
        "question_type": "mcq", "question": f"How many domains does the PMP exam structure cover? [{chunk.chunk_id}]",
        "correct_answer": "Three domains", "options": ["Two domains", "Three domains", "Four domains", "Six domains"],
        "cited_chunks": [chunk.chunk_id], "question_evidence": "Covers threedomains", "answer_evidence": "Covers threedomains",
    }
    service, transport, _ = make_gemini_service([(200, ok_body(json.dumps({"questions": [question]})))])
    result = generate_quiz(plan, lecture.chunks, service=service)
    assert question_sources(result.questions[0], lecture.chunks, result.context) == [chunk]
    assert len(transport.requests) == 1


def _practice_history(lecture, score):
    engine = PersonalizationEngine()
    profile = StudentProfile("ethics-review")
    initial = engine.plan_next_quiz(profile, lecture_topics(lecture.chunks), lecture_id=lecture.lecture_id)
    answers = [{"question_id": f"{topic}-{i}", "topic": topic, "score": score}
               for topic, count in initial.topic_allocation.items() for i in range(count)]
    engine.record_attempt(profile, answers, initial.difficulty, lecture_id=lecture.lecture_id)
    return profile, engine.plan_next_quiz(profile, lecture_topics(lecture.chunks), lecture_id=lecture.lecture_id)


def _quiz_response(lecture, plan):
    short = _allocate_short_answers(plan, 2)
    questions = []
    for topic, count in plan.topic_allocation.items():
        fact, question, answer = FACTS[topic]
        source = next(c for c in lecture.chunks if c.topic == topic and fact in c.text)
        for i in range(count):
            kind = "short" if i < short[topic] else "mcq"
            questions.append({
                "question_id": f"q{len(questions) + 1}", "topic": topic, "difficulty": plan.difficulty.value,
                "question_type": kind, "question": f"{question} [{source.chunk_id}]",
                "options": [] if kind == "short" else [answer, "Calendar dates", "Office supplies", "Travel budgets"],
                "correct_answer": answer, "cited_chunks": [source.chunk_id], "question_evidence": fact,
                "answer_evidence": fact,
            })
    return questions


@pytest.mark.parametrize("score", [0, 0.2, 0.4, 0.6, 0.8, 1.0])
def test_natural_adaptive_plan_recovers_covered_material(ethics_pdf, score):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    profile, plan = _practice_history(lecture, score)
    questions = _quiz_response(lecture, plan)
    service, transport, _ = make_gemini_service([
        (200, ok_body(NOT_IN_MATERIAL_JSON)), (200, ok_body(json.dumps({"questions": questions}))),
    ], validation_retries=1)
    practice = new_practice(lecture, profile, service=service)
    assert practice.plan == plan and len(practice.generated.questions) == plan.num_questions
    assert all(question_sources(q, lecture.chunks, practice.generated.context) for q in practice.generated.questions)
    assert len(transport.requests) == 2
    first, second = [transport.body(i)["contents"][0]["parts"][0]["text"].rsplit("Student input:\n", 1)
                     for i in range(2)]
    assert first[0] == second[0]
    original, retry = json.loads(first[1]), json.loads(second[1])
    hints = retry.pop("evidence_by_topic")
    assert original == retry and "reason" not in original
    assert original["topic_allocation"] == plan.topic_allocation
    assert set(hints) == set(plan.topic_allocation)
    sources = {c.chunk_id: c for c in practice.generated.context.included}
    for topic, examples in hints.items():
        assert examples
        for hint in examples:
            source = sources[hint["chunk_id"]]
            assert source.topic == topic and hint["quote"] in source.text


def test_second_refusal_keeps_the_saved_quiz_history(ethics_pdf):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    profile, _ = _practice_history(lecture, 0)
    before = profile.to_dict()
    service, transport, _ = make_gemini_service([(200, ok_body(NOT_IN_MATERIAL_JSON))] * 2, validation_retries=3)
    with pytest.raises(LLMNotInMaterialError) as error:
        new_practice(lecture, profile, service=service)
    assert "adaptive quiz" in diagnostic(error.value).lower()
    assert len(transport.requests) == 2 and profile.to_dict() == before


def test_refusal_on_first_quiz_of_another_lecture_is_not_retried(ethics_pdf):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    profile = StudentProfile("new-lecture")
    PersonalizationEngine().record_attempt(
        profile, [{"question_id": "1", "topic": "Other", "score": 1}], "medium", lecture_id="other-lecture",
    )
    service, transport, _ = make_gemini_service([(200, ok_body(NOT_IN_MATERIAL_JSON))], validation_retries=2)
    with pytest.raises(LLMNotInMaterialError) as error:
        new_practice(lecture, profile, service=service)
    assert "adaptive quiz" not in diagnostic(error.value).lower()
    assert len(transport.requests) == 1


@pytest.mark.parametrize("retry_budget, missing_evidence", [(0, False), (2, True)])
def test_adaptive_refusal_needs_both_retry_budget_and_evidence(ethics_pdf, retry_budget, missing_evidence):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    _, plan = _practice_history(lecture, 0)
    chunks = list(lecture.chunks)
    if missing_evidence:
        topic = next(iter(plan.topic_allocation))
        chunks = [c for c in chunks if c.topic != topic]
        chunks.append(LectureChunk(chunk_id="label", topic=topic, text="What should a student know about this topic?"))
    service, transport, _ = make_gemini_service([(200, ok_body(NOT_IN_MATERIAL_JSON))], validation_retries=retry_budget)
    with pytest.raises(LLMNotInMaterialError):
        generate_quiz(plan, chunks, adaptive=True, service=service)
    assert len(transport.requests) == 1


def test_retried_adaptive_quiz_still_requires_original_source_evidence(ethics_pdf):
    lecture = read_lecture("ethics.pdf", ethics_pdf)
    profile, plan = _practice_history(lecture, 0)
    questions = _quiz_response(lecture, plan)
    questions[0]["cited_chunks"] = ["p99-c9"]
    questions[0]["answer_evidence"] = "A fabricated claim."
    service, transport, _ = make_gemini_service([
        (200, ok_body(NOT_IN_MATERIAL_JSON)), (200, ok_body(json.dumps({"questions": questions}))),
    ], validation_retries=1)
    with pytest.raises(QuizValidationError):
        new_practice(lecture, profile, service=service)
    assert len(transport.requests) == 2
