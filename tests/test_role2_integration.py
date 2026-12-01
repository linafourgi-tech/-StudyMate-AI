"""Role 2 output used by the other roles: PDF -> chunks -> plan -> quiz -> grading -> dashboard.

The chunks come from a real (generated) PDF processed by ``chunk_lecture``.
Quiz questions are written by hand, because model replies are not under test;
everything else is the production code of Roles 1, 3, 4 and 5.
"""

from __future__ import annotations

import json

import pytest

from src.analytics import dashboard_data
from src.answer_evaluator import evaluate_quiz
from src.grounding import validate_citations
from src.personalization import PersonalizationEngine, StudentProfile
from src.prompts import chunks_for_topics, lecture_topics, prepare_grounded_request
from src.question_validator import validate_quiz
from src.quiz_generator import make_quiz_schema
from src.retriever import retrieve
from src.text_chunker import chunk_lecture
from tests.test_pdf_processing import make_pdf

LECTURE = {
    "Stacks": dict(
        text="A stack follows LIFO: the last item added is the first item removed. LIFO means last in, first out.",
        question="Which access rule does a stack follow?",
        options=["LIFO", "FIFO", "Random order", "No order"],
        correct="LIFO",
        question_evidence="A stack follows LIFO",
        answer_evidence="LIFO means last in, first out.",
    ),
    "Queues": dict(
        text="A queue follows FIFO: the first item added is the first item removed. FIFO means first in, first out.",
        question="Which access rule does a queue follow?",
        options=["FIFO", "LIFO", "Random order", "No order"],
        correct="FIFO",
        question_evidence="A queue follows FIFO",
        answer_evidence="FIFO means first in, first out.",
    ),
    "Hash Tables": dict(
        text="A hash table maps keys to buckets. Collisions are resolved by chaining or open addressing.",
        question="What does a hash table map keys to?",
        options=["buckets", "stacks", "queues", "trees"],
        correct="buckets",
        question_evidence="A hash table maps keys to buckets",
        answer_evidence="A hash table maps keys to buckets.",
    ),
}


@pytest.fixture(scope="module")
def chunks():
    pdf = make_pdf(
        [[("h", topic), ("p", spec["text"])] for topic, spec in LECTURE.items()],
        header="CS201 Data Structures, Fall 2026",
    )
    return chunk_lecture(pdf, "lec3", filename="lecture3.pdf")


def test_topics_are_the_slide_titles_not_the_page_header(chunks):
    assert lecture_topics(chunks) == ["Stacks", "Queues", "Hash Tables"]


def test_quiz_pipeline_accepts_role_2_chunks(chunks):
    engine, profile = PersonalizationEngine(), StudentProfile("student-1")
    topics = lecture_topics(chunks)
    plan = engine.plan_next_quiz(profile, available_topics=topics, num_questions=3)
    assert plan.topic_allocation and set(plan.topic_allocation) <= set(topics)

    # Role 3: the planned topics select chunks, a grounded request is built from them.
    quiz_chunks = chunks_for_topics(chunks, plan.topic_allocation)
    prepared = prepare_grounded_request(
        "Generate a quiz.", quiz_chunks, json.dumps(plan.to_dict()),
        response_format="json", max_output_tokens=3000, on_overflow="error",
    )
    assert prepared.context.is_complete

    questions = []
    for topic, count in plan.topic_allocation.items():
        spec = LECTURE[topic]
        chunk = chunks_for_topics(chunks, topic)[0]
        for i in range(count):
            questions.append({
                "question_id": f"{topic[:2].lower()}{i + 1}",
                "topic": topic,
                "difficulty": plan.difficulty.value,
                "question_type": "mcq",
                "question": f"{spec['question']} [{chunk.chunk_id}]",
                "options": spec["options"],
                "correct_answer": spec["correct"],
                "cited_chunks": [chunk.chunk_id],
                "question_evidence": spec["question_evidence"],
                "answer_evidence": spec["answer_evidence"],
            })
    quiz = make_quiz_schema(plan)(questions=questions)
    issues = validate_quiz(
        quiz, plan, prepared.context,
        expected_short_answer_count=0,
        expected_type_distribution={t: {"mcq": n, "short": 0} for t, n in plan.topic_allocation.items()},
    )
    assert issues == [], [(i.code, i.question_id) for i in issues]

    # Role 4: multiple-choice grading needs no model call.
    answers = {q.question_id: q.correct_answer for q in quiz.questions}
    outcome = evaluate_quiz(quiz.questions, answers, chunks)
    assert outcome["ungraded"] == []
    assert all(r["score"] == 1.0 for r in outcome["results"])

    # Role 5 and the dashboard (Role 6) accept the results.
    engine.record_attempt(profile, outcome["results"], plan.difficulty, lecture_id="lec3")
    data = dashboard_data(profile, engine, available_topics=topics)
    assert data["total_attempts"] == 1
    assert data["overall_accuracy"] == 1.0


def test_citation_ids_survive_the_prompt_round_trip(chunks):
    prepared = prepare_grounded_request("Answer.", chunks, "What is a stack?")
    first = chunks[0]
    report = validate_citations(f"A stack is LIFO [{first.chunk_id}].", prepared.context)
    assert report.all_valid
    assert report.valid == (first.chunk_id,)


def test_tutor_question_uses_the_retriever(chunks):
    hits = retrieve(chunks, "How are hash collisions resolved?", k=1)
    assert [c.topic for c in hits] == ["Hash Tables"]
    prepared = prepare_grounded_request("Answer from the lecture.", hits, "How are hash collisions resolved?")
    assert prepared.context.included_ids == (hits[0].chunk_id,)
    assert validate_citations(f"By chaining [{hits[0].chunk_id}].", prepared.context).all_valid
