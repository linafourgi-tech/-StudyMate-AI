"""Regression tests for Role 3 quiz evidence grounding and recovery."""

from __future__ import annotations

import json

import pytest

from src.personalization import Difficulty, QuizPlan
from src.prompts import prepare_grounded_request
from src.question_validator import (
    QuizValidationError, _evidence_is_cited_quote, fill_missing_evidence, validate_quiz,
)
from src.quiz_generator import generate_quiz, make_quiz_schema
from src.schemas import LectureChunk
from tests.test_llm_service import make_completion, make_service
from tests.test_quiz_generator import CHUNKS, PLAN, TYPE_DISTRIBUTION, _context, _question, _quiz


def _questions():
    return [_question("q1", "Stacks", "mcq"), _question("q2", "Stacks", "short"),
            _question("q3", "Queues", "mcq"), _question("q4", "Queues", "short")]


def _issues_for(quiz, context, question_id="q1"):
    issues = validate_quiz(quiz, PLAN, context, expected_type_distribution=TYPE_DISTRIBUTION)
    return {issue.code for issue in issues if issue.question_id == question_id}


def _single_topic_context(*chunks):
    plan = QuizPlan(difficulty=Difficulty.MEDIUM, focus_topics=["T"], num_questions=1,
                    reason="Test plan", topic_allocation={"T": 1})
    context = prepare_grounded_request(
        "Generate a quiz.", list(chunks), json.dumps(plan.to_dict()),
        response_format="json", on_overflow="error",
    ).context
    return plan, context


def _chunk(chunk_id, text, page=1, topic="T"):
    return LectureChunk(chunk_id=chunk_id, text=text, page=page, topic=topic, source="lecture.pdf")


def _single_question(plan, **fields):
    question = {
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "short",
        "options": [], **fields,
    }
    return make_quiz_schema(plan)(questions=[question])


# --- Formatting differences between the PDF text and the model's quote -------------

@pytest.mark.parametrize(("source", "evidence"), [
    ("Inser- tion sort is efficient for small inputs.", "Insertion sort is efficient for small inputs."),
    ("The worst case is O(n²) comparisons.", "The worst case is O(n^2) comparisons."),
    ("The naïve version needs extra memory.", "The naive version needs extra memory."),
    ("An eﬃcient ﬁlter runs ﬁrst.", "An efficient filter runs first."),
    ("A stack – a LIFO list – grows upwards.", "A stack - a LIFO list - grows upwards"),
    ("The “in-place” property saves memory.", 'The "in-place" property saves memory.'),
    ("Merge sort is stable.", "Merge sort is stable. [p1-c1]"),
    ("A stack stores items in LIFO order and pops the newest one.",
     "A stack stores items ... pops the newest one."),
])
def test_accepts_verbatim_quote_despite_pdf_formatting_differences(source, evidence):
    _, context = _single_topic_context(_chunk("p1-c1", source))

    assert _evidence_is_cited_quote(evidence, {"p1-c1"}, context)


@pytest.mark.parametrize("text", [
    "Очередь хранит элементы в порядке FIFO.",
    "المكدس هو بنية بيانات خطية",
    "Une pile stocke les éléments selon l'ordre LIFO.",
])
def test_accepts_verbatim_quote_in_non_latin_and_accented_scripts(text):
    plan, context = _single_topic_context(_chunk("p1-c1", text))
    quiz = _single_question(
        plan, question=f"{text} ? [p1-c1]", correct_answer=text,
        cited_chunks=["p1-c1"], question_evidence=text, answer_evidence=text,
    )

    assert validate_quiz(quiz, plan, context) == []


def test_accepts_quote_split_by_the_pdf_chunker_across_cited_adjacent_chunks():
    first = _chunk("p4-c1", "A comparison sort cannot beat n log n, which is proven with a")
    second = _chunk("p4-c2", "decision tree argument over all orderings.")
    _, context = _single_topic_context(first, second)
    quote = "which is proven with a decision tree argument"

    assert _evidence_is_cited_quote(quote, {"p4-c1", "p4-c2"}, context)
    assert not _evidence_is_cited_quote(quote, {"p4-c1"}, context)


# --- Invalid evidence stays invalid ---------------------------------------------------

@pytest.mark.parametrize("evidence", [
    "A binary tree has at most two children.",   # not in the lecture
    "A stack follows FIFO",                      # one word changed
    "the last item removed is the first item added",  # words reordered
    "tack follows LIFO",                         # starts mid-word
    "LIFO",                                      # too short to be a quote
    "A stack follows LIFO [x]",                  # unknown bracket is part of the quote
])
def test_rejects_evidence_that_is_not_a_quote_of_the_cited_chunk(evidence):
    assert not _evidence_is_cited_quote(evidence, {"stack-p1"}, _context())


def test_rejects_quote_from_an_included_chunk_that_was_not_cited():
    assert not _evidence_is_cited_quote("A queue follows FIFO", {"stack-p1"}, _context())


def test_recovery_never_copies_evidence_from_uncited_chunks():
    questions = _questions()
    questions[0]["answer_evidence"] = "Invented support for the answer."
    questions[0]["correct_answer"] = "FIFO"
    questions[0]["options"] = ["LIFO", "FIFO", "Random order", "No order"]
    quiz = _quiz(questions=questions)
    context = _context()

    fill_missing_evidence(quiz, context)

    # FIFO is only supported by the uncited queue chunk, so nothing is recovered.
    assert quiz.questions[0].answer_evidence == "Invented support for the answer."
    assert "answer_evidence_not_cited" in _issues_for(quiz, context)


# --- Recovery of altered quotes ----------------------------------------------------------

def test_recovers_altered_quotes_from_the_cited_chunk_when_they_support_the_answer():
    questions = _questions()
    questions[0]["question_evidence"] = "Stacks are LIFO structures."
    questions[0]["answer_evidence"] = "Stacks work last-in-first-out (LIFO) [stack-p1]."
    quiz = _quiz(questions=questions)
    context = _context()

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].question_evidence in CHUNKS[0].text
    assert quiz.questions[0].answer_evidence in CHUNKS[0].text
    assert _issues_for(quiz, context) == set()


def test_paraphrased_question_receives_the_sentence_that_supports_its_answer():
    plan, context = _single_topic_context(
        _chunk("p1-c1", "Hashing maps keys to buckets. A collision occurs when two keys share a bucket."),
    )
    quiz = _single_question(
        plan, question="What happens if two different inputs land in the same slot? [p1-c1]",
        correct_answer="A collision", cited_chunks=["p1-c1"],
        question_evidence="Two inputs landing together is a clash.",
        answer_evidence="",
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == "A collision occurs when two keys share a bucket."
    assert quiz.questions[0].question_evidence == quiz.questions[0].answer_evidence
    assert validate_quiz(quiz, plan, context) == []


def test_recovers_from_slide_bullets_without_returning_the_whole_slide():
    plan, context = _single_topic_context(_chunk(
        "p2-c1", "Queues • Enqueue inserts at the rear • Dequeue removes from the front",
    ))
    quiz = _single_question(
        plan, question="Which operation removes from the front of a queue? [p2-c1]",
        correct_answer="Dequeue", cited_chunks=["p2-c1"],
        question_evidence="Dequeue takes items off the front.",
        answer_evidence="Dequeue takes items off the front.",
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == "Dequeue removes from the front"
    assert validate_quiz(quiz, plan, context) == []


def test_genuine_but_too_short_answer_quote_is_widened_to_the_supporting_sentence():
    text = "Очередь хранит элементы в порядке «первым пришёл — первым ушёл» (FIFO)."
    plan, context = _single_topic_context(_chunk("p2-c1", text))
    quiz = _single_question(
        plan, question="Каков порядок хранения элементов в очереди [p2-c1]?",
        correct_answer="FIFO", cited_chunks=["p2-c1"],
        question_evidence=text, answer_evidence="первым пришёл — первым ушёл",
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == text
    assert validate_quiz(quiz, plan, context) == []


TABLE_SLIDE = (
    "Accuracy vs. Rigour Rigour Accuracy The thoroughness, consistency, and strictness in applying "
    "methods or standards. The degree to which results or statements are correct and free from error. "
    "Definition Using the right process. Getting the right answer. Focus"
)
RIGOUR_ANSWER = ("Using the right process, focusing on the thoroughness, consistency, and strictness "
                 "in applying methods or standards.")


def test_answer_spread_over_table_cells_recovers_an_elided_verbatim_quote():
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question="What is the definition and focus of 'rigour'? [p7-c1]",
        correct_answer=RIGOUR_ANSWER, cited_chunks=["p7-c1"],
        # Gemini spliced two Rigour cells and skipped the Accuracy cell between them.
        question_evidence="Rigour The thoroughness, consistency, and strictness in applying methods or standards.",
        answer_evidence=("The thoroughness, consistency, and strictness in applying methods or standards. "
                         "Definition Using the right process."),
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence.endswith(" ... Getting the right answer. Focus")
    assert all(part.strip() in TABLE_SLIDE for part in quiz.questions[0].answer_evidence.split("..."))
    assert validate_quiz(quiz, plan, context) == []


def test_elided_recovery_never_combines_sentences_from_different_chunks():
    plan, context = _single_topic_context(
        _chunk("p7-c1", "The thoroughness, consistency, and strictness in applying methods or standards."),
        _chunk("p7-c2", "Definition Using the right process."),
    )
    quiz = _single_question(
        plan, question="What is the definition and focus of 'rigour'? [p7-c1] [p7-c2]",
        correct_answer=RIGOUR_ANSWER, cited_chunks=["p7-c1", "p7-c2"],
        question_evidence="Rigour means strict methods.", answer_evidence="Rigour means strict methods.",
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == "Rigour means strict methods."
    assert "answer_evidence_not_cited" in {issue.code for issue in validate_quiz(quiz, plan, context)}


# --- Unsupported answers stay rejected -------------------------------------------------

def test_recovery_ignores_sentences_that_share_only_a_common_word_with_the_answer():
    plan, context = _single_topic_context(_chunk(
        "p19-c2",
        "IEC International Electrotechnical Commission prepares standards for electrical devices. "
        "NFPA develops codes to reduce the risk of fire.",
    ))
    quiz = _single_question(
        plan, question="Which organization publishes standards for materials? [p19-c2]",
        correct_answer="ASTM International", cited_chunks=["p19-c2"],
        question_evidence="ASTM develops and publishes standards for materials.",
        answer_evidence="ASTM develops and publishes standards for materials.",
    )

    fill_missing_evidence(quiz, context)
    codes = {issue.code for issue in validate_quiz(quiz, plan, context)}

    assert quiz.questions[0].answer_evidence == "ASTM develops and publishes standards for materials."
    assert "answer_evidence_not_cited" in codes


def test_unsupported_answer_is_not_given_evidence_and_is_rejected():
    plan, context = _single_topic_context(
        _chunk("p1-c1", "A stack follows LIFO order. Push adds an item to the top."),
    )
    quiz = _single_question(
        plan, question="What is the height of a balanced binary tree? [p1-c1]",
        correct_answer="Logarithmic in the number of nodes", cited_chunks=["p1-c1"],
        question_evidence="Balanced trees have logarithmic height.",
        answer_evidence="Balanced trees have logarithmic height.",
    )

    fill_missing_evidence(quiz, context)
    codes = {issue.code for issue in validate_quiz(quiz, plan, context)}

    assert quiz.questions[0].answer_evidence == "Balanced trees have logarithmic height."
    assert {"question_evidence_not_cited", "answer_evidence_not_cited"} <= codes


def test_genuine_quote_that_does_not_support_the_answer_is_rejected():
    questions = _questions()
    questions[1]["correct_answer"] = "sorted by priority"
    quiz = _quiz(questions=questions)

    assert "answer_unsupported" in _issues_for(quiz, _context(), "q2")


def test_unrelated_question_is_rejected_even_when_its_answer_is_supported():
    questions = _questions()
    questions[0]["question"] = "Which sorting algorithm uses a pivot? [stack-p1]"
    quiz = _quiz(questions=questions)

    assert "question_evidence_mismatch" in _issues_for(quiz, _context(), "q1")


def test_answer_with_an_unsupported_extra_claim_is_rejected():
    questions = _questions()
    questions[1]["correct_answer"] = "LIFO binary"
    questions[1]["answer_evidence"] = "A stack follows LIFO"
    quiz = _quiz(questions=questions)

    assert "answer_unsupported" in _issues_for(quiz, _context(), "q2")


def test_citation_tag_inside_the_answer_does_not_count_against_its_support():
    questions = _questions()
    questions[1]["correct_answer"] = "last in, first out [stack-p1]"
    quiz = _quiz(questions=questions)

    assert _issues_for(quiz, _context(), "q2") == set()


# --- End to end through the shared LLM service ----------------------------------------

def test_generator_accepts_lightly_altered_quotes_by_recovering_cited_text():
    questions = _questions()
    for question in questions:
        question["question_evidence"] = question["question_evidence"].upper() + " [" + question["cited_chunks"][0] + "]"
        question["answer_evidence"] = question["answer_evidence"].replace(",", "") + " … (paraphrased)"
    service, _, _ = make_service([make_completion(json.dumps({"questions": questions}))])

    result = generate_quiz(PLAN, CHUNKS, service=service)

    for question in result.questions:
        source = next(c.text for c in CHUNKS if c.chunk_id == question.cited_chunks[0])
        assert question.answer_evidence in source


def test_generator_still_rejects_answers_the_cited_chunk_does_not_support():
    questions = _questions()
    questions[0]["correct_answer"] = "FIFO"
    questions[0]["answer_evidence"] = "A stack follows FIFO."
    service, _, _ = make_service([make_completion(json.dumps({"questions": questions}))])

    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(PLAN, CHUNKS, service=service)

    assert ("answer_evidence_not_cited", "q1") in {
        (issue.code, issue.question_id) for issue in caught.value.issues
    }


def test_review_rejects_unrelated_question_even_when_answer_is_supported():
    questions = _questions()
    questions[0]["question"] = "Which sorting algorithm uses a pivot? [stack-p1]"
    quiz = _quiz(questions=questions)
    codes = _issues_for(quiz, _context())
    assert "question_evidence_mismatch" in codes


def test_review_rejects_answer_with_unsupported_claim_mixed_with_supported_term():
    questions = _questions()
    questions[1]["correct_answer"] = "LIFO binary"
    questions[1]["answer_evidence"] = "A stack follows LIFO"
    quiz = _quiz(questions=questions)
    codes = _issues_for(quiz, _context(), "q2")
    assert "answer_unsupported" in codes
