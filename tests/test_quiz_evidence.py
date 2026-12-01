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
    # An omission between whole sentences; mid-sentence omissions are rejected
    # (see test_review_elided_quote_cannot_splice_sentences_into_a_new_claim).
    ("A stack stores items in LIFO order. It pops the newest one.",
     "A stack stores items in LIFO order. ... It pops the newest one."),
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
        # Ask about the sentence's subject, so the answer adds words the question does not name.
        plan, question=f"{' '.join(text.split()[:2])} ? [p1-c1]", correct_answer=text,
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

    # The model's own Rigour cells are kept, with the skipped Accuracy cell marked.
    assert quiz.questions[0].answer_evidence == (
        "The thoroughness, consistency, and strictness in applying methods or standards. ... "
        "Definition Using the right process."
    )
    assert all(part.strip() in TABLE_SLIDE for part in quiz.questions[0].answer_evidence.split("..."))
    # Recovery must not borrow the Accuracy column's "Getting the right answer. Focus"
    # to cover "focusing": flattened table text cannot show that cell belongs to Rigour.
    # "focusing" repeats the question's grounded "focus" (the table's row label).
    assert "Getting the right answer" not in quiz.questions[0].answer_evidence
    assert validate_quiz(quiz, plan, context) == []


def test_correctly_worded_table_answer_passes_with_the_models_own_spliced_cells():
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question="What is the definition and focus of 'rigour'? [p7-c1]",
        correct_answer=("The thoroughness, consistency, and strictness in applying methods or "
                        "standards; using the right process."),
        cited_chunks=["p7-c1"],
        question_evidence="Rigour The thoroughness, consistency, and strictness in applying methods or standards.",
        answer_evidence=("The thoroughness, consistency, and strictness in applying methods or standards. "
                         "Definition Using the right process."),
    )

    fill_missing_evidence(quiz, context)

    assert " ... " in quiz.questions[0].answer_evidence
    assert "Getting the right answer" not in quiz.questions[0].answer_evidence
    assert validate_quiz(quiz, plan, context) == []


def test_recovery_never_assembles_cells_the_model_did_not_quote():
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question="What is the focus of rigour? [p7-c1]",
        # Mis-associates Accuracy's focus with Rigour; only cell-picking could "support" it.
        correct_answer="Getting the right answer through strictness in applying methods",
        cited_chunks=["p7-c1"],
        question_evidence="Rigour focuses on getting the right answer.",
        answer_evidence="Rigour focuses on getting the right answer.",
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == "Rigour focuses on getting the right answer."
    assert "answer_evidence_not_cited" in {issue.code for issue in validate_quiz(quiz, plan, context)}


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


# --- Live Gemini false positives from the engineering-ethics lecture ------------------
# Each answer restates its cited evidence with a different word form; the
# all-terms rule must compare stems rather than reject the inflection.

ETHICS_CASES = [
    (
        "Engineers must uphold the highest standards of honesty and integrity. This includes being "
        "truthful in all professional communications, avoiding deception, and taking steps to "
        "prevent or report corrupt practices.",
        "Be truthful in all professional communications, avoid deception, and take steps to "
        "prevent or report corrupt practices.",
        "This includes being truthful in all professional communications, avoiding deception, and "
        "taking steps to prevent or report corrupt practices.",
    ),
    (
        "IRBs are committees that review and monitor research involving human subjects to ensure "
        "ethical standards are met. They play a crucial role in academic and clinical research, "
        "providing oversight and guidance.",
        "IRBs are committees that review and monitor research involving human subjects to ensure "
        "ethical standards are met, playing a crucial role in academic and clinical research by "
        "providing oversight and guidance.",
        "IRBs are committees that review and monitor research involving human subjects to ensure "
        "ethical standards are met. They play a crucial role in academic and clinical research, "
        "providing oversight and guidance.",
    ),
    (
        "Engineers must respect the confidentiality of information obtained in the course of their "
        "professional duties. This includes protecting intellectual property and personal data.",
        "To respect the confidentiality of information obtained in the course of their professional "
        "duties, including protecting intellectual property and personal data",
        "Engineers must respect the confidentiality of information obtained in the course of their "
        "professional duties. This includes protecting intellectual property and personal data.",
    ),
    (
        "Engineers should consider the environmental impact of their work. This involves minimizing "
        "waste, conserving resources, and designing solutions that are environmentally friendly.",
        "Consider the environmental impact, minimize waste, conserve resources, and design "
        "environmentally friendly solutions",
        "Engineers should consider the environmental impact of their work. This involves minimizing "
        "waste, conserving resources, and designing solutions that are environmentally friendly.",
    ),
]


QUESTIONS = [  # as Gemini asked them in the failing live runs
    "What does the principle of Honesty and Integrity require engineers to do?",
    "What is the role of Institutional Review Boards (IRBs)?",
    "What does the principle of confidentiality require of engineers?",
    "What does the principle of sustainability require engineers to do?",
]


@pytest.mark.parametrize(("source", "answer", "evidence"), ETHICS_CASES)
def test_live_false_positive_inflected_restatement_is_accepted(source, answer, evidence):
    plan, context = _single_topic_context(_chunk("p3-c1", source))
    quiz = _single_question(
        plan, question=f"{QUESTIONS[ETHICS_CASES.index((source, answer, evidence))]} [p3-c1]",
        correct_answer=answer, cited_chunks=["p3-c1"],
        question_evidence=evidence, answer_evidence=evidence,
    )

    fill_missing_evidence(quiz, context)

    assert validate_quiz(quiz, plan, context) == []


SUSTAINABILITY = ETHICS_CASES[3][0]


@pytest.mark.parametrize(("answer", "reason"), [
    ("Consider the environmental impact and reduce project costs", "extra claim: costs"),
    ("Minimize waste and conserve resources to maximize profit", "extra claim: profit"),
    ("Only consider the environmental impact", "extra qualifier: only"),
])
def test_unsupported_claim_is_rejected_even_with_inflected_supported_terms(answer, reason):
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    quiz = _single_question(
        plan, question="What does sustainability require of engineers? [p12-c1]",
        correct_answer=answer, cited_chunks=["p12-c1"],
        question_evidence=SUSTAINABILITY, answer_evidence=SUSTAINABILITY,
    )

    codes = {issue.code for issue in validate_quiz(quiz, plan, context)}

    assert "answer_unsupported" in codes, reason


@pytest.mark.parametrize("answer", [
    "Engineers should not consider the environmental impact of their work",
    "Engineers should ignore the environmental impact of their work",
    "Never conserve resources",
])
def test_contradictory_answer_is_rejected(answer):
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    quiz = _single_question(
        plan, question="What does sustainability require of engineers? [p12-c1]",
        correct_answer=answer, cited_chunks=["p12-c1"],
        question_evidence=SUSTAINABILITY, answer_evidence=SUSTAINABILITY,
    )

    fill_missing_evidence(quiz, context)

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_negation_is_not_matched_by_a_word_with_the_same_stem():
    source = "Engineers should note the environmental impact of their work."
    plan, context = _single_topic_context(_chunk("p12-c1", source))
    quiz = _single_question(
        plan, question="What should engineers do about environmental impact? [p12-c1]",
        correct_answer="Engineers should not assess environmental impact", cited_chunks=["p12-c1"],
        question_evidence=source, answer_evidence=source,
    )

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_mcq_distractor_marked_correct_is_rejected_against_its_evidence():
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    distractor = "Prioritize rapid resource extraction to accelerate economic growth"
    quiz = make_quiz_schema(plan)(questions=[{
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "mcq",
        "question": "What does sustainability require of engineers? [p12-c1]",
        "options": [ETHICS_CASES[3][1], distractor, "Focus on cost only", "Ignore waste"],
        "correct_answer": distractor, "cited_chunks": ["p12-c1"],
        "question_evidence": SUSTAINABILITY, "answer_evidence": SUSTAINABILITY,
    }])
    plan = plan.__class__(difficulty=plan.difficulty, focus_topics=["T"], num_questions=1,
                          reason="Test plan", topic_allocation={"T": 1})

    fill_missing_evidence(quiz, context)

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_unrelated_question_on_a_real_lecture_chunk_is_rejected():
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    quiz = _single_question(
        plan, question="Which protocol encrypts web traffic? [p12-c1]",
        correct_answer="Consider the environmental impact", cited_chunks=["p12-c1"],
        question_evidence=SUSTAINABILITY, answer_evidence=SUSTAINABILITY,
    )

    fill_missing_evidence(quiz, context)

    assert "question_evidence_mismatch" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_answer_may_repeat_grounded_question_terms_such_as_table_labels():
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question="What is the definition and focus of accuracy? [p7-c1]",
        correct_answer=("The degree to which results or statements are correct and free from error; "
                        "focus is on getting the right answer."),
        cited_chunks=["p7-c1"],
        question_evidence="The degree to which results or statements are correct and free from error.",
        answer_evidence=("The degree to which results or statements are correct and free from error. "
                         "... Getting the right answer."),
    )

    fill_missing_evidence(quiz, context)

    assert validate_quiz(quiz, plan, context) == []


def test_question_cannot_introduce_an_ungrounded_term_to_excuse_its_answer():
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    quiz = _single_question(
        plan, question="How does recycling reduce the environmental impact of work? [p12-c1]",
        correct_answer="Recycling reduces the environmental impact of work",
        cited_chunks=["p12-c1"],
        question_evidence=SUSTAINABILITY, answer_evidence=SUSTAINABILITY,
    )

    fill_missing_evidence(quiz, context)

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_answer_summarising_consecutive_sentences_recovers_a_contiguous_quote():
    plan, context = _single_topic_context(_chunk("p12-c1", SUSTAINABILITY))
    second = "This involves minimizing waste, conserving resources, and designing solutions that are environmentally friendly."
    quiz = _single_question(
        plan, question="What does sustainable engineering work involve? [p12-c1]",
        correct_answer=("Considering the environmental impact of work by minimizing waste, conserving "
                        "resources, and designing environmentally friendly solutions."),
        cited_chunks=["p12-c1"], question_evidence=second, answer_evidence=second,
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == SUSTAINABILITY
    assert validate_quiz(quiz, plan, context) == []


def test_pronouns_and_connectives_are_not_counted_as_claims():
    source = ("IRBs are committees that review and monitor research involving human subjects to "
              "ensure ethical standards are met.")
    plan, context = _single_topic_context(_chunk("p16-c1", source))
    quiz = _single_question(
        plan, question="What is the role of Institutional Review Boards (IRBs)? [p16-c1]",
        correct_answer="They are committees that review and monitor research involving human subjects.",
        cited_chunks=["p16-c1"], question_evidence=source, answer_evidence=source,
    )

    assert validate_quiz(quiz, plan, context) == []


@pytest.mark.parametrize("answer", ["Rigour", "Accuracy"])
def test_answer_that_only_echoes_the_question_is_rejected(answer):
    # Live Gemini asked which column a cell belongs to. Flattened table text cannot
    # show that, so neither the right nor the swapped column may pass unchecked.
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question="In the comparison between accuracy and rigour, what is defined as "
                       "'Using the right process'? [p7-c1]",
        correct_answer=answer, cited_chunks=["p7-c1"],
        question_evidence="Using the right process.", answer_evidence="Using the right process.",
    )

    fill_missing_evidence(quiz, context)

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_live_table_answer_using_a_derived_form_of_a_question_word_is_accepted():
    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = _single_question(
        plan, question=("According to the section on Accuracy and Rigour, what is the definition "
                        "and focus given for 'Rigour'? [p7-c1]"),
        correct_answer=("Rigour is defined as the thoroughness, consistency, and strictness in applying "
                        "methods or standards, with a focus on using the right process."),
        cited_chunks=["p7-c1"],
        question_evidence="The thoroughness, consistency, and strictness in applying methods or standards.",
        answer_evidence=("The thoroughness, consistency, and strictness in applying methods or standards. "
                         "... Using the right process."),
    )

    assert validate_quiz(quiz, plan, context) == []


def test_acronym_answer_recovers_the_heading_that_expands_it():
    source = ("2. Center for Media Engagement 3. Institutional Review Boards (IRBs) • IRBs are "
              "committees that review and monitor research involving human subjects to ensure ethical "
              "standards are met.")
    plan, context = _single_topic_context(_chunk("p16-c1", source))
    evidence = ("IRBs are committees that review and monitor research involving human subjects to "
                "ensure ethical standards are met.")
    quiz = _single_question(
        plan, question=("Which committee is described as reviewing and monitoring research involving "
                        "human subjects to ensure ethical standards are met? [p16-c1]"),
        correct_answer="Institutional Review Boards (IRBs)", cited_chunks=["p16-c1"],
        question_evidence=evidence, answer_evidence=evidence,
    )

    fill_missing_evidence(quiz, context)

    assert "Institutional Review Boards (IRBs)" in quiz.questions[0].answer_evidence
    assert validate_quiz(quiz, plan, context) == []


def test_answer_matches_words_the_pdf_fused_together():
    source = "3. Exam Structure 180 questions Covers threedomains: People, Process and Business Environment"
    plan, context = _single_topic_context(_chunk("p8-c2", source))
    quiz = _single_question(
        plan, question="How many domains does the PMP exam structure cover? [p8-c2]",
        correct_answer="Three domains", cited_chunks=["p8-c2"],
        question_evidence="Covers threedomains", answer_evidence="Covers threedomains",
    )

    assert validate_quiz(quiz, plan, context) == []


@pytest.mark.parametrize("answer", ["Four domains", "Three dom"])
def test_fused_word_match_requires_the_exact_spelling(answer):
    source = "3. Exam Structure 180 questions Covers threedomains: People, Process and Business Environment"
    plan, context = _single_topic_context(_chunk("p8-c2", source))
    quiz = _single_question(
        plan, question="How many domains does the PMP exam structure cover? [p8-c2]",
        correct_answer=answer, cited_chunks=["p8-c2"],
        question_evidence="Covers threedomains", answer_evidence="Covers threedomains",
    )

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_all_caps_acronym_is_a_content_word_not_a_stopword():
    source = ("5. IT and Software Engineering • Software engineers manage development cycles "
              "using Scrum, Kanban, or Waterfall models.")
    plan, context = _single_topic_context(_chunk("p7-c2", source))
    question = ("Which engineering application area utilizes software development cycles such as "
                "Scrum, Kanban, or Waterfall models? [p7-c2]")
    supported = _single_question(
        plan, question=question, correct_answer="IT and Software Engineering", cited_chunks=["p7-c2"],
        question_evidence="IT and Software Engineering", answer_evidence="IT and Software Engineering",
    )
    echo_only = _single_question(
        plan, question=question, correct_answer="Software Engineering", cited_chunks=["p7-c2"],
        question_evidence="IT and Software Engineering", answer_evidence="IT and Software Engineering",
    )

    assert validate_quiz(supported, plan, context) == []
    assert "answer_unsupported" in {issue.code for issue in validate_quiz(echo_only, plan, context)}


# --- PR #11 review: Mohammad Bashli's validator findings ------------------------------

def _link_chunks():
    return [
        _chunk("p1-c1", "A healthy link is"),
        _chunk("p1-c2", "active. A disconnected link is"),
        _chunk("p1-c3", "idle until the next request."),
    ]


def test_review_chunks_skipped_by_topic_filtering_are_not_joined_into_a_quote():
    first, _, third = _link_chunks()
    _, context = _single_topic_context(first, third)  # p1-c2 was filtered out

    assert not _evidence_is_cited_quote(
        "A healthy link is idle until the next request.", {"p1-c1", "p1-c3"}, context,
    )


def test_review_consecutive_chunks_are_still_joined_with_role2_id_prefixes():
    first = _chunk("w3-p1-c1", "A healthy link is")
    second = _chunk("w3-p1-c2", "active. A disconnected link is")
    _, context = _single_topic_context(first, second)

    assert _evidence_is_cited_quote("A healthy link is active.", {"w3-p1-c1", "w3-p1-c2"}, context)


@pytest.mark.parametrize("ids", [("p1-c3", "p2-c1"), ("intro", "body"), ("a-p1-c1", "b-p1-c2")])
def test_review_chunks_whose_lecture_adjacency_cannot_be_verified_are_not_joined(ids):
    first = _chunk(ids[0], "A healthy link is", page=1)
    second = _chunk(ids[1], "idle until the next request.", page=2 if ids[0] == "p1-c3" else 1)
    _, context = _single_topic_context(first, second)

    assert not _evidence_is_cited_quote("A healthy link is idle until the next request.", set(ids), context)


STACK_LIFO = "A stack follows LIFO."


@pytest.mark.parametrize(("answer", "accepted"), [
    ("Last in, first out", True),
    ("last-in, first-out order", True),
    ("LIFO", True),
    ("First in, first out", False),
    ("FIFO", False),
    ("first-in, first-out ordering", False),
])
def test_review_lifo_evidence_accepts_its_own_expansion_and_rejects_fifo(answer, accepted):
    chunk = LectureChunk(chunk_id="p1-c1", text=STACK_LIFO, page=1, topic="Stacks", source="l.pdf")
    plan = PLAN.__class__(difficulty=Difficulty.MEDIUM, focus_topics=["Stacks"], num_questions=1,
                          reason="Test plan", topic_allocation={"Stacks": 1})
    question = {
        "question_id": "q1", "topic": "Stacks", "difficulty": "medium", "question_type": "short",
        "question": "Which order does a stack use? [p1-c1]", "options": [], "correct_answer": answer,
        "cited_chunks": ["p1-c1"], "question_evidence": STACK_LIFO, "answer_evidence": STACK_LIFO,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    if accepted:
        assert generate_quiz(plan, [chunk], service=service, short_answer_count=1).questions
    else:
        with pytest.raises(QuizValidationError) as caught:
            generate_quiz(plan, [chunk], service=service, short_answer_count=1)
        assert "answer_unsupported" in {issue.code for issue in caught.value.issues}


def test_review_fifo_evidence_rejects_the_lifo_expansion():
    source = "A queue follows FIFO."
    plan, context = _single_topic_context(_chunk("p2-c1", source))
    quiz = _single_question(
        plan, question="Which order does a queue use? [p2-c1]", correct_answer="Last in, first out",
        cited_chunks=["p2-c1"], question_evidence=source, answer_evidence=source,
    )

    fill_missing_evidence(quiz, context)

    assert "answer_unsupported" in {issue.code for issue in validate_quiz(quiz, plan, context)}


@pytest.mark.parametrize("question", [
    "Which data structure uses last-in, first-out ordering? [p1-c1]",
    "Which data structure removes items last in, first out? [p1-c1]",
])
def test_review_question_using_the_acronym_expansion_matches_the_cited_acronym(question):
    plan, context = _single_topic_context(_chunk("p1-c1", STACK_LIFO))
    quiz = _single_question(
        plan, question=question, correct_answer="A stack", cited_chunks=["p1-c1"],
        question_evidence=STACK_LIFO, answer_evidence=STACK_LIFO,
    )

    assert validate_quiz(quiz, plan, context) == []


def test_review_question_with_the_opposite_expansion_is_still_unrelated():
    plan, context = _single_topic_context(_chunk("p1-c1", STACK_LIFO))
    quiz = _single_question(
        plan, question="Which data structure uses first-in, first-out ordering? [p1-c1]",
        correct_answer="A stack", cited_chunks=["p1-c1"],
        question_evidence=STACK_LIFO, answer_evidence=STACK_LIFO,
    )

    assert "question_evidence_mismatch" in {issue.code for issue in validate_quiz(quiz, plan, context)}


# --- Live Gemini false positives found while retesting the review fixes ---------------

@pytest.mark.parametrize(("answer", "expected"), [
    ("Using the right process.", "Using the right process"),
    ("using the right process", "Using the right process"),
    ("  Using the right process ", "Using the right process"),
])
def test_mcq_answer_differing_only_in_form_becomes_the_exact_option(answer, expected):
    from src.question_validator import align_mcq_answers

    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = make_quiz_schema(plan)(questions=[{
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "mcq",
        "question": "In the comparison between accuracy and rigour, what is the focus of rigour? [p7-c1]",
        "options": ["Getting the right answer", "Using the right process", "Data analysis", "Peer review"],
        "correct_answer": answer, "cited_chunks": ["p7-c1"],
        "question_evidence": "Using the right process.", "answer_evidence": "Using the right process.",
    }])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == expected
    assert "answer_not_option" not in {i.code for i in validate_quiz(quiz, plan, context)}


@pytest.mark.parametrize("answer", ["Using a different process", "Using the right process, mostly"])
def test_mcq_answer_that_is_not_an_option_is_still_rejected(answer):
    from src.question_validator import align_mcq_answers

    plan, context = _single_topic_context(_chunk("p7-c1", TABLE_SLIDE))
    quiz = make_quiz_schema(plan)(questions=[{
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "mcq",
        "question": "In the comparison between accuracy and rigour, what is the focus of rigour? [p7-c1]",
        "options": ["Getting the right answer", "Using the right process", "Data analysis", "Peer review"],
        "correct_answer": answer, "cited_chunks": ["p7-c1"],
        "question_evidence": "Using the right process.", "answer_evidence": "Using the right process.",
    }])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == answer
    assert "answer_not_option" in {i.code for i in validate_quiz(quiz, plan, context)}


def test_connective_along_with_is_not_counted_as_a_claim():
    source = ETHICS_CASES[0][0]
    plan, context = _single_topic_context(_chunk("p3-c1", source))
    evidence = ETHICS_CASES[0][2]
    quiz = _single_question(
        plan, question="What two elements does honesty and integrity require of engineers? [p3-c1]",
        correct_answer=("Being truthful in all professional communications and avoiding deception, "
                        "along with taking steps to prevent or report corrupt practices."),
        cited_chunks=["p3-c1"], question_evidence=evidence, answer_evidence=evidence,
    )

    assert validate_quiz(quiz, plan, context) == []


# --- Elided quotes: found while extending elision across cited chunks ----------------

LINKS = "A healthy link is active. A disconnected link is idle until the next request."


@pytest.mark.parametrize("evidence", [
    "A healthy link is ... idle until the next request.",            # part ends mid-sentence
    "A healthy link is active. ... link is idle until the next request.",  # part starts mid-sentence
    "A stack stores items ... pops the newest one.",                 # words dropped mid-sentence
])
def test_review_elided_quote_cannot_splice_sentences_into_a_new_claim(evidence):
    source = LINKS if "link" in evidence else "A stack stores items in LIFO order and pops the newest one."
    _, context = _single_topic_context(_chunk("p1-c1", source))

    assert not _evidence_is_cited_quote(evidence, {"p1-c1"}, context)


def test_review_elided_quote_of_whole_sentences_is_accepted():
    _, context = _single_topic_context(_chunk("p1-c1", LINKS))

    assert _evidence_is_cited_quote(
        "A healthy link is active. ... A disconnected link is idle until the next request.", {"p1-c1"}, context,
    )


def test_live_elided_list_items_from_two_cited_chunks_are_accepted():
    economic = ("THE 3 DIMENSIONS OF SUSTAINABILITY • Economic Dimension: This dimension includes the "
                "sustainability of economic growth and the efficient use of resources.")
    social = ("THE 3 DIMENSIONS OF SUSTAINABILITY • 2. Environmental Dimension: Environmental "
              "sustainability is concerned with the conservation of natural resources. 3. Social Dimension: "
              "Social sustainability aims to ensure the well-being of communities.")
    plan, context = _single_topic_context(_chunk("p23-c1", economic, page=23), _chunk("p24-c1", social, page=24))
    evidence = "Economic Dimension... Environmental Dimension... Social Dimension"
    quiz = _single_question(
        plan, question="What are the three dimensions of sustainability? [p23-c1, p24-c1]",
        correct_answer="Economic Dimension, Environmental Dimension, and Social Dimension.",
        cited_chunks=["p23-c1", "p24-c1"], question_evidence=evidence, answer_evidence=evidence,
    )

    fill_missing_evidence(quiz, context)

    assert quiz.questions[0].answer_evidence == evidence
    assert validate_quiz(quiz, plan, context) == []


def test_live_mcq_answer_differing_only_in_inner_quotes_becomes_the_option():
    from src.question_validator import align_mcq_answers

    source = ('The word "sustainability" originates from the Latin words "sus" (meaning "up" or "to stand") '
              'and "tenere" (meaning "to hold" or "to keep").')
    option = '"sus" (meaning up or to stand) and "tenere" (meaning to hold or to keep)'
    plan, context = _single_topic_context(_chunk("p21-c1", source))
    quiz = make_quiz_schema(plan)(questions=[{
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "mcq",
        "question": 'What are the Latin origins of the word "sustainability"? [p21-c1]',
        "options": [option, '"sub" (meaning under) and "stare" (meaning to stay)',
                    '"sus" (meaning support) and "tendere" (meaning to stretch)', '"sustinere" (meaning to endure)'],
        "correct_answer": '"sus" (meaning "up" or "to stand") and "tenere" (meaning "to hold" or "to keep")',
        "cited_chunks": ["p21-c1"], "question_evidence": source, "answer_evidence": source,
    }])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == option
    assert validate_quiz(quiz, plan, context) == []


# --- PR #11 second review (a9bc164): Mohammad Bashli's validator findings ------------

@pytest.mark.parametrize("healthy, disconnected", [("ACTIVE", "IDLE"), ("Active", "Idle")])
def test_elided_state_names_cannot_change_the_correct_quiz_answer(healthy, disconnected):
    source = f"A healthy link is {healthy}. A disconnected link is {disconnected} until the next request."
    chunk = _link_chunk("p1-c1", source)
    wrong_answer = f"{disconnected} until the next request"
    bad_quote = f"A healthy link is ... {wrong_answer}."
    question = {
        "question_id": "q1", "topic": "Links", "difficulty": "medium", "question_type": "mcq",
        "question": "What is the state of a healthy link? [p1-c1]",
        "options": [healthy, wrong_answer, "DISABLED", "UNAVAILABLE"], "correct_answer": wrong_answer,
        "cited_chunks": ["p1-c1"], "question_evidence": bad_quote, "answer_evidence": bad_quote,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(_link_plan(), [chunk], service=service, short_answer_count=0)

    assert "answer_evidence_not_cited" in {issue.code for issue in caught.value.issues}


def test_verbatim_uppercase_state_value_still_generates_a_quiz():
    source = "A healthy link is ACTIVE. A disconnected link is IDLE until the next request."
    result = _generate_single(source, "What is the state of a healthy link?", "ACTIVE", "A healthy link is ACTIVE.")
    assert result.questions[0].correct_answer == "ACTIVE"


@pytest.mark.parametrize(("source", "excerpt"), [
    ("تَفتح البوابة؟ تدخل السيارة. تُغلق البوابة.", "تفتح البوابة ... تغلق البوابة"),
    ("队列先进先出。 跳过这句。 栈后进先出。", "队列先进先出 ... 栈后进先出"),
])
def test_elision_at_source_sentence_boundaries_after_normalisation(source, excerpt):
    _, context = _single_topic_context(_chunk("p1-c1", source))
    assert _evidence_is_cited_quote(excerpt, {"p1-c1"}, context)


def test_elision_between_parallel_fields_in_flattened_records():
    chunks = [
        _chunk("p1-c1", "Interhouse competition Group A Finalist Red House Alternate Blue House"),
        _chunk("p2-c1", "Interhouse competition Group B Finalist Green House Alternate Yellow House", page=2),
    ]
    plan, _ = _single_topic_context(*chunks)
    excerpt = "Finalist Red House ... Finalist Green House"
    question = {
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "short",
        "question": "Which two houses earned finalist places? [p1-c1] [p2-c1]", "options": [],
        "correct_answer": "Red House and Green House", "cited_chunks": ["p1-c1", "p2-c1"],
        "question_evidence": excerpt, "answer_evidence": excerpt,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])
    quiz = generate_quiz(plan, chunks, service=service, short_answer_count=1)
    assert quiz.questions[0].answer_evidence == excerpt


@pytest.mark.parametrize("excerpt", [
    "Finalist Green House ... Finalist Red House",  # reversed source order
    "Finalist Red House ... Alternate Yellow House",  # different fields
    "Finalist Red ... Finalist Green House",  # first value truncated
])
def test_parallel_fields_require_an_ordered_value_with_matching_boundaries(excerpt):
    _, context = _single_topic_context(
        _chunk("p1-c1", "Group A Finalist Red House Alternate Blue House"),
        _chunk("p2-c1", "Group B Finalist Green House Alternate Yellow House", page=2),
    )
    assert not _evidence_is_cited_quote(excerpt, {"p1-c1", "p2-c1"}, context, frozenset({"finalist"}))


def _link_plan():
    return PLAN.__class__(difficulty=Difficulty.MEDIUM, focus_topics=["Links"], num_questions=1,
                          reason="Test plan", topic_allocation={"Links": 1})


def _link_chunk(chunk_id, text):
    return LectureChunk(chunk_id=chunk_id, text=text, page=1, topic="Links", source="links.pdf")


def test_review2_ellipsis_cannot_reverse_an_answer_across_a_filtered_chunk():
    first = _link_chunk("p1-c1", "A healthy link is")
    third = _link_chunk("p1-c3", "idle until the next request.")  # p1-c2 was filtered out
    evidence = "A healthy link is ... idle until the next request."
    question = {
        "question_id": "q1", "topic": "Links", "difficulty": "medium", "question_type": "short",
        "question": "What is a healthy link? [p1-c1] [p1-c3]", "options": [],
        "correct_answer": "Idle until the next request", "cited_chunks": ["p1-c1", "p1-c3"],
        "question_evidence": evidence, "answer_evidence": evidence,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(_link_plan(), [first, third], service=service, short_answer_count=1)

    assert "answer_evidence_not_cited" in {issue.code for issue in caught.value.issues}


def test_review2_ellipsis_across_a_gap_between_whole_sentences_is_accepted():
    first = _link_chunk("p1-c1", "A healthy link is active.")
    third = _link_chunk("p1-c3", "A disconnected link is idle until the next request.")
    evidence = "A healthy link is active. ... A disconnected link is idle until the next request."
    question = {
        "question_id": "q1", "topic": "Links", "difficulty": "medium", "question_type": "short",
        "question": "How do healthy and disconnected links differ? [p1-c1] [p1-c3]", "options": [],
        "correct_answer": "A healthy link is active; a disconnected link is idle until the next request",
        "cited_chunks": ["p1-c1", "p1-c3"], "question_evidence": evidence, "answer_evidence": evidence,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    result = generate_quiz(_link_plan(), [first, third], service=service, short_answer_count=1)

    assert result.questions[0].answer_evidence == evidence


def _python_literal_quiz(answer, options):
    source = "In Python, '42' is a string literal."
    plan, context = _single_topic_context(_chunk("p1-c1", source))
    question = {
        "question_id": "q1", "topic": "T", "difficulty": "medium", "question_type": "mcq",
        "question": "Which Python value is a string literal? [p1-c1]", "options": options,
        "correct_answer": answer, "cited_chunks": ["p1-c1"],
        "question_evidence": source, "answer_evidence": source,
    }
    return plan, context, question


def test_review2_quoted_string_literal_never_matches_the_integer_option():
    from src.question_validator import align_mcq_answers

    plan, context, question = _python_literal_quiz("'42'", ["42", "None", "True", "[]"])
    quiz = make_quiz_schema(plan)(questions=[question])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == "'42'"
    assert "answer_not_option" in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_review2_quoted_string_literal_is_rejected_through_generate_quiz():
    plan, context, question = _python_literal_quiz("'42'", ["42", "None", "True", "[]"])
    chunk = LectureChunk(chunk_id="p1-c1", text="In Python, '42' is a string literal.", page=1, topic="T",
                         source="lecture.pdf")
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(plan, [chunk], service=service, short_answer_count=0)

    assert "answer_not_option" in {issue.code for issue in caught.value.issues}


@pytest.mark.parametrize(("answer", "options"), [
    ("x = 'abc'", ["x = abc", "x = 1", "x = None", "x = []"]),
    ('"True"', ["True", "False", "None", "0"]),
])
def test_review2_code_quotes_are_preserved_when_matching_options(answer, options):
    from src.question_validator import align_mcq_answers

    plan, context, question = _python_literal_quiz(answer, options)
    quiz = make_quiz_schema(plan)(questions=[question])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == answer


def test_review2_quoted_answer_matching_a_quoted_option_still_passes():
    from src.question_validator import align_mcq_answers

    plan, context, question = _python_literal_quiz("'42'.", ["42", "'42'", "True", "[]"])
    quiz = make_quiz_schema(plan)(questions=[question])

    align_mcq_answers(quiz)

    assert quiz.questions[0].correct_answer == "'42'"
    assert "answer_not_option" not in {issue.code for issue in validate_quiz(quiz, plan, context)}


def test_audit_recovery_cannot_swap_the_subject_of_a_rejected_ellipsis():
    # The splice is rejected; recovery must not then cite the disconnected-link
    # sentence, which contains every answer word but is about another subject.
    chunk = _link_chunk("p1-c1", "A healthy link is active. A disconnected link is idle until the next request.")
    evidence = "A healthy link is ... idle until the next request."
    question = {
        "question_id": "q1", "topic": "Links", "difficulty": "medium", "question_type": "short",
        "question": "What is a healthy link? [p1-c1]", "options": [],
        "correct_answer": "Idle until the next request", "cited_chunks": ["p1-c1"],
        "question_evidence": evidence, "answer_evidence": evidence,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])

    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(_link_plan(), [chunk], service=service, short_answer_count=1)

    assert "answer_evidence_not_cited" in {issue.code for issue in caught.value.issues}


def _generate_single(chunk_text, question, answer, evidence, topic="Links"):
    chunk = LectureChunk(chunk_id="p1-c1", text=chunk_text, page=1, topic=topic, source="l.pdf")
    plan = PLAN.__class__(difficulty=Difficulty.MEDIUM, focus_topics=[topic], num_questions=1,
                          reason="Test plan", topic_allocation={topic: 1})
    payload = {
        "question_id": "q1", "topic": topic, "difficulty": "medium", "question_type": "short",
        "question": f"{question} [p1-c1]", "options": [], "correct_answer": answer,
        "cited_chunks": ["p1-c1"], "question_evidence": evidence, "answer_evidence": evidence,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [payload]}))])
    return generate_quiz(plan, [chunk], service=service, short_answer_count=1)


@pytest.mark.parametrize(("chunk_text", "question", "answer", "evidence", "recovered"), [
    ("7. Sustainability: Engineers should consider the environmental impact of their work. "
     "This involves minimizing waste, conserving resources, and designing friendly solutions.",
     "What does sustainability involve?", "Minimizing waste and conserving resources",
     "Sustainability involves minimizing waste and conserving resources.",
     "This involves minimizing waste, conserving resources, and designing friendly solutions."),
    ("1. Honesty and Integrity: Engineers must uphold honesty and integrity. This includes being "
     "truthful in all professional communications and avoiding deception.",
     "What does honesty and integrity require of engineers?",
     "Being truthful in all professional communications and avoiding deception",
     "Honesty and integrity require being truthful in communications.",
     "This includes being truthful in all professional communications and avoiding deception."),
])
def test_audit_paraphrased_evidence_recovers_an_anaphoric_sentence(chunk_text, question, answer, evidence,
                                                                    recovered):
    result = _generate_single(chunk_text, question, answer, evidence)

    assert result.questions[0].answer_evidence == recovered


def test_audit_unmarked_join_cannot_recover_the_other_subjects_sentence():
    with pytest.raises(QuizValidationError) as caught:
        _generate_single(
            "A healthy link is active. A disconnected link is idle until the next request.",
            "What is a healthy link?", "Idle until the next request",
            "A healthy link is idle until the next request.",
        )

    assert "answer_evidence_not_cited" in {issue.code for issue in caught.value.issues}


def test_audit_anaphor_reaches_only_the_immediately_preceding_sentence():
    # "It" refers to the disconnected link, not to the healthy link two sentences back.
    with pytest.raises(QuizValidationError) as caught:
        _generate_single(
            "A healthy link is active. A disconnected link is waiting. It is idle until the next request.",
            "What is a healthy link?", "Idle until the next request",
            "A healthy link is idle until the next request.",
        )

    assert "answer_evidence_not_cited" in {issue.code for issue in caught.value.issues}



# --- Recorded live Gemini quizzes replayed during the regression audit --------------

def test_replay_genuine_quote_missing_the_full_name_recovers_its_heading():
    text = ("7. NFPA (National Fire Protection Association) NFPA develops standards and codes to reduce the "
            "risk of fire and other hazards. These standards are widely used in building design and construction.")
    evidence = ("NFPA develops standards and codes to reduce the risk of fire and other hazards. "
                "These standards are widely used in building design and construction.")
    result = _generate_single(
        text, "Which organization develops standards and codes to reduce the risk of fire and other hazards?",
        "NFPA (National Fire Protection Association)", evidence)

    assert result.questions[0].answer_evidence.startswith("NFPA (National Fire Protection Association)")


def test_replay_spliced_table_quote_with_label_lines_keeps_only_the_quoted_column():
    result = _generate_single(
        TABLE_SLIDE, "Based on the comparison table, what is the definition and focus of Rigour?",
        "The thoroughness, consistency, and strictness in applying methods or standards, using the right process",
        "The thoroughness, consistency, and strictness in applying methods or standards.\nDefinition\n"
        "Using the right process.")

    assert result.questions[0].answer_evidence == (
        "The thoroughness, consistency, and strictness in applying methods or standards. ... "
        "Definition Using the right process.")
    assert "The degree to which" not in result.questions[0].answer_evidence


def test_replay_heading_led_span_supports_a_summary_answer():
    text = ("7. Sustainability \u2022 Engineers should consider the environmental impact of their work and strive "
            "to promote sustainable practices. \u2022 This involves minimizing waste, conserving resources, and "
            "designing solutions that are environmentally friendly.")
    result = _generate_single(
        text, "Which of the following describes the principle of Sustainability in engineering practices?",
        "Considering the environmental impact of work and striving to promote sustainable practices by "
        "minimizing waste, conserving resources, and designing environmentally friendly solutions.",
        "This involves minimizing waste, conserving resources, and designing solutions that are "
        "environmentally friendly.")

    assert result.questions[0].answer_evidence.startswith("Sustainability Engineers should consider")


@pytest.mark.parametrize(("literal", "column"), [
    ("SELECT 'name' FROM students", "SELECT name FROM students"),
    ('select "student name" from students', "select student name from students"),
    ("SELECT 'Name' FROM students", "select 'name' from students"),
    ("SELECT 'first  name' FROM students", "select 'first name' from students"),
])
def test_sql_quote_mismatch_is_rejected_even_without_a_language_hint(literal, column):
    source = f"The query {literal} returns the required result."
    chunk = _chunk("p1-c1", source)
    plan, _ = _single_topic_context(chunk)
    question = {
        "question_id": "q1", "question_type": "mcq", "topic": "T", "difficulty": "medium",
        "question": "Which query returns the required result? [p1-c1]",
        "options": [column, "SELECT age FROM students", "SELECT grade FROM students", "SELECT id FROM students"],
        "correct_answer": literal, "cited_chunks": ["p1-c1"], "question_evidence": source, "answer_evidence": source,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])
    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(plan, [chunk], service=service, short_answer_count=0)
    assert "answer_not_option" in {issue.code for issue in caught.value.issues}


def test_valid_quoted_sql_option_is_graded_separately_from_the_column():
    from src.answer_evaluator import grade_mcq

    literal = "SELECT 'name' FROM students"
    column = "SELECT name FROM students"
    source = f"The SQL query {literal} returns the same literal word on every row."
    chunk = _chunk("p1-c1", source)
    plan, _ = _single_topic_context(chunk)
    question = {
        "question_id": "q1", "question_type": "mcq", "topic": "T", "difficulty": "medium",
        "question": "Which SQL query returns the same literal word on every row? [p1-c1]",
        "options": [column, literal, "SELECT age FROM students", "SELECT grade FROM students"],
        "correct_answer": literal, "cited_chunks": ["p1-c1"], "question_evidence": source, "answer_evidence": source,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])
    result = generate_quiz(plan, [chunk], service=service, short_answer_count=0)
    generated, = result.questions
    assert generated.correct_answer == literal
    assert grade_mcq(generated, literal)["score"] == 1
    assert grade_mcq(generated, column)["score"] == 0


@pytest.mark.parametrize("answer", [
    'The author calls it “deep practice”',
    '"The author calls it deep practice"',
])
def test_ordinary_prose_keeps_cosmetic_quote_matching(answer):
    from src.question_validator import align_mcq_answers

    option = "The author calls it deep practice"
    chunk = _chunk("p1-c1", option)
    plan, _ = _single_topic_context(chunk)
    quiz = _single_question(plan, question_type="mcq", question="What does the author call it? [p1-c1]",
                            options=[option, "Long practice", "An early attempt", "A lecture"],
                            correct_answer=answer, cited_chunks=["p1-c1"],
                            question_evidence=option, answer_evidence=option)
    align_mcq_answers(quiz)
    assert quiz.questions[0].correct_answer == option


@pytest.mark.parametrize(("option", "answer"), [
    ("A collection of rows", "A collection of rows."),
    ("A collection of rows", 'A collection of "rows"'),
    ("Select a book from the shelf", 'Select a "book" from the shelf'),
])
def test_natural_language_choices_on_sql_topics_keep_prose_matching(option, answer):
    from src.question_validator import align_mcq_answers

    plan, _ = _single_topic_context(_chunk("p1-c1", option))
    quiz = _single_question(plan, question_type="mcq", question="How does the lecturer describe this in SQL? [p1-c1]",
                            options=[option, "A calculation", "An index", "A count"], correct_answer=answer,
                            cited_chunks=["p1-c1"], question_evidence=option, answer_evidence=option)
    align_mcq_answers(quiz)
    assert quiz.questions[0].correct_answer == option


@pytest.mark.parametrize("provider_drops_quotes_in_evidence", [False, True])
def test_sql_column_option_is_rejected_when_lecture_supports_the_literal(provider_drops_quotes_in_evidence):
    literal = "SELECT 'name' FROM students"
    column = "SELECT name FROM students"
    source = f"The SQL query {literal} returns the same literal word on every row."
    evidence = source.replace(literal, column) if provider_drops_quotes_in_evidence else source
    chunk = _chunk("p1-c1", source)
    plan, _ = _single_topic_context(chunk)
    question = {
        "question_id": "q1", "question_type": "mcq", "topic": "T", "difficulty": "medium",
        "question": "Which SQL query returns the same literal word on every row? [p1-c1]",
        "options": [column, literal, "SELECT age FROM students", "SELECT grade FROM students"],
        "correct_answer": column, "cited_chunks": ["p1-c1"], "question_evidence": source, "answer_evidence": evidence,
    }
    service, _, _ = make_service([make_completion(json.dumps({"questions": [question]}))])
    with pytest.raises(QuizValidationError) as caught:
        generate_quiz(plan, [chunk], service=service, short_answer_count=0)
    assert "answer_unsupported" in {issue.code for issue in caught.value.issues}
