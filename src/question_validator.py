"""Validation for generated quizzes at the Role 3 integration boundary."""

from __future__ import annotations

import logging
import re
import unicodedata
from itertools import combinations
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .grounding import validate_citations
from .schemas import LectureChunk, LectureContext


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "the", "to", "what", "when",
    "which", "who", "why", "with", "does", "do", "did", "this", "that",
    "these", "those", "according", "lecture", "material", "provided",
}
_TERM_ALIASES = {
    "newest": {"last", "latest"},
    "latest": {"last", "newest"},
    "recently": {"last", "newest", "latest"},
    "element": {"item"},
    "item": {"element"},
    "focusing": {"focus"},
    "focus": {"focusing"},
}
_MIN_QUOTE_WORDS = 2
# Han and kana scripts are written without spaces, so each character is a word.
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_UNSPACED}]|[^\W_{_UNSPACED}]+")
_ELLIPSIS = re.compile(r"\.{3,}|\u2026")
_BRACKETED = re.compile(r"\[\s*([^\[\]]+?)\s*\]")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?\u3002\uff01\uff1f])\s+|\n+|\s*[\u2022\u25aa\u25e6\u2023\u25cf\u25a0\u27a2\u25ba]\s*")

logger = logging.getLogger(__name__)


def _words(value: str) -> list[str]:
    """Words of ``value`` in any script, ignoring case, accents and punctuation.

    The lecture text sent to the model and the excerpts it returns are compared
    in this form, so PDF and model formatting differences do not decide whether
    a quote matches.
    """
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", value).casefold())
    return _WORD.findall("".join(char for char in text if not unicodedata.combining(char)))


def _meaningful_tokens(value: str) -> set[str]:
    tokens = set(_words(value))
    tokens.update(
        token[:-1] for token in tuple(tokens)
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss")
    )
    tokens = tokens - _STOPWORDS
    return tokens | {alias for token in tokens for alias in _TERM_ALIASES.get(token, ())}


def _strip_citation_tags(text: str, context: LectureContext) -> str:
    """Remove ``[chunk-id]`` tags for chunks in the prompt; keep other brackets such as ``a[i]``."""
    def drop(match: re.Match[str]) -> str:
        ids = [cid for cid in re.split(r"\s*[,;]\s*", match.group(1)) if cid]
        return " " if ids and all(cid in context.prompt_ids for cid in ids) else match.group(0)

    return _BRACKETED.sub(drop, str(text or ""))


def _cited_sources(cited_ids: set[str], context: LectureContext) -> list[LectureChunk]:
    """Cited chunks that were actually sent, in prompt order."""
    original_ids = {context.prompt_ids[cid] for cid in cited_ids if cid in context.prompt_ids}
    return [chunk for chunk in context.included if chunk.chunk_id in original_ids]


def _source_passages(sources: Sequence[LectureChunk], context: LectureContext) -> list[list[str]]:
    """Word lists of the cited text, joining chunks the PDF reader split mid-passage.

    Two cited chunks are joined only when they were adjacent in the prompt and
    come from the same file on the same or the next page, so a quote can never
    be assembled from unrelated parts of the lecture.
    """
    positions = {chunk.chunk_id: index for index, chunk in enumerate(context.included)}
    passages: list[list[str]] = []
    previous: LectureChunk | None = None
    for chunk in sources:
        continues = (
            previous is not None
            and positions[chunk.chunk_id] == positions[previous.chunk_id] + 1
            and chunk.source == previous.source
            and chunk.page is not None and previous.page is not None
            and 0 <= chunk.page - previous.page <= 1
        )
        if continues:
            passages[-1].extend(_words(chunk.text))
        else:
            passages.append(_words(chunk.text))
        previous = chunk
    return passages


def _find_words(source: Sequence[str], quote: Sequence[str], start: int = 0) -> int:
    """Find ``quote`` in ``source`` at word boundaries, from character ``start``.

    Spacing is ignored inside the match, so ``Inser- tion`` in PDF text matches
    a quoted ``Insertion`` and ``O(n2)`` matches ``O(n^2)``; the match must still
    begin and end on whole source words. Returns the end offset, or ``-1``.
    """
    stream = "".join(source)
    target = "".join(quote)
    starts: set[int] = set()
    ends: set[int] = set()
    offset = 0
    for word in source:
        starts.add(offset)
        offset += len(word)
        ends.add(offset)
    index = stream.find(target, start)
    while index != -1:
        if index in starts and index + len(target) in ends:
            return index + len(target)
        index = stream.find(target, index + 1)
    return -1


def _evidence_is_cited_quote(evidence: str, cited_ids: set[str], context: LectureContext) -> bool:
    """Require evidence to be a verbatim excerpt of the cited chunks.

    Words are compared in order, independent of case, accents, punctuation,
    line wrapping and PDF hyphenation, and citation tags such as ``[p1-c1]``
    are ignored. An elided quote (``A ... B``) is accepted only when every
    part has at least two words and the parts occur in order in one passage.
    """
    parts = [_words(part) for part in _ELLIPSIS.split(_strip_citation_tags(evidence, context))]
    parts = [part for part in parts if part]
    if not parts or any(len(part) < _MIN_QUOTE_WORDS for part in parts):
        return False

    def contains_parts(source: list[str]) -> bool:
        position = 0
        for part in parts:
            position = _find_words(source, part, position)
            if position == -1:
                return False
        return True

    sources = _cited_sources(cited_ids, context)
    return any(contains_parts(passage) for passage in _source_passages(sources, context))


def _answer_has_evidence(answer: str, evidence: str, minimum: float = 1.0) -> bool:
    """Require every meaningful answer term to occur in or be equivalent to the evidence.

    Word order is not compared: an answer may list facts in a different order
    than the lecture (for example the cells of a table row).
    """
    evidence_words = _words(evidence)
    evidence_terms = _meaningful_tokens(evidence)
    if "lifo" in evidence_terms:
        evidence_terms.update({"last", "first", "out", "order"})
    if "fifo" in evidence_terms:
        evidence_terms.update({"first", "out", "order"})
    answer_words = [token for token in _words(answer) if token not in _STOPWORDS]
    if not answer_words:
        return False
    matched = sum(
        1 for token in answer_words
        if token in evidence_terms or any(alias in evidence_terms for alias in _TERM_ALIASES.get(token, ()))
        or (token == "lifo" and ("last in first out" in " ".join(evidence_words)))
        or (token == "fifo" and ("first in first out" in " ".join(evidence_words)))
    )
    return matched / len(answer_words) >= minimum


def _sentence_supports_answer(answer: str, sentence: str) -> bool:
    """Strict support test for choosing evidence on the model's behalf.

    Recovery requires every meaningful answer term, with only explicit aliases
    and acronym expansions counted as equivalent.
    """
    return _answer_has_evidence(answer, sentence, 1.0)


def _sentences(text: str) -> list[str]:
    """Sentences and slide bullet points of a chunk."""
    return [sentence.strip() for sentence in _SENTENCE_BREAK.split(text) if sentence.strip()]


def _closest(candidates: Sequence[str], attempt: str, target: set[str]) -> str | None:
    """Pick the source sentence nearest the model's attempt, then the most on-topic one."""
    attempt_tokens = _meaningful_tokens(attempt)
    return max(
        candidates,
        key=lambda sentence: (
            len(attempt_tokens & _meaningful_tokens(sentence)),
            len(target & _meaningful_tokens(sentence)),
        ),
        default=None,
    )


def _elided_support(answer: str, by_source: Sequence[Sequence[str]]) -> list[str]:
    """Two or three verbatim sentences of one chunk, in source order, that support the answer.

    Tables and side-by-side columns put one answer's parts in separate cells.
    The parts are joined with ellipses so the excerpt shows the omissions, and
    must meet the same strict support test as a single sentence.
    """
    recovered: list[str] = []
    for group in by_source:
        candidates = [sentence for sentence in group if len(_words(sentence)) >= _MIN_QUOTE_WORDS]
        # PDF text extraction often puts a table heading or row label on a
        # separate one-word line. Keep that label attached to its preceding
        # source text so it can be cited as part of a meaningful excerpt.
        candidates.extend(
            f"{sentence} {following}"
            for sentence, following in zip(group, group[1:])
            if len(_words(following)) == 1
            and len(_words(sentence)) >= _MIN_QUOTE_WORDS
        )
        for size in (2, 3):
            for parts in combinations(candidates, size):
                if _sentence_supports_answer(answer, " ".join(parts)):
                    recovered.append(" ... ".join(parts))
    return recovered


def fill_missing_evidence(quiz: Any, context: LectureContext) -> None:
    """Fill or repair evidence fields using only text from the cited chunks.

    Older providers omit evidence, and models sometimes alter a quote (fixing
    PDF hyphenation, translating a word, splicing table cells) or quote too
    little of a sentence to show the answer. When an excerpt is missing, is not a
    quote of the cited chunks, or (for answers) does not support the answer, it
    is replaced by the cited sentence nearest the model's attempt, but only if
    that sentence supports the question or the expected answer; for answers
    spread over two cells, two verbatim sentences of one cited chunk may be
    joined with an ellipsis (see ``_elided_support``). Otherwise the
    excerpt is left as is, so ``validate_quiz`` still rejects the question.
    """
    repaired: list[str] = []
    for question in getattr(quiz, "questions", ()):
        cited = set(getattr(question, "cited_chunks", ()))
        by_source = [_sentences(source.text) for source in _cited_sources(cited, context)]
        sentences = [sentence for group in by_source for sentence in group]
        if not sentences:
            continue
        answer = _strip_citation_tags(str(getattr(question, "correct_answer", "")), context)
        answer_tokens = _meaningful_tokens(answer)

        answer_evidence = str(getattr(question, "answer_evidence", "") or "")
        if not (_evidence_is_cited_quote(answer_evidence, cited, context)
                and _answer_has_evidence(answer, answer_evidence)):
            supported = [s for s in sentences if _sentence_supports_answer(answer, s)]
            if not supported:
                supported = _elided_support(answer, by_source)
            best = _closest(supported, answer_evidence, answer_tokens)
            if best is not None:
                setattr(question, "answer_evidence", best)
                repaired.append(f"{getattr(question, 'question_id', '?')}:answer")

        question_evidence = str(getattr(question, "question_evidence", "") or "")
        prompt_tokens = _meaningful_tokens(re.sub(
            r"\[[^\]]+\]", " ", str(getattr(question, "question", ""))
        ))
        if (not _evidence_is_cited_quote(question_evidence, cited, context)
                or not (prompt_tokens & _meaningful_tokens(question_evidence))):
            related = [s for s in sentences if prompt_tokens & _meaningful_tokens(s)]
            best = _closest(related, question_evidence, prompt_tokens)
            if best is not None:
                setattr(question, "question_evidence", best)
                repaired.append(f"{getattr(question, 'question_id', '?')}:question")
    if repaired:
        # Only question IDs are logged, never lecture or quiz text.
        logger.info("Recovered quiz evidence from cited chunks: %s", ", ".join(repaired))


@dataclass(frozen=True)
class QuizValidationIssue:
    code: str
    message: str
    question_id: str | None = None


class QuizValidationError(ValueError):
    """Raised when a generated quiz fails deterministic quality checks."""

    def __init__(self, issues: Sequence[QuizValidationIssue]) -> None:
        self.issues = tuple(issues)
        details = "; ".join(issue.message for issue in self.issues)
        super().__init__(f"Generated quiz failed validation: {details}")


def validate_quiz(
    quiz: Any,
    plan: Any,
    context: LectureContext,
    *,
    expected_short_answer_count: int | None = None,
    expected_type_distribution: Mapping[str, Mapping[str, int]] | None = None,
) -> list[QuizValidationIssue]:
    """Check plan counts, question structure, and citations against supplied chunks."""
    issues: list[QuizValidationIssue] = []
    questions = list(getattr(quiz, "questions", ()))
    allocation = dict(plan.topic_allocation)
    difficulty = getattr(plan.difficulty, "value", plan.difficulty)

    if not questions:
        issues.append(QuizValidationIssue("empty_quiz", "Quiz must contain at least one question."))
        return issues
    if len(questions) != plan.num_questions:
        issues.append(QuizValidationIssue(
            "question_count",
            f"Expected {plan.num_questions} questions from the plan; got {len(questions)}.",
        ))

    counts = Counter(str(q.topic) for q in questions)
    if counts != Counter(allocation):
        issues.append(QuizValidationIssue(
            "topic_allocation",
            f"Question counts by topic {dict(counts)} do not match the plan {allocation}.",
        ))

    short_count = sum(1 for q in questions if q.question_type == "short")
    if expected_short_answer_count is not None and short_count != expected_short_answer_count:
        issues.append(QuizValidationIssue(
            "short_answer_count",
            f"Expected {expected_short_answer_count} short-answer questions; got {short_count}.",
        ))

    if expected_type_distribution is not None:
        for topic, expected in expected_type_distribution.items():
            actual = Counter(
                q.question_type for q in questions if q.topic == topic
            )
            expected_counts = {kind: int(expected.get(kind, 0)) for kind in ("mcq", "short")}
            actual_counts = {kind: actual.get(kind, 0) for kind in ("mcq", "short")}
            if actual_counts != expected_counts:
                issues.append(QuizValidationIssue(
                    "topic_type_distribution",
                    f"Topic {topic!r} expected {expected_counts}; got {actual_counts}.",
                ))

    seen_ids: set[str] = set()
    valid_prompt_ids = set(context.prompt_ids)
    for q in questions:
        question_id = str(getattr(q, "question_id", ""))
        if not question_id.strip():
            issues.append(QuizValidationIssue("missing_question_id", "Every question needs an ID."))
        elif question_id in seen_ids:
            issues.append(QuizValidationIssue(
                "duplicate_question_id", f"Question ID {question_id!r} is duplicated.", question_id,
            ))
        seen_ids.add(question_id)

        if q.topic not in allocation:
            issues.append(QuizValidationIssue(
                "unknown_topic", f"Topic {q.topic!r} is not in the quiz plan.", question_id,
            ))
        if q.difficulty != difficulty:
            issues.append(QuizValidationIssue(
                "wrong_difficulty", f"Question difficulty must be {difficulty!r}.", question_id,
            ))
        if q.question_type not in {"mcq", "short"}:
            issues.append(QuizValidationIssue(
                "unsupported_question_type", "Question type must be 'mcq' or 'short'.", question_id,
            ))

        options = [str(option).strip() for option in q.options]
        if q.question_type == "mcq":
            if len(options) != 4 or any(not option for option in options):
                issues.append(QuizValidationIssue(
                    "invalid_options", "Each MCQ needs exactly four non-empty options.", question_id,
                ))
            if len({option.casefold() for option in options}) != len(options):
                issues.append(QuizValidationIssue(
                    "duplicate_options", "MCQ options must be distinct.", question_id,
                ))
            if str(q.correct_answer).strip().casefold() not in {o.casefold() for o in options}:
                issues.append(QuizValidationIssue(
                    "answer_not_option", "Correct answer must exactly match one option.", question_id,
                ))
        elif q.question_type == "short" and options:
            issues.append(QuizValidationIssue(
                "short_answer_has_options", "Short-answer questions must not include options.", question_id,
            ))

        cited_chunks = list(q.cited_chunks)
        if not cited_chunks:
            issues.append(QuizValidationIssue(
                "missing_citations", "Each question must cite at least one source chunk.", question_id,
            ))
        unknown = sorted(set(cited_chunks) - valid_prompt_ids)
        if unknown:
            issues.append(QuizValidationIssue(
                "unknown_citations", f"Citations were not included in the prompt: {unknown}.", question_id,
            ))
        report = validate_citations(str(q.question), context)
        if not report.all_valid:
            issues.append(QuizValidationIssue(
                "ungrounded_question", "Question text must cite at least one valid supplied chunk.", question_id,
            ))
        elif set(report.cited) != set(cited_chunks):
            issues.append(QuizValidationIssue(
                "citation_mismatch", "Question text citations must match cited_chunks.", question_id,
            ))

        correct_answer = _strip_citation_tags(str(q.correct_answer), context)
        answer_evidence = str(getattr(q, "answer_evidence", "")).strip()
        question_evidence = str(getattr(q, "question_evidence", "")).strip()
        if not question_evidence:
            issues.append(QuizValidationIssue(
                "missing_question_evidence", "Question needs a supporting lecture excerpt.", question_id,
            ))
        elif not _evidence_is_cited_quote(question_evidence, set(cited_chunks), context):
            issues.append(QuizValidationIssue(
                "question_evidence_not_cited",
                "Question evidence must quote one of the cited lecture chunks.", question_id,
            ))
        elif not any(
            _meaningful_tokens(re.sub(r"\[[^\]]+\]", " ", str(q.question)))
            & _meaningful_tokens(source.text)
            for source in _cited_sources(set(cited_chunks), context)
        ):
            issues.append(QuizValidationIssue(
                "question_evidence_mismatch",
                "Question wording is not supported by its cited lecture chunk.", question_id,
            ))

        if not answer_evidence:
            issues.append(QuizValidationIssue(
                "missing_answer_evidence", "Answer needs a supporting lecture excerpt.", question_id,
            ))
        elif not _evidence_is_cited_quote(answer_evidence, set(cited_chunks), context):
            issues.append(QuizValidationIssue(
                "answer_evidence_not_cited",
                "Answer evidence must quote one of the cited lecture chunks.", question_id,
            ))
        elif not _answer_has_evidence(correct_answer, answer_evidence):
            issues.append(QuizValidationIssue(
                "answer_unsupported",
                "Correct answer has too little meaningful overlap with its cited evidence.", question_id,
            ))
    return issues
