"""Validation for generated quizzes at the Role 3 integration boundary."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .grounding import GroundedOutputError, validate_citations
from .schemas import LectureChunk, LectureContext


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "the", "to", "what", "when",
    "which", "who", "why", "with", "does", "do", "did", "this", "that",
    "these", "those", "according", "lecture", "material", "provided",
    "be", "been", "being", "was", "were",
    "they", "them", "their", "its", "while", "whereas", "also",
    "along", "besides", "additionally", "furthermore",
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
# Negation decides whether an answer agrees with or contradicts its evidence,
# so these words must occur exactly rather than by stem ("not" vs "note").
_NEGATIONS = {"not", "no", "never", "nor", "cannot", "without", "neither", "none"}
_MIN_QUOTE_WORDS = 2
# Words that open a sentence continuing the previous sentence's subject
# ("Engineers must be honest. This includes being truthful ...").
_ANAPHORS = {"this", "these", "that", "those", "it", "its", "they", "their", "such"}
# Acronyms whose expansions differ only in word order: each expansion is
# matched as a complete ordered phrase, never as loose words.
_ACRONYM_PHRASES = {
    ("last", "in", "first", "out"): "lifo",
    ("first", "in", "first", "out"): "fifo",
}
# Chunk IDs from the lecture readers: "<prefix>p<page>-c<index>" (Role 2 and Role 6).
_CHUNK_POSITION = re.compile(r"(?P<prefix>.*)p(?P<page>\d+)-c(?P<index>\d+)")
# Han and kana scripts are written without spaces, so each character is a word.
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_UNSPACED}]|[^\W_{_UNSPACED}]+")
_UNIT_BREAK = re.compile(r"[.!?:;\u3002\uff01\uff1f\u061b\u061f\u2022\u25aa\u25e6\u2023\u25cf\u25a0\u27a2\u25ba]|\n")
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


def _collapse_acronyms(words: Sequence[str]) -> list[str]:
    """Replace ``last in first out`` with ``lifo`` (and ``first in first out``
    with ``fifo``), with an optional trailing ``order``/``ordering``.

    The two phrases share their words, so comparing them word by word would
    let a FIFO answer match LIFO evidence.
    """
    collapsed: list[str] = []
    index = 0
    while index < len(words):
        for phrase, acronym in _ACRONYM_PHRASES.items():
            if tuple(words[index:index + len(phrase)]) == phrase:
                collapsed.append(acronym)
                index += len(phrase)
                break
        else:
            collapsed.append(words[index])
            index += 1
        if collapsed[-1] in _ACRONYM_PHRASES.values() and index < len(words) and words[index] in {"order", "ordering"}:
            index += 1
    return collapsed


def _meaningful_tokens(value: str) -> set[str]:
    tokens = set(_collapse_acronyms(_words(value)))
    tokens.update(
        token[:-1] for token in tuple(tokens)
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss")
    )
    tokens = tokens - _STOPWORDS
    return tokens | {alias for token in tokens for alias in _TERM_ALIASES.get(token, ())}


def _stem(word: str) -> str:
    """Conservative English stem so inflections of one word compare equal.

    ``includes``/``including``, ``minimize``/``minimizing`` and ``take``/
    ``taking`` share a stem; different words do not. Words of other scripts
    pass through unchanged apart from the ASCII suffix rules never matching.
    """
    if len(word) <= 2:
        return word
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ches", "ch"), ("shes", "sh"),
                                ("xes", "x"), ("zes", "z")):
        if word.endswith(suffix):
            word = word[:-len(suffix)] + replacement
            break
    else:
        if word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
    for suffix in ("ition", "ation"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)]  # definition -> defin, information -> inform
            break
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            word = word[:-len(suffix)]
            break
    if word.endswith("e") and len(word) >= 3:
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]  # running -> run
    return word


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


def _follows_in_lecture(previous: LectureChunk, chunk: LectureChunk) -> bool:
    """True when ``chunk`` is the next passage after ``previous`` in the lecture itself.

    Topic filtering can place ``p1-c1`` and ``p1-c3`` side by side in a prompt;
    joining them would invent text the lecture never contained. Adjacency is
    read from the readers' IDs, and only within a page, because the selected
    chunks do not show whether ``previous`` was the last passage of its page.
    """
    before = _CHUNK_POSITION.fullmatch(previous.chunk_id)
    after = _CHUNK_POSITION.fullmatch(chunk.chunk_id)
    return bool(
        before and after
        and before["prefix"] == after["prefix"]
        and before["page"] == after["page"]
        and int(after["index"]) == int(before["index"]) + 1
    )


@dataclass(frozen=True)
class _Passage:
    """Words of cited lecture text, with the word offsets where units begin and end.

    Punctuation, bullets and line breaks delimit units in the source. A
    capital inside a sentence may be a name or a technical term.
    """

    words: list[str]
    unit_starts: frozenset[int]
    unit_ends: frozenset[int]


def _passage(text: str, labels: frozenset[str]) -> _Passage:
    units = _UNIT_BREAK.split(unicodedata.normalize("NFKC", text))
    words: list[str] = []
    starts: set[int] = set()
    ends: set[int] = set()
    offset = 0
    for index, unit in enumerate(units):
        unit_words = _words(unit)
        if not unit_words:
            continue
        # A chunk may start mid-sentence. Capitalization is relevant only
        # at its first word; an internal ACTIVE or IDLE remains in its clause.
        first_word = _WORD.search(unit)
        if index or (first_word and not first_word.group()[0].islower()):
            starts.add(offset)
        # A flattened cell can start with a row label named in the question,
        # e.g. "Definition Using the right process." Only the start of the
        # cell value is licensed here; the label never ends the previous claim.
        fields = unit.split(maxsplit=1)
        if (len(fields) == 2 and fields[0].isalpha() and fields[0].istitle()
                and _stem(unit_words[0]) in labels and fields[1][0].isupper()):
            starts.add(offset + len(unit_words[0]))
        words.extend(unit_words)
        offset += sum(map(len, unit_words))
        if index < len(units) - 1:
            ends.add(offset)
    return _Passage(words, frozenset(starts), frozenset(ends))


def _source_passages(
    sources: Sequence[LectureChunk], context: LectureContext, labels: frozenset[str],
) -> list[_Passage]:
    """Passages of the cited text, joining chunks the PDF reader split mid-passage.

    Two cited chunks are joined only when they were adjacent in the prompt,
    come from the same file and directly follow each other in the lecture
    (see ``_follows_in_lecture``), so a quote can never be assembled from
    separate parts of the lecture.
    """
    positions = {chunk.chunk_id: index for index, chunk in enumerate(context.included)}
    texts: list[str] = []
    previous: LectureChunk | None = None
    for chunk in sources:
        continues = (
            previous is not None
            and positions[chunk.chunk_id] == positions[previous.chunk_id] + 1
            and chunk.source == previous.source
            and _follows_in_lecture(previous, chunk)
        )
        if continues:
            texts[-1] = f"{texts[-1]} {chunk.text}"
        else:
            texts.append(chunk.text)
        previous = chunk
    return [_passage(text, labels) for text in texts]


def _find_words(
    source: Sequence[str], quote: Sequence[str], start: int = 0,
    unit_starts: frozenset[int] | None = None, unit_ends: frozenset[int] | None = None,
) -> int:
    """Find ``quote`` in ``source`` at word boundaries, from character ``start``.

    Spacing is ignored inside the match, so ``Inser- tion`` in PDF text matches
    a quoted ``Insertion`` and ``O(n2)`` matches ``O(n^2)``; the match must still
    begin and end on whole source words. With ``unit_starts`` or ``unit_ends``
    the match must also begin or end a unit. Returns the end offset, or ``-1``.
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
        end = index + len(target)
        if (index in starts and end in ends
                and (unit_starts is None or index in unit_starts)
                and (unit_ends is None or end in unit_ends)):
            return end
        index = stream.find(target, index + 1)
    return -1


def _parallel_field_quote(parts: list[list[str]], sources: Sequence[LectureChunk], labels: frozenset[str]) -> bool:
    """Recognize the same field in successive flattened records.

    In "Finalist Red House Alternate ..." and "Finalist Green House Alternate
    ...", the repeated Finalist/Alternate columns delimit both values. An
    isolated uppercase word within a sentence provides no such evidence.
    """
    field = parts[0][0]
    if _stem(field) not in labels or any(part[0] != field for part in parts):
        return False

    # For each following header, remember the next excerpt and the earliest
    # position where it could occur without overlapping the previous one.
    matched: dict[str, tuple[int, int]] = {}
    base = 0
    for source in sources:
        tokens = _WORD.findall(unicodedata.normalize("NFKC", source.text))
        words = [token.casefold() for token in tokens]
        for start, word in enumerate(words):
            if word != field or not tokens[start][0].isupper():
                continue
            # Descending order ensures one record cannot satisfy two excerpts.
            for index in reversed(range(len(parts))):
                end = start + len(parts[index])
                if end >= len(words) or words[start:end] != parts[index]:
                    continue
                following = words[end]
                if not tokens[end][0].isupper() or following in _STOPWORDS or following == field:
                    continue
                next_index, earliest = matched.get(following, (0, 0))
                if next_index == index and base + start >= earliest:
                    if index + 1 == len(parts):
                        return True
                    matched[following] = (index + 1, base + end)
        base += len(words)
    return False


def _evidence_is_cited_quote(
    evidence: str, cited_ids: set[str], context: LectureContext, labels: frozenset[str] = frozenset(),
) -> bool:
    """Require evidence to be a verbatim excerpt of the cited chunks.

    Words are compared in order, independent of case, accents, punctuation,
    line wrapping and PDF hyphenation, and citation tags such as ``[p1-c1]``
    are ignored. An elided quote (``A ... B``) is accepted only when every
    part has at least two words, the parts occur in order in the cited
    passages, and each join falls between whole units: a part followed by
    another must end a sentence, clause, cell or item, and a part after an
    omission must begin one. Otherwise "A healthy link is ... idle" could
    splice two sentences into the opposite of what the lecture says.
    """
    parts = [_words(part) for part in _ELLIPSIS.split(_strip_citation_tags(evidence, context))]
    parts = [part for part in parts if part]
    if not parts or any(len(part) < _MIN_QUOTE_WORDS for part in parts):
        return False
    sources = _cited_sources(cited_ids, context)
    passages = _source_passages(sources, context, labels)
    if len(parts) == 1:
        return any(_find_words(passage.words, parts[0]) != -1 for passage in passages)

    def find_from(part_index: int, passage_index: int, offset: int) -> bool:
        if part_index == len(parts):
            return True
        last = part_index == len(parts) - 1
        for index in range(passage_index, len(passages)):
            passage = passages[index]
            position = offset if index == passage_index else 0
            while True:
                end = _find_words(
                    passage.words, parts[part_index], position,
                    unit_starts=passage.unit_starts if part_index else None,
                    unit_ends=None if last else passage.unit_ends,
                )
                if end == -1:
                    break
                if find_from(part_index + 1, index, end):
                    return True
                position = end
        return False

    return find_from(0, 0, 0) or _parallel_field_quote(parts, sources, labels)


def _answer_has_evidence(
    answer: str, evidence: str, minimum: float = 1.0, given: frozenset[str] = frozenset(),
) -> bool:
    """Require every meaningful answer term to occur in or be equivalent to the evidence.

    Terms are compared by stem, so a change of tense or word form
    (``including``/``includes``) is not an unsupported claim, while any new
    content word is. Word order is not compared: an answer may list facts in a
    different order than the lecture (for example the cells of a table row).
    ``given`` holds stems the grounded question already established (see
    ``_question_terms``); repeating them in the answer adds no claim, but at
    least one answer term that the question does not already name must come
    from the evidence, or an answer that only picks one of the question's
    terms ("Rigour" vs "Accuracy") would pass unchecked.
    """
    raw_evidence_words = _words(evidence)
    evidence_words = _collapse_acronyms(raw_evidence_words)
    evidence_terms = _meaningful_tokens(evidence)
    evidence_stems = {_stem(term) for term in evidence_terms | set(evidence_words)}
    # Surface words are used only to tell an echo from new wording; support is
    # always judged on the collapsed forms, so "first in first out" != LIFO.
    surface_stems = evidence_stems | {_stem(word) for word in raw_evidence_words}
    # "IT" is a field, not the pronoun "it": all-caps acronyms are content words.
    acronyms = {word.casefold() for word in re.findall(r"\b[A-Z]{2,}\b", answer)}
    all_answer_words = _collapse_acronyms(_words(answer))
    answer_words = [token for token in all_answer_words if token not in _STOPWORDS or token in acronyms]
    if not answer_words:
        return False
    # PDF text sometimes drops a space ("threedomains"); consecutive answer words
    # that exactly spell one evidence word are matched by it.
    fused: set[str] = set()
    for size in (2, 3):
        for start in range(len(all_answer_words) - size + 1):
            run = all_answer_words[start:start + size]
            if "".join(run) in evidence_words:
                fused.update(run)

    def in_evidence(token: str) -> bool:
        if token in _NEGATIONS:
            return token in evidence_words
        return (
            token in fused
            or _stem(token) in evidence_stems
            or any(_stem(alias) in evidence_stems for alias in _TERM_ALIASES.get(token, ()))
        )

    # An answer made only of words the question already names ("Rigour" or
    # "Accuracy"?) just picks one of them; term overlap cannot show which is right.
    # Surface words count here, so expanding the question's "LIFO" into
    # "last in, first out" is new wording rather than an echo.
    surface_words = [
        token for token in _words(answer) if token not in _STOPWORDS or token in acronyms
    ]
    adds_wording = any(_stem(token) not in given and in_evidence(token) for token in answer_words) or any(
        _stem(token) not in given and _stem(token) in surface_stems for token in surface_words
    )
    if not adds_wording:
        return False
    matched = sum(
        1 for token in answer_words
        if in_evidence(token) or (token not in _NEGATIONS and _stem(token) in given)
    )
    return matched / len(answer_words) >= minimum


def _question_terms(question: str, cited: set[str], context: LectureContext) -> frozenset[str]:
    """Stems of question words that also occur in the cited lecture text.

    An answer that repeats the question's wording ("the focus of rigour is ...")
    makes no new claim with those words. Only words grounded in the cited
    chunks count, so a question cannot introduce a term to excuse its answer.
    Table row and column labels are the usual case: they sit outside the cells
    that a model quotes as evidence.
    """
    source_stems = {
        _stem(word)
        for source in _cited_sources(cited, context)
        for word in _words(source.text)
    }
    question_words = _words(re.sub(r"\[[^\]]+\]", " ", question))
    return frozenset(
        _stem(word) for word in question_words
        if word not in _STOPWORDS and word not in _NEGATIONS and _stem(word) in source_stems
    )


def _sentence_supports_answer(answer: str, sentence: str, given: frozenset[str] = frozenset()) -> bool:
    """Strict support test for choosing evidence on the model's behalf.

    Recovery requires every meaningful answer term, with only explicit aliases
    and acronym expansions counted as equivalent.
    """
    return _answer_has_evidence(answer, sentence, 1.0, given)


def evidence_sentences(text: str) -> list[str]:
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


def _split_spliced_quote(
    evidence: str, cited: set[str], context: LectureContext, given: frozenset[str],
) -> str | None:
    """Mark the omissions in a quote the model spliced from separate cells.

    Tables and side-by-side columns put the parts of one answer in separate
    cells, and models often join those parts without marking the gap. When
    the model's own excerpt splits into two or three sentences that each occur
    verbatim, in order, in one cited passage, they are joined with ellipses.
    Only the model's chosen text is used: recovery never selects cells itself,
    because flattened table text no longer shows which column a cell is in.
    A one-word row or column label ("Definition") is kept with the part after
    it when that is still verbatim, and otherwise left out; it is never
    attached to a cell the model did not quote.
    """
    text = _strip_citation_tags(evidence, context)
    pieces = [piece for part in _ELLIPSIS.split(text) for piece in evidence_sentences(part)]
    parts: list[str] = []
    pending = ""
    for piece in pieces:
        candidate = f"{pending} {piece}".strip() if pending else piece
        if len(_words(candidate)) < _MIN_QUOTE_WORDS:
            pending = candidate
            continue
        if pending and not _evidence_is_cited_quote(candidate, cited, context):
            candidate = piece  # the label does not precede this part in the lecture
        parts.append(candidate)
        pending = ""
    if not 2 <= len(parts) <= 3:
        return None
    elided = " ... ".join(parts)
    return elided if _evidence_is_cited_quote(elided, cited, context, given) else None


_QUOTES = "\"'\u201c\u201d\u2018\u2019\u00ab\u00bb"
_QUOTED = re.compile(r"[\"\u201c\u00ab]([^\"\u201c\u201d\u00ab\u00bb]*)[\"\u201d\u00bb]|['\u2018]([^'\u2018\u2019]*)['\u2019]")
_CODE_CHARACTERS = set("=[]{};\\")
_SQL_CONTEXT = re.compile(r"\bsql(?:ite)?\b", re.I)
_SQL_STATEMENT = re.compile(
    r"^\s*select\s+(?:(?:all|distinct)\s+)?(?:['\"(]|[\w.*]+\s+(?:as\s+\w+\s+)?from\b)"
    r"|\b(?:insert\s+into|delete\s+from|create\s+table|alter\s+table)\b|^\s*update\b.+?\bset\b",
    re.I | re.S,
)
_SQL_QUOTED = re.compile(r"""('(?:''|[^'])*'|"(?:""|[^"])*")""")


def _is_sql_mcq(question: Any, answer: str, options: Sequence[str]) -> bool:
    choices = (answer, *options)
    if not any("'" in text or '"' in text for text in choices):
        return False
    prompt = str(getattr(question, "question", ""))
    sql_context = _SQL_CONTEXT.search(f"{getattr(question, 'topic', '')} {prompt}")
    asks_for_code = re.search(r"\b(?:quer(?:y|ies)|statement|expression|literal|identifier|syntax)\b", prompt, re.I)
    return bool(sql_context and asks_for_code) or any(_SQL_STATEMENT.search(text) for text in choices)


def _sql_option_key(text: str) -> str:
    """Normalize SQL keyword case and spacing while preserving quoted values and identifiers."""
    return "".join(
        part if index % 2 else re.sub(r"\s+", " ", part.casefold())
        for index, part in enumerate(_SQL_QUOTED.split(text))
    ).strip()


def _sql_quote_conflict(answer: str, evidence: str, sources: Sequence[LectureChunk]) -> bool:
    """Reject a grounding match that is possible only after changing a SQL literal or identifier."""
    query = _sql_option_key(answer)
    if not _SQL_STATEMENT.match(query):
        return False

    verb = re.compile(r"\b" + re.escape(query.split()[0]) + r"\b", re.I)

    def without_quotes(text: str) -> str:
        return " ".join(text.replace("'", "").replace('"', "").casefold().split())

    loose_query = without_quotes(query)

    def conflicts(excerpts: Sequence[str]) -> bool:
        variant = False
        for excerpt in excerpts:
            for start in verb.finditer(excerpt):
                # Start at the SQL verb to skip narrative quotes enclosing the whole statement.
                sql = _sql_option_key(excerpt[start.start():])
                if sql.startswith(query):
                    return False
                if without_quotes(sql).startswith(loose_query):
                    variant = True
        return variant

    # A provider may already have dropped the quotes when it transcribed its evidence.
    return conflicts([evidence]) or conflicts([source.text for source in sources])


def _prose_quotes_only(text: str) -> bool:
    """True when quotation marks only set off ordinary words in a sentence.

    In ``"sus" (meaning "up" or "to stand")`` the quotes are emphasis, but in
    ``'42'``, ``"True"`` or ``x = 'abc'`` they are syntax: the quoted value is
    a different thing from the bare one, so its quotes must be kept.
    """
    if len(_words(text)) < 3 or _CODE_CHARACTERS & set(text):
        return False
    quoted = [first or second for first, second in _QUOTED.findall(text)]
    return all(part.strip() and all(ch.isalpha() or ch.isspace() for ch in part) for part in quoted)


def align_mcq_answers(quiz: Any) -> None:
    """Use the exact option text when a correct answer differs only in form.

    Models sometimes add a full stop or change case ("Using the right process."
    for the option "Using the right process"). When exactly one option matches
    after ignoring case, spacing and trailing punctuation, the answer becomes
    that option, so validation can stay exact and grading compares identical
    text. Quotation marks are ignored as well only when both texts are prose
    that uses them for emphasis (see ``_prose_quotes_only``); ``'42'`` never
    becomes the option ``42``. Any other mismatch is left for ``validate_quiz``.
    """
    def form(text: str, unquote: bool = False) -> str:
        text = str(text)
        if unquote:
            text = "".join(ch for ch in text if ch not in _QUOTES)
        return " ".join(text.split()).rstrip(".!?;:").strip().casefold()

    for question in getattr(quiz, "questions", ()):
        if getattr(question, "question_type", None) != "mcq":
            continue
        answer = str(getattr(question, "correct_answer", ""))
        options = [str(option) for option in getattr(question, "options", ())]
        if answer in options:
            continue
        sql = _is_sql_mcq(question, answer, options)
        key = _sql_option_key if sql else form
        answer_key = key(answer)
        matches = [option for option in options if key(option) == answer_key]
        if not matches and not sql and _prose_quotes_only(answer):
            matches = [
                option for option in options
                if _prose_quotes_only(option) and form(option, True) == form(answer, True)
            ]
        if len(matches) == 1:
            setattr(question, "correct_answer", matches[0])


def fill_missing_evidence(quiz: Any, context: LectureContext) -> None:
    """Fill or repair evidence fields using only text from the cited chunks.

    Older providers omit evidence, and models sometimes alter a quote (fixing
    PDF hyphenation, translating a word, splicing table cells) or quote too
    little of a sentence to show the answer. When an excerpt is missing, is not a
    quote of the cited chunks, or (for answers) does not support the answer, it
    is replaced by the cited sentence nearest the model's attempt, but only if
    that sentence supports the question or the expected answer. A quote the
    model spliced from separate table cells keeps its own parts, marked with
    ellipses (see ``_split_spliced_quote``). Otherwise the
    excerpt is left as is, so ``validate_quiz`` still rejects the question.
    """
    repaired: list[str] = []
    for question in getattr(quiz, "questions", ()):
        cited = set(getattr(question, "cited_chunks", ()))
        by_source = [evidence_sentences(source.text) for source in _cited_sources(cited, context)]
        sentences = [sentence for group in by_source for sentence in group]
        if not sentences:
            continue
        answer = _strip_citation_tags(str(getattr(question, "correct_answer", "")), context)
        answer_tokens = _meaningful_tokens(answer)
        given = _question_terms(str(getattr(question, "question", "")), cited, context)

        answer_evidence = str(getattr(question, "answer_evidence", "") or "")
        original_is_quote = _evidence_is_cited_quote(answer_evidence, cited, context, given)
        if not original_is_quote:
            spliced = _split_spliced_quote(answer_evidence, cited, context, given)
            if spliced is not None:
                answer_evidence = spliced
                setattr(question, "answer_evidence", spliced)
                repaired.append(f"{getattr(question, 'question_id', '?')}:answer-ellipsis")
        if not (_evidence_is_cited_quote(answer_evidence, cited, context, given)
                and _answer_has_evidence(answer, answer_evidence, given=given)):
            # Chosen evidence must also be about the question, not merely contain
            # the answer word (a slide title "Accuracy vs." for the answer "Accuracy").
            topic = _meaningful_tokens(re.sub(r"\[[^\]]+\]", " ", str(getattr(question, "question", "")))) - answer_tokens

            # Recovery may repair a broken quote but must not change what it is about:
            # question terms in the model's excerpt ("healthy" in "A healthy link is ...
            # idle") must stay, so "A disconnected link is idle" cannot replace it. A
            # sentence opening with "This"/"It"/... continues the previous sentence's
            # subject, which may then supply them ("Honesty and integrity ... This
            # includes being truthful"). A genuine quote that merely lacks support (an
            # acronym without its full name) is not anchored: fuller cited text may
            # replace it.
            anchors = set() if original_is_quote else {_stem(word) for word in _words(answer_evidence)} & given

            def relevant(group: Sequence[str], start: int, stop: int) -> bool:
                text = " ".join(group[start:stop])
                first = _words(group[start])[:1]
                if start and first and first[0] in _ANAPHORS:
                    text = f"{group[start - 1]} {text}"  # the sentence "This" refers to
                stems = {_stem(word) for word in _words(text)}
                return (not topic or bool(topic & _meaningful_tokens(text))) and anchors <= stems

            supported = [
                group[index]
                for group in by_source
                for index in range(len(group))
                if relevant(group, index, index + 1)
                and _sentence_supports_answer(answer, group[index], given)
            ]
            if not supported:
                # Consecutive sentences are still one verbatim quote; cells are
                # never assembled from separate places. Each sentence must carry
                # part of the answer, so a neighbour cannot be added only to bring
                # in the question's subject ("A healthy link is active." before
                # "A disconnected link is idle ...").
                answer_stems = {
                    _stem(word) for word in _collapse_acronyms(_words(answer))
                    if word not in _STOPWORDS and _stem(word) not in given
                }

                def carries_answer(sentence: str) -> bool:
                    return bool(answer_stems & {_stem(word) for word in _collapse_acronyms(_words(sentence))})

                def heading(sentence: str) -> bool:
                    # A slide heading ("Sustainability") names the subject; it is not padding.
                    return len(_words(sentence)) <= 4 and not sentence.rstrip().endswith((".", "!", "?"))

                supported = [
                    " ".join(group[start:start + size])
                    for group in by_source
                    for size in (2, 3)
                    for start in range(len(group) - size + 1)
                    if (heading(group[start]) or carries_answer(group[start]))
                    and all(carries_answer(sentence) for sentence in group[start + 1:start + size])
                    and relevant(group, start, start + size)
                    and _sentence_supports_answer(answer, " ".join(group[start:start + size]), given)
                ]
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
            related = [
                s for s in sentences
                if len(_words(s)) >= _MIN_QUOTE_WORDS and prompt_tokens & _meaningful_tokens(s)
            ]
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


class QuizValidationError(GroundedOutputError):
    """Raised when a generated quiz fails deterministic quality checks."""

    def __init__(self, issues: Sequence[QuizValidationIssue]) -> None:
        self.issues = tuple(issues)
        codes = ", ".join(dict.fromkeys(issue.code for issue in self.issues))
        self.retry_hint = (
            f"Failed checks: {codes}. Generate a complete quiz following the same plan. "
            "Choose verbatim quotes from the cited passages first, then write questions and answers "
            "supported by those quotes. Replace a question if its answer cannot be supported."
        )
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
            answer = str(q.correct_answer).strip()
            key = _sql_option_key if _is_sql_mcq(q, answer, options) else str.casefold
            if key(answer) not in {key(o) for o in options}:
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

        given = _question_terms(str(q.question), set(cited_chunks), context)
        if not answer_evidence:
            issues.append(QuizValidationIssue(
                "missing_answer_evidence", "Answer needs a supporting lecture excerpt.", question_id,
            ))
        elif not _evidence_is_cited_quote(answer_evidence, set(cited_chunks), context, given):
            issues.append(QuizValidationIssue(
                "answer_evidence_not_cited",
                "Answer evidence must quote one of the cited lecture chunks.", question_id,
            ))
        elif (not _answer_has_evidence(correct_answer, answer_evidence, given=given)
              or (q.question_type == "mcq" and _sql_quote_conflict(
                  correct_answer, answer_evidence, _cited_sources(set(cited_chunks), context),
              ))):
            issues.append(QuizValidationIssue(
                "answer_unsupported",
                "Correct answer has too little meaningful overlap with its cited evidence.", question_id,
            ))
    return issues
