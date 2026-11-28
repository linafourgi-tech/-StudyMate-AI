"""Passage retrieval: find the lecture chunks most relevant to a question (Role 2).

This is the "retrieval-based LLM" approach the project plan asks the team to
compare with template-based generation and full-context prompting. It also
fills blocker B4 in ``docs/INTEGRATION.md``: choosing chunks for tutor
questions, which ``chunks_for_topics`` (selection by topic only) cannot do.

The ranking function is BM25, a standard keyword-matching score. It needs no
API key, no network access and no extra packages, so it is fast, free and
reproducible, which suits benchmarking. Its weakness is that it only matches
words: a question that uses different wording from the lecture ("sorting
speed" vs "time complexity") can miss the right passage. Embedding-based
retrieval would be the natural next step.

Typical use::

    best = retrieve(chunks, "What is the time complexity of quicksort?", k=4)
    prepared = prepare_grounded_request(task, best, question)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .prompts import chunks_for_topics
from .schemas import LectureChunk

__all__ = ["RetrievedChunk", "Retriever", "retrieve", "tokenize"]

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in "
    "into is it its may might of on or our shall should so than that the their them then there "
    "these they this to was we were what when where which who whom why will with would you your".split()
)


def _stem(word: str) -> str:
    """Very light plural stemming: trees -> tree, queries -> query, classes -> class."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("sses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case words without stop words, lightly stemmed."""
    return [_stem(w) for w in _WORD.findall(text.casefold()) if w not in _STOPWORDS]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: LectureChunk
    score: float


class Retriever:
    """BM25 index over a lecture's chunks.

    The chunk's topic is indexed together with its text, so a question that
    names a topic ("explain binary trees") also finds chunks filed under it.
    Build the index once per lecture and call ``search`` for each question.
    """

    def __init__(self, chunks: Iterable[LectureChunk], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be >= 0 and b must be between 0 and 1")
        self._chunks = tuple(chunks)
        self._k1, self._b = k1, b
        self._term_counts = [
            Counter(tokenize(f"{c.topic or ''} {c.text}")) for c in self._chunks
        ]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        total = len(self._chunks)
        self._avg_length = (sum(self._lengths) / total) if total else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        self._idf = {
            term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in document_frequency.items()
        }

    def __len__(self) -> int:
        return len(self._chunks)

    def _score(self, index: int, query_terms: Sequence[str]) -> float:
        counts, length = self._term_counts[index], self._lengths[index]
        norm = 1 - self._b + self._b * (length / self._avg_length if self._avg_length else 1)
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf:
                score += self._idf[term] * tf * (self._k1 + 1) / (tf + self._k1 * norm)
        return score

    def search(
        self,
        query: str,
        k: int = 5,
        topics: str | Iterable[str] | None = None,
    ) -> list[RetrievedChunk]:
        """The ``k`` best chunks for ``query``, highest score first.

        Only chunks that share at least one word with the query are returned,
        so the result can be shorter than ``k`` (or empty). Callers should treat
        an empty result as "the lecture does not seem to cover this". ``topics``
        limits the search to chunks of those topics (same matching rules as
        ``chunks_for_topics``). Equal scores keep lecture order.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        query_terms = list(dict.fromkeys(tokenize(query)))  # each query word counts once
        if not query_terms or not self._chunks:
            return []
        allowed: set[str] | None = None
        if topics is not None:
            allowed = {c.chunk_id for c in chunks_for_topics(self._chunks, topics)}
        scored = [
            (self._score(i, query_terms), i)
            for i, chunk in enumerate(self._chunks)
            if allowed is None or chunk.chunk_id in allowed
        ]
        ranked = sorted(((s, i) for s, i in scored if s > 0), key=lambda pair: (-pair[0], pair[1]))
        return [RetrievedChunk(self._chunks[i], round(s, 6)) for s, i in ranked[:k]]


def retrieve(
    chunks: Iterable[LectureChunk],
    query: str,
    k: int = 5,
    *,
    topics: str | Iterable[str] | None = None,
    in_lecture_order: bool = False,
) -> list[LectureChunk]:
    """Convenience wrapper: the ``k`` most relevant chunks for ``query``.

    By default the best chunk comes first. With ``in_lecture_order=True`` the
    same chunks are returned in the order they appear in the lecture, which
    reads better inside a prompt. Builds an index on every call; use
    ``Retriever`` directly when asking several questions about one lecture.
    """
    chunks = list(chunks)
    hits = Retriever(chunks).search(query, k, topics)
    found = [hit.chunk for hit in hits]
    if in_lecture_order:
        position = {c.chunk_id: i for i, c in enumerate(chunks)}
        found.sort(key=lambda c: position[c.chunk_id])
    return found
