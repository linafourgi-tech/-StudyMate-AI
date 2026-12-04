"""Benchmark-only, deterministic template question generator (no LLM, no network).

This is NOT application code and NOT the project's annotated-fact baseline
(``src.evaluation.template_based_question``), which needs a human to type a fact
and three distractors for every question and so cannot run on a lecture PDF.

To compare methods on identical input, this generator reads the same lecture
chunks the app produces and applies fixed cloze templates:

* MCQ  : pick the first complete sentence of a planned topic, blank its most
         specific term (highest inverse document frequency across the lecture),
         and use three other specific terms from other passages as distractors.
* Short: same sentence selection, blank the most specific term, no options.

Evidence is the unmodified source sentence; the page is the chunk's page.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from src.prompts import chunks_for_topics
from src.question_validator import evidence_sentences
from src.schemas import LectureChunk

_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿİıŞşĞğÇçÜüÖö][A-Za-zÀ-ÖØ-öø-ÿİıŞşĞğÇçÜüÖö\-]{3,}")
_STOP = set("""
about above after again against also among another because been before being below between both but cannot
could does doing down during each from further have having here hers herself himself into itself just more most
must only other ought ours ourselves over same should some such than that their theirs them themselves then
there these they this those through under until very were what when where which while whom will with would
your yours yourself yourselves include includes including involves involve ensure ensures ensuring provide
provides providing within without across various using used make makes made well many much like
""".split())


def _terms(text: str) -> list[str]:
    return [w for w in _WORD.findall(text) if w.lower() not in _STOP]


def _idf(chunks: Sequence[LectureChunk]) -> dict[str, float]:
    df = Counter()
    for chunk in chunks:
        df.update({t.lower() for t in _terms(chunk.text)})
    n = len(chunks)
    return {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}


def _sentence(chunks: Sequence[LectureChunk]) -> tuple[str, LectureChunk] | None:
    for chunk in chunks:
        for sentence in evidence_sentences(chunk.text):
            words = sentence.split()
            # Skip abbreviation false-ends such as "... practices Assoc." (title-page affiliations).
            if words and re.fullmatch(r"[A-Z][a-z]{0,5}\.", words[-1]):
                continue
            if sentence.endswith(".") and 6 <= len(words) <= 40 and len(_terms(sentence)) >= 3:
                return sentence.lstrip("•▪-–* ").strip(), chunk
    return None


def _key_term(sentence: str, idf: dict[str, float]) -> str | None:
    candidates = _terms(sentence)
    if not candidates:
        return None
    # Most specific term; ties broken by length then first occurrence (deterministic).
    return max(candidates, key=lambda t: (round(idf.get(t.lower(), 0.0), 6), len(t), -candidates.index(t)))


def _distractors(answer: str, source: LectureChunk, sentence: str, chunks: Sequence[LectureChunk],
                 idf: dict[str, float]) -> list[str]:
    seen = {answer.lower()} | {t.lower() for t in _terms(sentence)}
    pool = []
    for chunk in chunks:
        if chunk.chunk_id == source.chunk_id:
            continue
        for term in _terms(chunk.text):
            key = term.lower()
            if key in seen or abs(len(term) - len(answer)) > 4 or term[0].isupper() != answer[0].isupper():
                continue
            seen.add(key)
            pool.append(term)
    # Prefer the same word ending (a crude part-of-speech match), then similar length,
    # then specificity; the final key keeps the order deterministic.
    suffix = answer.lower()[-3:]
    pool.sort(key=lambda t: (t.lower()[-3:] != suffix, abs(len(t) - len(answer)),
                             -round(idf.get(t.lower(), 0.0), 6), t.lower()))
    return pool[:3]


def generate(type_plan: dict[str, dict[str, int]], chunks: Sequence[LectureChunk]) -> dict:
    """Return {"questions": [...], "failures": [...]} for a topic -> {mcq, short} plan."""
    idf = _idf(chunks)
    questions, failures = [], []
    for topic, counts in type_plan.items():
        topic_chunks = chunks_for_topics(chunks, topic)
        for kind in ("mcq", "short"):
            for _ in range(counts.get(kind, 0)):
                picked = _sentence(topic_chunks)
                if picked is None:
                    failures.append({"topic": topic, "type": kind, "reason": "no complete sentence in topic passages"})
                    continue
                sentence, chunk = picked
                answer = _key_term(sentence, idf)
                if answer is None:
                    failures.append({"topic": topic, "type": kind, "reason": "no blankable term"})
                    continue
                blanked = re.sub(rf"\b{re.escape(answer)}\b", "_____", sentence, count=1)
                qid = f"q{len(questions) + 1}"
                if kind == "mcq":
                    wrong = _distractors(answer, chunk, sentence, chunks, idf)
                    options = sorted([answer, *wrong], key=lambda o: o.lower())
                    questions.append({"question_id": qid, "topic": topic, "question_type": "mcq",
                                      "question": f"According to the lecture, which term completes the statement? \"{blanked}\"",
                                      "options": options, "correct_answer": answer, "page": chunk.page,
                                      "cited_chunks": [chunk.chunk_id], "answer_evidence": sentence})
                else:
                    questions.append({"question_id": qid, "topic": topic, "question_type": "short",
                                      "question": f"According to the lecture, fill in the missing term: \"{blanked}\"",
                                      "options": [], "correct_answer": answer, "page": chunk.page,
                                      "cited_chunks": [chunk.chunk_id], "answer_evidence": sentence})
    return {"questions": questions, "failures": failures}
