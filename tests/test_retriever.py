"""Tests for Role 2: ``src/retriever.py`` (BM25 passage retrieval)."""

from __future__ import annotations

import pytest

from src.retriever import Retriever, retrieve, tokenize
from src.schemas import LectureChunk


def chunk(chunk_id: str, text: str, topic: str | None = None, page: int = 1) -> LectureChunk:
    return LectureChunk(chunk_id=chunk_id, text=text, topic=topic, page=page, source="lec.pdf")


@pytest.fixture
def lecture() -> list[LectureChunk]:
    return [
        chunk("c1", "A stack is a last in first out structure. Push and pop run in constant time.", "Stacks", 1),
        chunk("c2", "A queue is first in first out. Enqueue adds at the back and dequeue removes at the front.", "Queues", 2),
        chunk("c3", "Breadth-first search explores a graph level by level using a queue.", "Graphs", 3),
        chunk("c4", "Hash tables map keys to buckets. Collisions are resolved by chaining or open addressing.", "Hash Tables", 4),
        chunk("c5", "Binary search trees keep keys sorted; balanced trees give logarithmic search.", "Trees", 5),
    ]


class TestTokenize:
    def test_lowercases_and_drops_stop_words(self):
        assert tokenize("What IS the Stack?") == ["stack"]

    def test_light_plural_stemming(self):
        assert tokenize("trees queries classes stacks") == ["tree", "query", "class", "stack"]

    def test_keeps_words_that_only_look_plural(self):
        assert tokenize("class analysis status") == ["class", "analysis", "status"]

    def test_non_english_letters_are_kept(self):
        assert tokenize("Ağaç yapısı") == ["ağaç", "yapısı"]

    def test_numbers_are_kept(self):
        assert "42" in tokenize("answer 42")


class TestSearch:
    def test_finds_the_relevant_chunk(self, lecture):
        assert [c.chunk_id for c in retrieve(lecture, "How are hash collisions handled?", k=1)] == ["c4"]

    def test_ranks_best_match_first(self, lecture):
        ids = [c.chunk_id for c in retrieve(lecture, "queue first in first out", k=3)]
        assert ids[0] == "c2"
        assert "c3" in ids  # also mentions a queue

    def test_plural_in_question_matches_singular_in_text(self, lecture):
        assert retrieve(lecture, "binary trees", k=1)[0].chunk_id == "c5"

    def test_topic_name_is_searchable(self):
        chunks = [chunk("a", "Plain words only.", "Recursion"), chunk("b", "Other plain words.", "Loops")]
        assert [c.chunk_id for c in retrieve(chunks, "recursion")] == ["a"]

    def test_scores_are_positive_and_sorted(self, lecture):
        hits = Retriever(lecture).search("queue stack search", k=5)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert all(s > 0 for s in scores)

    def test_k_limits_results(self, lecture):
        assert len(retrieve(lecture, "queue search keys", k=2)) == 2

    def test_unrelated_question_returns_nothing(self, lecture):
        assert retrieve(lecture, "photosynthesis in chloroplasts") == []

    def test_question_with_only_stop_words_returns_nothing(self, lecture):
        assert retrieve(lecture, "what is the") == []

    def test_blank_question_returns_nothing(self, lecture):
        assert retrieve(lecture, "   ") == []

    def test_empty_lecture(self):
        assert retrieve([], "anything") == []
        assert len(Retriever([])) == 0

    def test_repeating_a_query_word_does_not_change_the_ranking(self, lecture):
        once = [c.chunk_id for c in retrieve(lecture, "queue", k=5)]
        many = [c.chunk_id for c in retrieve(lecture, "queue queue queue queue", k=5)]
        assert once == many

    def test_ties_keep_lecture_order(self):
        chunks = [chunk("x1", "same words here"), chunk("x2", "same words here")]
        assert [c.chunk_id for c in retrieve(chunks, "words")] == ["x1", "x2"]

    def test_lecture_order_option(self, lecture):
        best_first = [c.chunk_id for c in retrieve(lecture, "queue search keys", k=4)]
        in_order = [c.chunk_id for c in retrieve(lecture, "queue search keys", k=4, in_lecture_order=True)]
        assert sorted(best_first) == sorted(in_order)
        assert in_order == sorted(in_order)

    def test_returns_the_original_chunk_objects(self, lecture):
        assert retrieve(lecture, "stack", k=1)[0] is lecture[0]


class TestTopicFilter:
    def test_restricts_to_given_topics(self, lecture):
        found = retrieve(lecture, "queue", k=5, topics="Graphs")
        assert [c.chunk_id for c in found] == ["c3"]

    def test_topic_matching_ignores_case_and_spacing(self, lecture):
        assert [c.chunk_id for c in retrieve(lecture, "keys", k=5, topics="  hash   TABLES ")] == ["c4"]

    def test_accepts_a_quiz_plan_allocation(self, lecture):
        allocation = {"Stacks": 2, "Queues": 3}
        ids = {c.chunk_id for c in retrieve(lecture, "first in", k=5, topics=allocation)}
        assert ids <= {"c1", "c2"}

    def test_unknown_topic_returns_nothing(self, lecture):
        assert retrieve(lecture, "queue", topics="Sorting") == []

    def test_chunks_without_a_topic_are_excluded_by_a_topic_filter(self):
        chunks = [chunk("a", "queue text"), chunk("b", "queue text", "Queues")]
        assert [c.chunk_id for c in retrieve(chunks, "queue", topics="Queues")] == ["b"]


class TestValidation:
    @pytest.mark.parametrize("k", [0, -1])
    def test_k_must_be_positive(self, lecture, k):
        with pytest.raises(ValueError):
            retrieve(lecture, "queue", k=k)

    @pytest.mark.parametrize("kwargs", [{"k1": -1}, {"b": 1.5}, {"b": -0.1}])
    def test_invalid_bm25_parameters(self, lecture, kwargs):
        with pytest.raises(ValueError):
            Retriever(lecture, **kwargs)

    def test_index_can_be_reused_for_many_questions(self, lecture):
        index = Retriever(lecture)
        assert index.search("stack", 1)[0].chunk.chunk_id == "c1"
        assert index.search("hash collisions", 1)[0].chunk.chunk_id == "c4"
        assert len(index) == 5
