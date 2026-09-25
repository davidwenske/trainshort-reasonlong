"""Tests for the questions a round of NoRA's rule learning lists.

Each training question is listed with the relations its story already holds between its
two concepts.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import nora.data
import nora.questions
import nora.stories

TRAINING = Path(__file__).parent.parent / "data" / "nora" / "training_data_all.csv"
requires_nora = pytest.mark.skipif(not TRAINING.exists(), reason="NoRA training data not present")


def _stories(count: int) -> tuple[nora.stories.Story, ...]:
    rows = list(nora.data.read_instances(TRAINING))[:4000]
    return tuple(nora.stories.gather(rows).values())[:count]


@requires_nora
def test_a_question_holds_the_relations_its_closed_story_already_states() -> None:
    """With no rules, a question holds the relations the story states between its pair."""
    stories = _stories(8)
    for story, questions in zip(stories, nora.questions.iter_questions(stories), strict=True):
        explicit: dict[tuple[object, object], set[str]] = {}
        for relation, concepts in story.facts:
            if len(concepts) == 2:
                explicit.setdefault((concepts[0], concepts[1]), set()).add(relation)
        for question in questions:
            assert question.held == frozenset(explicit.get((question.subject, question.target), ()))
