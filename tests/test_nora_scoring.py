"""Tests for the NoRA harness.

Scoring is exact match of the answered relation set against the answer, one
record per question, with the answer function a parameter of the scorer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import nora.data
import nora.rules
import nora.scoring
import nora.solve

if TYPE_CHECKING:
    from collections.abc import Sequence

RULES = nora.rules.parse_rules(
    """
    parent_of(X,Y) :- father_of(X,Y).
    grandparent_of(X,Z) :- parent_of(X,Y), parent_of(Y,Z).
    """
)


def _instance(query: tuple[int, int], gold: frozenset[str], depth: float) -> nora.data.Instance:
    return nora.data.Instance(
        concepts=(0, 1, 2),
        facts=(("father_of", (0, 1)), ("father_of", (1, 2))),
        choices=(),
        query=query,
        relation=next(iter(gold)),
        gold=gold,
        metrics={"Reasoning Depth": depth},
        story=("test", 0),
    )


def _together(
    rows: Sequence[nora.data.Instance], rules: Sequence[nora.rules.Rule]
) -> list[nora.solve.Verdict]:
    return nora.solve.answer_many(rows, rules)


def test_scoring_records_exact_match_per_question() -> None:
    """Each question scores exact when the answered set equals the answer, with its counts."""
    right = _instance((0, 2), frozenset({"grandparent_of"}), 2.0)
    wrong = _instance((0, 2), frozenset({"grandparent_of", "uncle_of"}), 2.0)
    scores = nora.scoring.score_many([right, wrong], RULES, _together)
    assert [score.exact for score in scores] == [True, False]
    assert scores[0].answered == frozenset({"grandparent_of"})
    assert scores[0].versions == 1
    assert scores[0].consistent == 1
    assert nora.scoring.overall(scores) == (1, 2)


def test_scores_carry_the_published_hard_label() -> None:
    """The question's published hard label is copied onto its score."""
    gold = frozenset({"grandparent_of"})
    hard = nora.data.Instance(
        concepts=(0, 1, 2),
        facts=(("father_of", (0, 1)), ("father_of", (1, 2))),
        choices=(),
        query=(0, 2),
        relation="grandparent_of",
        gold=gold,
        metrics={},
        story=("test", 0),
        hard_published=True,
    )
    plain = _instance((0, 2), gold, 2.0)
    (one, two) = nora.scoring.score_many([hard, plain], RULES, nora.solve.answer_split)
    assert one.hard_published
    assert not two.hard_published
