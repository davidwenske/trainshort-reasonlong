"""NoRA harness.

Scores instances by exact match of the answered relation set against gold,
one record per instance with timing and version counts, and summarises the
records by a metric column, by the presence of choices, or by hardness. The
answer function is a parameter, so any solver that returns a verdict is
scored the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from nora.data import Instance
    from nora.rules import Rule


@dataclass(frozen=True)
class Score:
    """One instance's outcome."""

    query: tuple[int, int]
    relation: str
    gold: frozenset[str]
    answered: frozenset[str]
    exact: bool
    versions: int
    consistent: int
    metrics: Mapping[str, float]
    choices: int
    hard: bool
    hard_published: bool = False


class Verdict(Protocol):
    """What a solver reports for one instance."""

    @property
    def versions(self) -> int:
        """How many versions of the story were tried."""
        ...

    @property
    def consistent(self) -> int:
        """How many of them violated no constraint."""
        ...

    @property
    def relations(self) -> frozenset[str]:
        """The relations every consistent version holds between the query pair."""
        ...

    @property
    def hard(self) -> bool:
        """Whether the instance is hard by NoRA's Definition 1."""
        ...


def score_many(
    instances: Iterable[Instance],
    rules: Sequence[Rule],
    answer: Callable[[Sequence[Instance], Sequence[Rule]], Sequence[Verdict]],
) -> list[Score]:
    """Answer the instances together with `answer` and record each against gold."""
    rows = list(instances)
    verdicts = answer(rows, rules)
    return [
        Score(
            query=instance.query,
            relation=instance.relation,
            gold=instance.gold,
            answered=verdict.relations,
            exact=verdict.relations == instance.gold,
            versions=verdict.versions,
            consistent=verdict.consistent,
            metrics=instance.metrics,
            choices=len(instance.choices),
            hard=verdict.hard,
            hard_published=instance.hard_published,
        )
        for instance, verdict in zip(rows, verdicts, strict=True)
    ]


def overall(scores: Sequence[Score]) -> tuple[int, int]:
    """Hits over instances for the whole split."""
    return sum(score.exact for score in scores), len(scores)
