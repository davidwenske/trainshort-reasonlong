"""The guess by recency on possession, the reference the paper quotes (Sections 3.1 and 4.1).

Nothing here is a trained model. The guess by recency answers with the last
person named with the queried item. ``run.py reference`` writes its accuracy
on every grid cell and on the validation stories to ``results/reference.csv``.
"""

from __future__ import annotations

import csv
import random
from typing import TYPE_CHECKING, NamedTuple

import tasks.possession
from experiments import baseline_runners

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_HEADER = ("task", "measure", "cell", "value", "n")

GUESS_BY_RECENCY = "guess_by_recency"
VALIDATION_CELL = "validation"


class ReferenceRow(NamedTuple):
    """One reference measurement: its task, what it measures, where, its value, and the count."""

    task: str
    measure: str
    cell: str
    value: float
    n: int


def validation_stories(
    pools: tasks.possession.ConceptPools,
) -> list[tasks.possession.PossessionStory]:
    """The 1,000 training-regime stories the possession transformers validate on.

    The same stream, seed and count as `baseline_runners`'s validation batch.
    """
    rng = random.Random(baseline_runners.VALIDATION_STREAM_SEED)
    return [
        baseline_runners.training_regime_story(pools, rng)
        for _ in range(baseline_runners.VALIDATION_STORIES["possession"])
    ]


def _accuracy(stories: list[tasks.possession.PossessionStory]) -> float:
    hits = sum(tasks.possession.guess_by_recency(story) == story.answer_person for story in stories)
    return hits / len(stories)


def possession_rows(pools: tasks.possession.ConceptPools) -> list[ReferenceRow]:
    """The guess by recency's accuracy on every grid cell and on the validation stories.

    An observation of the queried item after its last transfer makes the guess
    wrong. Every evaluation story has one, so the guess answers no grid cell's
    questions; some training-regime stories do not, so it answers part of the
    validation stories.

    Args:
        pools: the concept universe the grids draw from.

    Returns:
        One row per cell, held-out cells first, then their train-concept twins,
        then the validation stories under the cell name ``validation``.
    """
    grids = (
        (tasks.possession.POSSESSION_GRID_CELLS, tasks.possession.eval_stories),
        (
            tasks.possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS,
            tasks.possession.eval_stories_train_concepts,
        ),
    )
    rows: list[ReferenceRow] = []
    for cells, stories_of in grids:
        for cell in cells:
            stories = stories_of(cell, pools)
            rows.append(
                ReferenceRow(
                    "possession", GUESS_BY_RECENCY, cell.name, _accuracy(stories), len(stories)
                )
            )
    stories = validation_stories(pools)
    rows.append(
        ReferenceRow(
            "possession", GUESS_BY_RECENCY, VALIDATION_CELL, _accuracy(stories), len(stories)
        )
    )
    return rows


def write_reference(path: Path, rows: Iterable[ReferenceRow]) -> None:
    """Write the reference rows to one CSV, header first, replacing the file."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        writer.writerows(rows)
