"""Tests for the guess by recency, the reference the paper quotes on possession."""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import tasks.possession
from experiments import reference

if TYPE_CHECKING:
    import pathlib


def test_the_guess_by_recency_answers_no_question_in_any_grid_cell() -> None:
    """One row per cell of both grids, each over 300 stories, and every one at 0%.

    Every evaluation question asks about the focal item past a decoy inserted after its
    last transfer, so the last person named with the item never holds it.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    rows = reference.possession_rows(pools)
    cells = [
        *tasks.possession.POSSESSION_GRID_CELLS,
        *tasks.possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS,
    ]
    grid_rows = [row for row in rows if row.cell != reference.VALIDATION_CELL]
    assert [row.cell for row in grid_rows] == [cell.name for cell in cells]
    assert all(
        (row.task, row.measure, row.n) == ("possession", reference.GUESS_BY_RECENCY, 300)
        for row in grid_rows
    )
    assert all(row.value == 0.0 for row in grid_rows)


def test_the_guess_by_recency_answers_part_of_the_validation_stories() -> None:
    """On the transformers' 1,000 validation stories the guess is right on some and wrong on others.

    A trailing decoy follows the focal item's last transfer in only some training-regime
    stories. The row equals a direct recount over the same stories.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    (row,) = [r for r in reference.possession_rows(pools) if r.cell == reference.VALIDATION_CELL]
    stories = reference.validation_stories(pools)
    assert len(stories) == row.n == 1_000
    recount = sum(
        tasks.possession.guess_by_recency(story) == story.answer_person for story in stories
    )
    assert row.value == recount / 1_000
    assert 0.0 < row.value < 1.0


def test_reference_file_round_trips(tmp_path: pathlib.Path) -> None:
    """The written file reads back row for row."""
    rows = [
        reference.ReferenceRow("possession", reference.GUESS_BY_RECENCY, "d2-i5", 0.0, 300),
        reference.ReferenceRow("possession", reference.GUESS_BY_RECENCY, "validation", 0.5, 1000),
    ]
    path = tmp_path / "reference.csv"
    reference.write_reference(path, rows)
    with path.open(newline="") as handle:
        read = list(csv.DictReader(handle))
    assert [list(row) for row in read] == [["task", "measure", "cell", "value", "n"]] * 2
    assert [
        reference.ReferenceRow(
            row["task"], row["measure"], row["cell"], float(row["value"]), int(row["n"])
        )
        for row in read
    ] == rows
