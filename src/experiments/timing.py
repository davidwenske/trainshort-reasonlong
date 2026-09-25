"""The time per training step of each sequence model (Appendix C.4).

Each model's own trainer runs a discarded warm-up, then a short run and, afresh, a long
run, each with its validation checks. The warm-up absorbs start-up and compilation, so the
difference between the long and the short run is training steps and validation checks
alone. ``run.py timing`` writes the rows to ``results/timing.csv``; nothing is written to
the results store.
"""

from __future__ import annotations

import csv
import time
from typing import TYPE_CHECKING, NamedTuple

from experiments import baseline_runners

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from experiments import registry

# The short and the long run, in steps. Their difference is the 500 steps timed.
SHORT_STEPS, LONG_STEPS = 250, 750

# The learning rate of the timed runs. A step's time does not depend on it.
LEARNING_RATE = 1e-4

_HEADER = ("experiment", "short_seconds", "long_seconds", "seconds_per_step")


class TimingRow(NamedTuple):
    """One model's timed runs and its time per step."""

    experiment: str
    short_seconds: float
    long_seconds: float
    seconds_per_step: float


def time_model(spec: registry.ExperimentSpec) -> TimingRow:
    """Time one sequence model's training steps at its own batch size and view.

    Args:
        spec: the sequence model's entry in the registry.

    Returns:
        The seconds of the short and the long run, and their difference per step.
    """
    adapter = baseline_runners.adapter_for(spec)
    model = baseline_runners.build_sequence_model(
        adapter.vocab, spec.architecture, spec.max_position
    )
    validation = adapter.validation_batch()

    def seconds(steps: int) -> float:
        started = time.perf_counter()
        baseline_runners.train_model(
            model.apply,
            model.init(0),
            adapter.train_batches(0),
            steps,
            LEARNING_RATE,
            validation,
            constant_rate=spec.constant_rate,
        )
        return time.perf_counter() - started

    seconds(SHORT_STEPS)
    short, long = seconds(SHORT_STEPS), seconds(LONG_STEPS)
    return TimingRow(spec.name, short, long, (long - short) / (LONG_STEPS - SHORT_STEPS))


def write_timing(path: Path, rows: Iterable[TimingRow]) -> None:
    """Write the timing rows to one CSV, header first, replacing the file."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        writer.writerows(
            (
                row.experiment,
                f"{row.short_seconds:.1f}",
                f"{row.long_seconds:.1f}",
                f"{row.seconds_per_step:.4f}",
            )
            for row in rows
        )
