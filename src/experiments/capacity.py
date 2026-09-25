"""The capacity test of Appendix B.1: each computed capacity beside the loads a probe finds.

A store's bundles are sized by a computed capacity, the largest load at which a read's
failure probability is below :data:`fhm.CAPACITY_TOLERANCE`. The test loads bundles with
random codes at each load and reads every binding back, for each codebook the
experiments read against. ``run.py capacity`` writes the rows to ``results/capacity.csv``.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING, NamedTuple

import fhm
import tasks.possession
import train_eval
import train_eval.clutrr
import train_eval.possession

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

# The seeds the probe is run at.
PROBE_SEEDS = 3

# NoRA's concept codebook grows with the stories it holds; the test reads against two sizes.
NORA_CODEBOOKS = (256, 1024)

PRESENCE, ARGMAX = "presence", "argmax"

_HEADER = (
    "read",
    "codebook",
    "codes",
    "computed",
    *(f"probed_seed{s}" for s in range(PROBE_SEEDS)),
)


class CapacityRow(NamedTuple):
    """One codebook's computed capacity and the capacity the probe finds at each seed."""

    read: str
    codebook: str
    codes: int
    computed: int
    probed: tuple[int, ...]


def capacity_rows(n_bins: int = train_eval.N_BINS) -> list[CapacityRow]:
    """The computed and probed capacities of every codebook the experiments read against.

    A presence read is checked against the presence floor, and an argmax read against
    every other code of the codebook.

    Args:
        n_bins: the number of frequency bins.

    Returns:
        The presence rows, then the argmax rows.
    """
    floor = train_eval.PRESENCE_FLOOR
    people = tasks.possession.N_PEOPLE
    presence = [
        ("possession people", people),
        ("possession people and item names", people + tasks.possession.N_ITEMS),
        ("CLUTRR count totals", 2 * train_eval.clutrr.CLUTRR_TOTAL_SPAN + 1),
        ("CLUTRR label states", train_eval.clutrr.CLUTRR_N_LABELS + 1),
        *(("NoRA concepts", codes) for codes in NORA_CODEBOOKS),
    ]
    argmax = [
        ("possession characters", train_eval.possession.CHAR_VOCAB),
        ("possession people (capacity-mismatch ablation)", people),
    ]
    computed = fhm.presence_capacity(n_bins=n_bins, floor=floor)
    rows = [
        CapacityRow(
            PRESENCE,
            name,
            codes,
            computed,
            tuple(
                fhm.probe_presence_capacity(n_bins, codes, floor, seed)
                for seed in range(PROBE_SEEDS)
            ),
        )
        for name, codes in presence
    ]
    rows.extend(
        CapacityRow(
            ARGMAX,
            name,
            codes,
            fhm.argmax_capacity(n_bins=n_bins, n_codes=codes),
            tuple(fhm.probe_argmax_capacity(n_bins, codes, seed) for seed in range(PROBE_SEEDS)),
        )
        for name, codes in argmax
    )
    return rows


def write_capacity(path: Path, rows: Iterable[CapacityRow]) -> None:
    """Write the capacity rows to one CSV, header first, replacing the file."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        writer.writerows(
            (row.read, row.codebook, row.codes, row.computed, *row.probed) for row in rows
        )
