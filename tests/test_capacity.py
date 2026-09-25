"""Tests for the capacity test of Appendix B.1.

The rows pair each codebook's computed capacity with the capacity the probe finds at each
seed, the presence rows share one computed capacity, and the file round-trips.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import fhm
import train_eval
from experiments import capacity

if TYPE_CHECKING:
    import pathlib

    import pytest


def test_the_rows_pair_each_computed_capacity_with_its_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six presence rows at the one presence capacity, two argmax rows, three probes each."""
    probes: list[tuple[str, int, int]] = []

    def presence(n_bins: int, n_codes: int, floor: float, seed: int) -> int:
        assert (n_bins, floor) == (train_eval.N_BINS, train_eval.PRESENCE_FLOOR)
        probes.append((capacity.PRESENCE, n_codes, seed))
        return 2

    def argmax(n_bins: int, n_codes: int, seed: int) -> int:
        assert n_bins == train_eval.N_BINS
        probes.append((capacity.ARGMAX, n_codes, seed))
        return 11

    monkeypatch.setattr(fhm, "probe_presence_capacity", presence)
    monkeypatch.setattr(fhm, "probe_argmax_capacity", argmax)
    rows = capacity.capacity_rows()
    assert [row.read for row in rows] == [capacity.PRESENCE] * 6 + [capacity.ARGMAX] * 2
    assert [row.codes for row in rows] == [12, 352, 181, 21, 256, 1024, 128, 12]
    presence_capacity = fhm.presence_capacity(
        n_bins=train_eval.N_BINS, floor=train_eval.PRESENCE_FLOOR
    )
    assert {row.computed for row in rows[:6]} == {presence_capacity}
    assert [row.computed for row in rows[6:]] == [
        fhm.argmax_capacity(n_bins=train_eval.N_BINS, n_codes=128),
        fhm.argmax_capacity(n_bins=train_eval.N_BINS, n_codes=12),
    ]
    assert all(len(row.probed) == capacity.PROBE_SEEDS for row in rows)
    assert probes == [
        (row.read, row.codes, seed) for row in rows for seed in range(capacity.PROBE_SEEDS)
    ]


def test_the_capacity_file_round_trips(tmp_path: pathlib.Path) -> None:
    """The written file holds the header and one line per row."""
    rows = [capacity.CapacityRow(capacity.PRESENCE, "possession people", 12, 2, (2, 2, 3))]
    capacity.write_capacity(tmp_path / "capacity.csv", rows)
    assert (tmp_path / "capacity.csv").read_text().splitlines() == [
        "read,codebook,codes,computed,probed_seed0,probed_seed1,probed_seed2",
        "presence,possession people,12,2,2,2,3",
    ]
