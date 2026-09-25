"""Tests for the Python-set store that stands in for the bundles (Section 3.4).

The set store has the bundle store's keys, reads, and edits, so the solver runs over
either one unchanged.
"""

from __future__ import annotations

import nora.fact_store
import nora.store

FACTS = (
    ("father_of", (0, 1)),
    ("father_of", (1, 2)),
    ("belongs_to_group", (0, "male")),
    ("has_property", (0, "no_sons")),
    ("is_person", (0,)),
)


def test_the_scoped_set_store_reads_as_the_fact_store_does() -> None:
    """Forward and reverse keys, concept order, new facts only, and scopes apart, as the bundles.

    The same facts filed in the same order into the exact store and the bundle store give
    the same keys with the same values in the same order, the same new facts, and the
    same read count.
    """
    exact = nora.store.ScopedSetStore()
    bundles = nora.fact_store.FactStore(backend="numpy")
    batches = [
        {0: FACTS[:3], 1: FACTS[:1]},
        {0: (*FACTS[2:], ("father_of", (0, 1))), 1: (("mother_of", (3, 1)),)},
        {0: (("father_of", (0, 1)),)},
    ]
    for batch in batches:
        assert exact.add_scoped(batch) == bundles.add_scoped(batch)
    assert exact.read_all() == bundles.read_all()
    keys = [(0, 0, "father_of", False), (0, 1, "father_of", True), (1, 3, "mother_of", False)]
    assert exact.read_of(keys) == bundles.read_of(keys)
    assert exact.read_of([(0, 3, "mother_of", False)]) == {}
    assert exact.reads == bundles.reads
