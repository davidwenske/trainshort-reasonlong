"""Tests for the NoRA fact store.

A story's facts are filed as edges in the memory, each under a key binding
its subject's code with its relation's code, and read back by scoring the
concept codebook against the presence floor. Every filed fact reads back, a
key with several values reads every one of them, an edge is read from
either end, a fact already in the store is not filed twice, and on a real
story the store's facts read as a plain Python-set store's do.
"""

from __future__ import annotations

from pathlib import Path

import nora_support
import pytest

import nora.data
import nora.fact_store

OPEC_SPLIT = Path(__file__).parent.parent / "data" / "nora" / "test_subset3_2_OutOfSampleOPEC.csv"
N_BINS = 256


def test_every_filed_fact_reads_back_and_an_unfiled_one_does_not() -> None:
    """Each fact filed reads present under its key, and a fact never filed reads absent."""
    store = nora_support.fact_store(
        [("father_of", (1, 2)), ("belongs_to_group", (1, "male")), ("is_person", (1,))],
        n_bins=N_BINS,
    )
    held = nora_support.held(store)
    assert held == {("father_of", (1, 2)), ("belongs_to_group", (1, "male")), ("is_person", (1,))}
    assert ("father_of", (2, 1)) not in held
    assert ("mother_of", (1, 2)) not in held
    assert ("belongs_to_group", (1, "female")) not in held


def test_a_key_with_four_values_reads_all_four() -> None:
    """A subject with four values under one relation reads every value at the floor."""
    facts = [("parent_of", (0, child)) for child in (1, 2, 3, 4)]
    store = nora_support.fact_store(facts, n_bins=N_BINS)
    assert nora_support.held(store) == set(facts)
    key = (nora_support.DEFAULT_SCOPE, 0, "parent_of", False)
    assert store.read_of([key]) == {key: (1, 2, 3, 4)}
    assert store.read_of([(nora_support.DEFAULT_SCOPE, 0, "sibling_of", False)]) == {}


def test_an_edge_is_read_from_either_end() -> None:
    """A fact between two concepts is found from its subject and from its value."""
    store = nora_support.fact_store([("father_of", (1, 2)), ("father_of", (3, 2))], n_bins=N_BINS)
    key = (nora_support.DEFAULT_SCOPE, 2, "father_of", True)
    assert store.read_of([key]) == {key: (1, 3)}
    reads = nora_support.reads(store)
    assert set(reads.touching(2)) == {("father_of", (1, 2)), ("father_of", (3, 2))}
    assert set(reads.touching(1)) == {("father_of", (1, 2))}
    assert set(reads.touching(4)) == set()


def test_unary_facts_are_read_per_concept() -> None:
    """Tags and arity-one facts come back as (relation, value) pairs, value None for arity one."""
    store = nora_support.fact_store(
        [("belongs_to_group", (1, "male")), ("is_person", (1,)), ("has_property", (1, "no_sons"))],
        n_bins=N_BINS,
    )
    reads = nora_support.reads(store)
    assert reads.unary(1) == frozenset(
        {("belongs_to_group", "male"), ("is_person", None), ("has_property", "no_sons")}
    )
    assert reads.unary(2) == frozenset()


def test_adding_a_held_fact_files_nothing() -> None:
    """The edit reads before writing, so a held fact is not filed again and is not reported new."""
    scope = nora_support.DEFAULT_SCOPE
    store = nora_support.fact_store([("father_of", (1, 2))], n_bins=N_BINS)
    batch = [("father_of", (1, 2)), ("mother_of", (3, 2))]
    assert store.add_scoped({scope: batch}) == {scope: (("mother_of", (3, 2)),)}
    assert store.add_scoped({scope: batch}) == {}
    assert len(nora_support.held(store)) == 2


@pytest.mark.skipif(not OPEC_SPLIT.exists(), reason="published OPEC split not downloaded")
def test_store_answers_every_read_as_the_set_store_on_a_story() -> None:
    """On a real story, the held facts, touching, and unary agree with the set store everywhere."""
    instance = next(iter(nora.data.read_instances(OPEC_SPLIT, limit=1)))
    reference = nora_support.SetStore(instance.facts)
    store = nora_support.fact_store(instance.facts, n_bins=N_BINS)
    reads = nora_support.reads(store)
    assert reads.held() == set(instance.facts)
    assert len(reads.held()) == len(reference)
    for concept in instance.concepts:
        assert set(reads.touching(concept)) == set(reference.touching(concept)), concept
        assert reads.unary(concept) == reference.unary(concept), concept
    assert store.reads > 0


def test_read_all_reads_every_key_in_one_batch() -> None:
    """One batched read reports each key's values."""
    store = nora_support.fact_store(
        [("father_of", (1, 2)), ("father_of", (1, 3)), ("belongs_to_group", (2, "male"))],
        n_bins=N_BINS,
    )
    before = store.reads
    everything = store.read_all()
    assert store.reads == before + len(everything)
    assert everything[(0, 1, "father_of", False)] == (2, 3)
    assert everything[(0, 2, "father_of", True)] == (1,)
    assert everything[(0, 2, "belongs_to_group", False)] == ("male",)
    assert everything[(0, "male", "belongs_to_group", True)] == (2,)


def test_scopes_keep_stories_apart_in_one_store() -> None:
    """Facts filed in one scope read there and nowhere else."""
    store = nora_support.fact_store([("father_of", (1, 2))], n_bins=N_BINS)
    added = store.add_scoped({1: [("father_of", (1, 3))], 2: [("father_of", (1, 2))]})
    assert added == {1: (("father_of", (1, 3)),), 2: (("father_of", (1, 2)),)}
    everything = store.read_all()
    assert everything[(0, 1, "father_of", False)] == (2,)
    assert everything[(1, 1, "father_of", False)] == (3,)
    assert everything[(2, 1, "father_of", False)] == (2,)
    assert nora_support.held(store) == {("father_of", (1, 2))}
    assert nora_support.held(store, 1) == {("father_of", (1, 3))}
    assert sum(len(nora_support.held(store, scope)) for scope in range(3)) == 3


def test_stores_share_one_codebook() -> None:
    """Two stores over one Codes draw the same codes, so a fact reads the same in both."""
    codes = nora.fact_store.nora.codes.Codes(N_BINS, 0)
    first = nora_support.fact_store([("father_of", (1, 2))], codes=codes)
    second = nora_support.fact_store([("father_of", (1, 2))], codes=codes)
    assert nora_support.held(first) == nora_support.held(second) == {("father_of", (1, 2))}
    assert first.codes is second.codes


@pytest.mark.skipif(not OPEC_SPLIT.exists(), reason="published OPEC split not downloaded")
def test_numpy_backend_reads_as_the_jax_backend_on_a_story() -> None:
    """A NumPy-backed store answers every read as the JAX store does, and files a new fact."""
    instance = next(iter(nora.data.read_instances(OPEC_SPLIT, limit=1)))
    codes = nora.fact_store.nora.codes.Codes(N_BINS, 0)
    accelerated = nora_support.fact_store(instance.facts, codes=codes)
    local = nora_support.fact_store(instance.facts, codes=codes, backend="numpy")
    assert local.read_all() == accelerated.read_all()
    new = ("grandparent_of", (instance.concepts[0], instance.concepts[1]))
    assert local.add_scoped({nora_support.DEFAULT_SCOPE: [new]}) == {
        nora_support.DEFAULT_SCOPE: (new,)
    }
    assert new in nora_support.held(local)
