"""Tests for the NoRA solver over the fact store.

Rules are applied by reads of the fact store and then-part facts are written
back by its edit, round after round until nothing is written. A constraint
whose if-part reads present drops the version. An instance's answer is the
intersection over its consistent versions of what the query pair reads.
"""

from __future__ import annotations

from pathlib import Path

import nora_support
import pytest

import nora.data
import nora.rules
import nora.solve

OPEC_SPLIT = Path(__file__).parent.parent / "data" / "nora" / "test_subset3_2_OutOfSampleOPEC.csv"
N_BINS = 256
RULES = nora.rules.parse_rules(
    """
    parent_of(X,Y) :- father_of(X,Y).
    parent_of(X,Y) :- mother_of(X,Y).
    grandparent_of(X,Z) :- parent_of(X,Y), parent_of(Y,Z).
    grandmother_of(X,Z) :- grandparent_of(X,Z), is_female(X).
    sibling_of(X,Y) :- parent_of(Z,X), parent_of(Z,Y), X != Y.
    :- father_of(X,Y), mother_of(X,Y).
    """
)


def test_close_reaches_the_fixpoint_by_reads_and_records_origins() -> None:
    """Closure by reads derives the grandparent and grandmother facts and records each origin."""
    store = nora_support.fact_store(
        [("father_of", (0, 1)), ("father_of", (1, 2)), ("is_female", (0,))],
        n_bins=N_BINS,
    )
    closure = nora_support.close(store, RULES)
    assert ("grandparent_of", (0, 2)) in nora_support.held(store)
    assert ("grandmother_of", (0, 2)) in nora_support.held(store)
    assert ("grandparent_of", (1, 2)) not in nora_support.held(store)
    origin = closure.origin[("grandparent_of", (0, 2))]
    assert origin.rule == 2
    assert origin.support == (("parent_of", (0, 1)), ("parent_of", (1, 2)))
    assert ("father_of", (0, 1)) not in closure.origin
    assert closure.consistent is True
    assert closure.reads > 0


def test_inequalities_hold_between_bound_concepts() -> None:
    """Siblings share a parent and differ, so no concept is its own sibling."""
    store = nora_support.fact_store([("father_of", (0, 1)), ("father_of", (0, 2))], n_bins=N_BINS)
    nora_support.close(store, RULES)
    siblings = {fact for fact in nora_support.held(store) if fact[0] == "sibling_of"}
    assert siblings == {("sibling_of", (1, 2)), ("sibling_of", (2, 1))}


def test_a_constraint_that_reads_present_drops_the_version() -> None:
    """A father who is also the mother violates the constraint, and the closure is inconsistent."""
    store = nora_support.fact_store([("father_of", (0, 1)), ("mother_of", (0, 1))], n_bins=N_BINS)
    assert nora_support.close(store, RULES).consistent is False


def test_answer_intersects_the_consistent_versions() -> None:
    """Versions that disagree on the query leave the intersection empty and mark it hard."""
    instance = nora.data.Instance(
        concepts=(0, 1, 2, 3),
        facts=(("father_of", (1, 2)),),
        choices=(nora.data.Choice("father_of", 0, (1, 3), exactly_one=True),),
        query=(0, 2),
        relation="grandparent_of",
        gold=frozenset(),
        metrics={},
        story=("test", 0),
    )
    verdict = nora_support.answer(instance, RULES)
    assert verdict.versions == 2
    assert verdict.consistent == 2
    assert verdict.relations == frozenset()
    assert verdict.hard is True


@pytest.mark.skipif(not OPEC_SPLIT.exists(), reason="published OPEC split not downloaded")
def test_a_group_solved_in_one_store_answers_as_the_instances_apart() -> None:
    """Instances solved together, one scope per version, get the verdicts they get alone."""
    instances = list(nora.data.read_instances(OPEC_SPLIT, limit=3))
    together = nora.solve.answer_split(instances, RULES, group=2)
    for instance, verdict in zip(instances, together, strict=True):
        alone = nora_support.answer(instance, RULES)
        assert verdict.relations == alone.relations
        assert verdict.versions == alone.versions
        assert verdict.consistent == alone.consistent
        assert verdict.entailed == alone.entailed
        assert verdict.hard is alone.hard


@pytest.mark.skipif(not OPEC_SPLIT.exists(), reason="published OPEC split not downloaded")
def test_a_group_shares_its_store_reads_over_its_instances() -> None:
    """Verdicts of one group carry shares of the group's reads that differ by at most one."""
    instances = list(nora.data.read_instances(OPEC_SPLIT, limit=2))
    together = nora.solve.answer_many(instances, RULES)
    shares = [verdict.reads for verdict in together]
    assert min(shares) > 0
    assert max(shares) - min(shares) <= 1


def test_a_rule_with_a_reflexive_then_part_derives_the_diagonal() -> None:
    """A then-part naming X twice writes r(k,k) for every k the if-part binds."""
    store = nora_support.fact_store([("colleague_of", (1, 2))], n_bins=N_BINS)
    rules = nora.rules.parse_rules("colleague_of(X,X) :- colleague_of(X,Z), Z != X.")
    closure = nora_support.close(store, rules)
    assert closure.consistent
    assert ("colleague_of", (1, 1)) in nora_support.held(store)


GIB = 2**30


def test_the_scorer_takes_the_workers_available_memory_affords_up_to_the_cores() -> None:
    """The pool is sized by memory under the budget, after the reserve, up to the cores."""
    # 30 GiB available on 16 cores: the reserve leaves 26, the budget affords 13.
    assert nora.solve.scorer_workers(30 * GIB, 16) == 13
    # 64 GiB on 8 cores: the cores are the limit.
    assert nora.solve.scorer_workers(64 * GIB, 8) == 8
    # 8 GiB on 16 cores: two workers.
    assert nora.solve.scorer_workers(8 * GIB, 16) == 2
    # Under the reserve: one worker, never zero.
    assert nora.solve.scorer_workers(1 * GIB, 16) == 1
    # Memory unknown: the cores.
    assert nora.solve.scorer_workers(None, 16) == 16


def test_the_scorer_honours_an_explicit_worker_count() -> None:
    """An explicit count from the environment wins over memory and cores."""
    assert nora.solve.scorer_workers(1 * GIB, 16, override="4") == 4


def test_the_worker_budget_clears_the_measured_peak() -> None:
    """The worker budget clears a worker's measured 1.37 GiB peak; the reserve is at least 2 GiB."""
    assert int(1.5 * GIB) <= nora.solve.WORKER_BUDGET
    assert 2 * GIB <= nora.solve.MEMORY_RESERVE


REPORTED = Path(__file__).parent.parent / "results" / "nora" / "seed-0"


@pytest.mark.skipif(
    not (OPEC_SPLIT.exists() and (REPORTED / "rules.txt").exists()),
    reason="published split or seed 0's rules missing",
)
def test_sets_in_place_of_the_bundles_give_every_verdict_unchanged() -> None:
    """The solver over Python sets answers as over the bundles (Section 3.4).

    The first 24 OPEC rows under seed 0's reported rules and constraints: every verdict's
    relations, versions, consistency, entailed facts, hardness, and reads are equal.
    """
    rules = (
        *nora.rules.parse_rules((REPORTED / "rules.txt").read_text()),
        *nora.rules.parse_rules((REPORTED / "constraints.txt").read_text()),
    )
    instances = list(nora.data.read_instances(OPEC_SPLIT, limit=24))
    for start in range(0, len(instances), 2):
        group = instances[start : start + 2]
        over_bundles = nora.solve.answer_many(group, rules, backend="numpy")
        over_sets = nora.solve.answer_many(group, rules, exact=True)
        assert over_sets == over_bundles
