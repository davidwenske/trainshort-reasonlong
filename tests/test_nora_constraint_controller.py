"""Tests for NoRA's learned constraints: a story's versions and the constraints considered.

Each test ties a piece of `nora.constraint_controller` to the solver that scores the
splits: the two-fact limit to the three-fact lister, "an if-part holds in a version" to the
solver finding that version inconsistent, and the answer taken from the versions to the solver's
`answer_many`. A small world first, where a question's answer needs a version dropped, then a
sample of the benchmark.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import nora.codes
import nora.constraint_controller as cc
import nora.data
import nora.if_parts
import nora.rule_controllers as rc
import nora.rules
import nora.solve
import nora.store
from nora.data import Choice, Instance
from nora.rules import Inequality, Rule, RuleFact

X, Y, Z = nora.if_parts.X, nora.if_parts.Y, nora.if_parts.Z
TRAINING = Path(__file__).parent.parent / "data" / "nora" / "training_data_all.csv"
REPORTED = Path(__file__).parent.parent / "results" / "nora" / "seed-0"
requires_nora = pytest.mark.skipif(
    not (TRAINING.exists() and (REPORTED / "rules.txt").exists()),
    reason="NoRA data or seed 0's reported rules not present",
)

# A small world. A parent is a father or a mother, and nobody has two fathers.
RULES = nora.rules.parse_rules(
    """
    parent_of(X,Y) :- father_of(X,Y).
    parent_of(X,Y) :- mother_of(X,Y).
    """
)
TWO_FATHERS = Rule(
    None,
    (RuleFact("father_of", (X, Z)), RuleFact("father_of", (Y, Z))),
    (Inequality(X, Y), Inequality(Z, X), Inequality(Z, Y)),
)


def _instances(start: int) -> list[Instance]:
    """One story: b is c's father, and a is the father of c or of d, which is left open.

    Only the version where a is d's father is true, since c already has a father. The three
    questions ask about a and d, a and c, and b and c.
    """
    a, b, c, d = start, start + 1, start + 2, start + 3
    facts = (("father_of", (b, c)),)
    choices = (Choice("father_of", a, (c, d), exactly_one=True),)
    asked = [
        ((a, d), frozenset({"father_of", "parent_of"})),
        ((a, c), frozenset()),
        ((b, c), frozenset({"father_of", "parent_of"})),
    ]
    return [
        Instance(
            concepts=(a, b, c, d),
            facts=facts,
            choices=choices,
            query=query,
            relation="father_of",
            gold=gold,
            metrics={},
            story=("small", start),
        )
        for query, gold in asked
    ]


SMALL = [instance for start in (0, 10, 20) for instance in _instances(start)]


def _settled(start: int) -> list[Instance]:
    """One story with nothing open: e is g's father and f is g's mother."""
    e, f, g = start, start + 1, start + 2
    facts = (("father_of", (e, g)), ("mother_of", (f, g)))
    asked = [
        ((e, g), frozenset({"father_of", "parent_of"})),
        ((f, g), frozenset({"mother_of", "parent_of"})),
    ]
    return [
        Instance(
            concepts=(e, f, g),
            facts=facts,
            choices=(),
            query=query,
            relation="father_of",
            gold=gold,
            metrics={},
            story=("settled", start),
        )
        for query, gold in asked
    ]


WORLD = [*SMALL, *_settled(30)]


def _stories(instances: list[Instance]) -> dict[tuple[str, int], list[Instance]]:
    grouped: dict[tuple[str, int], list[Instance]] = {}
    for instance in instances:
        grouped.setdefault(instance.story, []).append(instance)
    return grouped


def _limit_holds(reads: nora.store.Reads, pairs: list[tuple[int, int | None]]) -> int:
    checked = 0
    for subject, target in pairs:
        three = nora.if_parts.if_parts(reads, subject, target)
        assert nora.if_parts.if_parts(reads, subject, target, 3) == three
        for limit in (1, 2):
            expected = frozenset(if_part for if_part in three if len(if_part) <= limit)
            assert nora.if_parts.if_parts(reads, subject, target, limit) == expected
        checked += len(three)
    return checked


def _fires_agrees(story: cc.ClosedStory) -> int:
    """Check each listed if-part against the solver, and count the checks.

    An if-part is listed for a version exactly when the solver, given its constraint alone,
    finds that version inconsistent.
    """
    scopes = (story.certain, *story.versions)
    listed = [cc.two_fact_if_parts(reads) for reads in scopes]
    universe = frozenset().union(*listed)
    store = nora.store.ScopedSetStore()
    held: dict[int, frozenset[nora.data.Fact]] = {}
    for scope, reads in enumerate(scopes):
        assert isinstance(reads, nora.solve.Snapshot)
        held[scope] = reads.held()
    store.add_scoped(held)
    for item in universe:
        closed = nora.solve.close_many(store, (cc.constraint_of(item),), range(len(scopes)))
        for scope, mine in enumerate(listed):
            assert (item in mine) == (not closed[scope].consistent), item
    return len(universe)


def _answer(
    story: cc.ClosedStory, subject: int, target: int, dropped: list[bool] | None = None
) -> frozenset[str]:
    """What holds between a pair in every version left; nothing when every version is dropped.

    The versions the rules' constraints match are dropped when ``dropped`` is None.
    """
    out = [not ok for ok in story.consistent] if dropped is None else dropped
    kept = [reads for reads, gone in zip(story.versions, out, strict=True) if not gone]
    if not kept:
        return frozenset()
    return frozenset.intersection(*(cc.relations_between(reads, subject, target) for reads in kept))


def _answers_agree(instances: list[Instance], rules: tuple[Rule, ...]) -> int:
    verdicts = nora.solve.answer_many(instances, rules)
    closed = {
        key: cc.close_story(rows[0].facts, rows[0].choices, rules)
        for key, rows in _stories(instances).items()
    }
    for instance, verdict in zip(instances, verdicts, strict=True):
        mine = _answer(closed[instance.story], *instance.query)
        assert mine == verdict.relations, (
            instance.story,
            instance.query,
            sorted(mine),
            sorted(verdict.relations),
        )
        assert len(closed[instance.story].versions) == verdict.versions
        assert sum(closed[instance.story].consistent) == verdict.consistent
    return len(instances)


def test_the_two_fact_limit_lists_the_three_fact_listers_short_if_parts() -> None:
    """The small world: every version and the certain facts, at every concept and ordered pair."""
    checked = 0
    for rows in _stories(SMALL).values():
        story = cc.close_story(rows[0].facts, rows[0].choices, RULES)
        concepts = rows[0].concepts
        pairs: list[tuple[int, int | None]] = [
            (s, t) for s in concepts for t in (None, *concepts) if t != s
        ]
        for reads in (story.certain, *story.versions):
            checked += _limit_holds(reads, pairs)
    assert checked > 0


def test_an_if_part_is_listed_for_a_version_exactly_when_its_constraint_fires_there() -> None:
    """The small world: every listed two-fact if-part, against the solver in each version."""
    checked = sum(
        _fires_agrees(cc.close_story(rows[0].facts, rows[0].choices, RULES))
        for rows in _stories(SMALL).values()
    )
    assert checked > 0


def test_the_version_to_drop_holds_the_two_fathers_constraint_and_the_true_version_does_not() -> (
    None
):
    """The constraint's if-part is listed in the version where c has two fathers only."""
    rows = _instances(0)
    story = cc.close_story(rows[0].facts, rows[0].choices, RULES)
    item = (nora.if_parts.canonical_if_part(TWO_FATHERS.if_part), cc.AT_PAIR)
    listed = [item in cc.two_fact_if_parts(reads) for reads in story.versions]
    assert listed == [True, False]
    assert item not in cc.two_fact_if_parts(story.certain)
    assert cc.constraint_of(item) == TWO_FATHERS


def test_the_answer_from_the_versions_is_the_solvers_on_the_small_world() -> None:
    """Without the constraint the open question gets no answer; with it, the true one."""
    assert _answers_agree(SMALL, RULES) == len(SMALL)
    assert _answers_agree(SMALL, (*RULES, TWO_FATHERS)) == len(SMALL)
    rows = _instances(0)
    plain = cc.close_story(rows[0].facts, rows[0].choices, RULES)
    assert _answer(plain, *rows[0].query) == frozenset()
    assert _answer(plain, *rows[0].query, dropped=[True, False]) == rows[0].gold
    assert _answer(plain, *rows[0].query, dropped=[True, True]) == frozenset()
    constrained = cc.close_story(rows[0].facts, rows[0].choices, (*RULES, TWO_FATHERS))
    assert constrained.consistent == (False, True)
    for instance in rows:
        assert _answer(constrained, *instance.query) == instance.gold


@requires_nora
@pytest.mark.slow
def test_the_pieces_agree_with_the_solver_on_a_sample_of_training_stories() -> None:
    """Twelve training stories with open facts, under seed 0's reported rules and constraints."""
    rules = nora.rules.parse_rules((REPORTED / "rules.txt").read_text())
    constraints = nora.rules.parse_rules((REPORTED / "constraints.txt").read_text())
    grouped = _stories(list(nora.data.read_instances(TRAINING))[:4000])
    sample = [rows for rows in grouped.values() if rows[0].choices][:12]
    instances = [instance for rows in sample for instance in rows]
    assert _answers_agree(instances, (*rules, *constraints)) == len(instances)
    assert _answers_agree(instances, tuple(rules)) == len(instances)
    checked = 0
    for rows in sample[:3]:
        story = cc.close_story(rows[0].facts, rows[0].choices, rules)
        concepts = sorted(
            {
                concept
                for _, of_fact in story.certain.held()
                for concept in of_fact
                if isinstance(concept, int)
            }
        )
        pairs: list[tuple[int, int | None]] = [
            (s, t) for s in concepts[:6] for t in (None, *concepts[:6]) if t != s
        ]
        checked += _limit_holds(story.versions[0], pairs)
        checked += _fires_agrees(
            cc.ClosedStory(story.certain, story.versions[:2], story.consistent[:2])
        )
    assert checked > 0


def _rows() -> tuple[list[list[Instance]], cc.Rows, int]:
    stories = list(_stories(WORLD).values())
    rows = cc.constraint_rows(stories, RULES)
    two_fathers = rows.considered.index(
        (nora.if_parts.canonical_if_part(TWO_FATHERS.if_part), cc.AT_PAIR)
    )
    return stories, rows, two_fathers


def test_the_rows_are_the_versions_to_drop_and_the_certain_facts() -> None:
    """The small world's rows against the lister: units, certain facts, and counts."""
    stories, rows, two_fathers = _rows()
    # In each open story the question about a and d names two relations, and the first
    # version lacks both.
    assert [(unit.story, unit.question, unit.relation, unit.version) for unit in rows.units] == [
        (story, 0, relation, 0) for story in range(3) for relation in ("father_of", "parent_of")
    ]
    assert rows.pulls.shape == (6, len(rows.considered))
    assert rows.charges.shape == (len(stories), len(rows.considered))
    for unit, row in zip(rows.units, rows.pulls.toarray(), strict=True):
        closed = cc.close_story(stories[unit.story][0].facts, stories[unit.story][0].choices, RULES)
        assert {rows.considered[at] for at in np.flatnonzero(row)} == cc.two_fact_if_parts(
            closed.versions[unit.version]
        )
    for instances, row in zip(stories, rows.charges.toarray(), strict=True):
        closed = cc.close_story(instances[0].facts, instances[0].choices, RULES)
        assert {rows.considered[at] for at in np.flatnonzero(row)} == cc.two_fact_if_parts(
            closed.certain
        ) & set(rows.considered)
    # "Nobody has two fathers" holds in every version to drop and in no certain facts, and
    # three questions support it.
    assert rows.pulls.toarray()[:, two_fathers].all()
    assert not rows.charges.toarray()[:, two_fathers].any()
    assert rows.support[two_fathers] == 3
    assert rows.support.max() == 3


def test_the_loss_is_zero_when_versions_are_dropped_and_nothing_kept_holds_in_certain_facts() -> (
    None
):
    """Hard choices on the small world's rows, through the rule controller's loss."""
    _, rows, two_fathers = _rows()
    _, block = cc.as_round(rows)
    weight, kept, left = 11.0, -50.0, 0.0
    charged = np.asarray(rows.charges.sum(axis=0)).ravel()
    in_certain = int(np.flatnonzero(charged)[0])
    nothing = np.full((1, len(rows.considered)), left)
    loss, _ = rc.answer_loss(nothing, block, weight)
    assert loss == pytest.approx(len(rows.units) * -np.log(rc.EPS))
    right = nothing.copy()
    right[0, two_fathers] = kept
    loss, _ = rc.answer_loss(right, block, weight)
    assert loss == pytest.approx(0.0, abs=1e-6)
    wrong = right.copy()
    wrong[0, in_certain] = kept
    loss, _ = rc.answer_loss(wrong, block, weight)
    assert loss == pytest.approx(weight * 50.0 * charged[in_certain])
    only_wrong = nothing.copy()
    only_wrong[0, in_certain] = kept
    loss, _ = rc.answer_loss(only_wrong, block, weight)
    assert loss >= weight * 50.0 * charged[in_certain]


def test_a_constraints_key_is_equation_7_with_its_own_kind_code() -> None:
    """Every constraint's key against the facts' codes at the powers, bound with its kind code."""
    _, rows, _ = _rows()
    round_, _ = cc.as_round(rows)
    tables = rc.key_tables(round_.facts, bins=256, seed=0, kinds=(cc.CONSTRAINT,))
    keys = np.asarray(
        rc.key_signatures(tables, jnp.asarray(round_.slots), jnp.asarray(round_.shape_index))
    )
    codes = nora.codes.Codes(n_bins=256, seed=0, backend="numpy")
    kind = np.asarray(codes.named_rows(nora.codes.THEN_PART_KIND, [cc.CONSTRAINT]))[0]
    for row, (if_part, _) in enumerate(rows.considered):
        expected = kind.copy()
        for fact, power in zip(if_part, rc.FACT_POWERS, strict=False):
            expected = expected * np.asarray(codes.fact_codes([fact])[0]) ** power
        assert np.abs(keys[row] - expected).max() < 1e-4
    for other in rc.SHAPES:
        rule_kind = np.asarray(codes.named_rows(nora.codes.THEN_PART_KIND, [other]))[0]
        assert np.abs(np.vdot(kind, rule_kind)) / 256 < 0.5
    overlap = np.abs(keys.conj() @ keys.T) / 256
    np.fill_diagonal(overlap, 0.0)
    assert overlap.max() < 0.5


@pytest.mark.parametrize("start", [None, 1e-6, 1.0 - 1e-6])
def test_the_constraint_rows_loss_on_the_accelerator_is_the_hosts(start: float | None) -> None:
    """The small world's rows at one keep probability: `round_gradient` against `story_gradient`."""
    _, rows, _ = _rows()
    round_, block = cc.as_round(rows)
    tables = rc.key_tables(round_.facts, bins=64, seed=0, kinds=(cc.CONSTRAINT,))
    controllers = cc.start_controller(
        len(rows.considered) if start is None else round(1.0 / start) if start < 0.5 else 2,
        bins=64,
        seed=1,
    )
    if start is not None and start > 0.5:
        shift = np.zeros(2, dtype=np.float32)
        shift[rc.KEEP] = np.log(start / (1.0 - start))
        drawn = controllers[cc.CONSTRAINT]
        controllers = {cc.CONSTRAINT: type(drawn)(drawn.weight, drawn.bias + jnp.asarray(shift))}
    allowed = (rows.support >= 1)[None, :]
    expected_loss, expected = rc.story_gradient(
        controllers, tables, round_, {cc.CONSTRAINT: block}, 11.0, {cc.CONSTRAINT: allowed}
    )
    placed = {cc.CONSTRAINT: rc.device_block(block, round_, allowed)}
    loss, gradient = rc.round_gradient(controllers, tables, placed, 11.0)
    assert loss == pytest.approx(expected_loss, rel=1e-4)
    for name in ("weight", "bias"):
        want = np.asarray(getattr(expected[cc.CONSTRAINT], name), dtype=np.float64)
        got = np.asarray(getattr(gradient[cc.CONSTRAINT], name), dtype=np.float64)
        assert np.abs(got - want).max() <= 1e-3 * np.abs(want).max(), name


def test_training_rejects_a_weight_no_larger_than_a_considered_constraints_support() -> None:
    """The weight must exceed every considered constraint's supporting rows."""
    _, rows, _ = _rows()
    with pytest.raises(ValueError, match="supporting rows"):
        cc.learn_constraints(rows, against_weight=6.0, bins=64, steps=1, threshold=1)


@pytest.mark.parametrize("on_device", [True, False])
def test_training_keeps_two_fathers_and_the_solver_then_answers_every_question(
    on_device: bool,
) -> None:
    """The small world end to end: the kept constraints, and the solver with them."""
    stories, rows, two_fathers = _rows()
    learned = cc.learn_constraints(
        rows,
        against_weight=float(len(WORLD)),
        seed=0,
        bins=256,
        steps=400,
        threshold=1,
        on_device=on_device,
    )
    assert len(learned.kept) > 0
    charged = np.asarray(rows.charges.sum(axis=0)).ravel()
    assert not charged[learned.kept].any()
    assert (np.asarray(rows.pulls[:, learned.kept].sum(axis=1)).ravel() > 0).all()
    uncharged = np.flatnonzero((charged == 0) & (rows.support > 0))
    assert two_fathers in uncharged
    assert set(learned.kept) <= set(uncharged)
    verdicts = nora.solve.answer_many(WORLD, (*RULES, *learned.constraints))
    for instance, verdict in zip(WORLD, verdicts, strict=True):
        assert verdict.relations == instance.gold, (instance.story, instance.query)
    plain = nora.solve.answer_many(WORLD, RULES)
    assert sum(
        verdict.relations == instance.gold for instance, verdict in zip(WORLD, plain, strict=True)
    ) < len(WORLD)
    assert stories
