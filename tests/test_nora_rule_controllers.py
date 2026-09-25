"""Tests for NoRA's learned rules: the key, the answer loss, and the training.

Each test ties a piece of `nora.rule_controllers` to something established independently: the
gradient to automatic differentiation, the answer at hard choices to a plain "or", a rule's
support to a count over the questions, the redundancy filter to a plain scan, and the whole
loop to a small world whose rules are known.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import nora_support
import numpy as np
import pytest
import scipy.sparse

import fhm
import nora.codes
import nora.data
import nora.if_parts
import nora.keys
import nora.questions
import nora.rule_controllers as rc
import nora.rules
import nora.stories
from nora.rules import RuleFact

if TYPE_CHECKING:
    from nora.keys import Key

X, Y, Z = nora.if_parts.X, nora.if_parts.Y, nora.if_parts.Z

# The small world of tests/test_nora_learn.py: a parent is a father or a mother, a
# grandparent is a parent's parent.
WORLD = nora.rules.parse_rules(
    """
    parent_of(X,Y) :- father_of(X,Y).
    parent_of(X,Y) :- mother_of(X,Y).
    grandparent_of(X,Z) :- parent_of(X,Y), parent_of(Y,Z).
    """
)
VOCABULARY = ("parent_of", "grandparent_of", "father_of", "mother_of")


def _closed(
    facts: tuple[nora.data.Fact, ...], rules: tuple[nora.rules.Rule, ...]
) -> frozenset[nora.data.Fact]:
    store = nora_support.fact_store(list(facts), n_bins=256)
    nora_support.close(store, rules)
    return nora_support.held(store)


def _story(facts: tuple[nora.data.Fact, ...]) -> nora.stories.Story:
    closure = _closed(facts, WORLD)
    concepts = sorted({t for _, of_fact in facts for t in of_fact if isinstance(t, int)})
    pairs = tuple(
        (s, t, frozenset(r for r in VOCABULARY if (r, (s, t)) in closure))
        for s in concepts
        for t in concepts
        if s != t
    )
    return nora.stories.Story(facts, pairs)


def _kin(start: int, first: str, second: str) -> tuple[nora.data.Fact, ...]:
    return ((f"{first}_of", (start, start + 1)), (f"{second}_of", (start + 1, start + 2)))


STORIES = tuple(
    _story(_kin(3 * at, first, second))
    for at, (first, second) in enumerate(
        [("father", "father"), ("father", "mother"), ("mother", "father"), ("mother", "mother")]
    )
)


def test_the_powered_key_separates_two_if_parts_a_key_without_powers_cannot() -> None:
    """Two if-parts that differ in which fact holds Y and which holds Z.

    A key with every fact at power 1 is the same code for both. With the facts at
    powers 1, 4, 16 the two keys differ, and each equals Equation 6 written out with
    those powers (Appendix B.3).
    """
    one = nora.if_parts.canonical_if_part(
        (RuleFact("aunt_or_uncle_of", (X, Y)), RuleFact("brother_in_law_of", (X, Z)))
    )
    other = nora.if_parts.canonical_if_part(
        (RuleFact("aunt_or_uncle_of", (X, Z)), RuleFact("brother_in_law_of", (X, Y)))
    )
    keys = [(one, nora.keys.BINARY), (other, nora.keys.BINARY)]
    codes = nora.codes.Codes(n_bins=256, seed=0, backend="numpy")
    kind = np.asarray(codes.named_rows(nora.codes.THEN_PART_KIND, [nora.keys.BINARY]))[0]
    unpowered = [
        kind * np.prod(np.asarray(codes.fact_codes(list(if_part))), axis=0) for if_part, _ in keys
    ]
    assert np.abs(unpowered[0] - unpowered[1]).max() < 1e-5

    facts = sorted({fact for if_part, _ in keys for fact in if_part}, key=str)
    tables = rc.key_tables(facts, bins=256, seed=0)
    slots = np.zeros((2, 3), dtype=np.int32)
    for row, (if_part, _) in enumerate(keys):
        for position, fact in enumerate(if_part):
            slots[row, position] = facts.index(fact) + 1
    powered = np.asarray(
        rc.key_signatures(tables, jnp.asarray(slots), jnp.zeros(2, dtype=jnp.int32))
    )
    cosine = np.abs(np.vdot(powered[0], powered[1])) / 256
    assert cosine < 0.5

    shape = np.asarray(codes.named_rows(nora.codes.THEN_PART_KIND, [nora.keys.BINARY]))[0]
    for row, (if_part, _) in enumerate(keys):
        expected = shape.copy()
        for fact, power in zip(if_part, rc.FACT_POWERS, strict=False):
            expected = expected * np.asarray(codes.fact_codes([fact])[0]) ** power
        assert np.abs(powered[row] - expected).max() < 1e-4


def test_at_hard_choices_the_answer_is_a_plain_or_and_a_stated_relation_costs_nothing() -> None:
    """Two questions over three if-parts and two then-parts, every rule kept or left outright."""
    kept, left = (
        -50.0,
        0.0,
    )  # the log-probability of leaving a rule that is kept, and one that is left
    block = rc.StoryBlock(
        key_ids=np.arange(3),
        membership=scipy.sparse.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        gold=np.array([[True, False], [False, False]]),
        stated=np.array([[False, False], [False, True]]),
    )
    right = np.array(
        [[kept, left, left], [left, left, left]]
    )  # then-part 0 kept under if-part 0 only
    loss, _ = rc.answer_loss(right, block)
    assert loss == pytest.approx(0.0, abs=1e-6)

    missing = np.zeros((2, 3))  # nothing kept: the first question's relation is absent
    loss, slope = rc.answer_loss(missing, block)
    assert loss == pytest.approx(-np.log(rc.EPS))
    assert not slope[0, :2].any()  # at the floor the missing relation has no slope in its if-parts
    # Every relation an answer does not name pulls its listed rules toward being left.
    assert np.array_equal(slope, np.array([[0.0, 0.0, -1.0], [-1.0, -1.0, 0.0]]))

    extra = np.array([[kept, left, left], [left, left, kept]])  # then-part 1 kept under if-part 2
    loss, _ = rc.answer_loss(extra, block)
    assert loss == pytest.approx(0.0, abs=1e-6)  # the second question's story states then-part 1

    wrong = np.array(
        [[kept, left, kept], [left, left, left]]
    )  # then-part 0 kept under if-part 2 as well
    loss, _ = rc.answer_loss(wrong, block)
    assert loss == pytest.approx(50.0)  # the second question's answer does not name then-part 0


@pytest.mark.parametrize("weight", [1.0, 12000.0])
def test_a_storys_gradient_is_the_gradient_of_its_loss(weight: float) -> None:
    """The chunked gradient against automatic differentiation of the same loss, written densely.

    At the paper's cross-entropy (weight 1) and with a relation outside an answer
    weighted by the number of training questions.
    """
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    tables = rc.key_tables(round_.facts, bins=64, seed=0)
    controllers = rc.init_controllers(vocabulary, bins=64, seed=1)
    shape = nora.keys.BINARY
    block = round_.blocks[0][shape]
    assert len(block.key_ids) > 4

    def dense(stacked: fhm.ControllerParams) -> jax.Array:
        signatures = rc.key_signatures(
            tables,
            jnp.asarray(round_.slots[block.key_ids]),
            jnp.asarray(round_.shape_index[block.key_ids]),
        )

        def one(weight: jax.Array, bias: jax.Array) -> jax.Array:
            return fhm.option_log_probabilities(fhm.ControllerParams(weight, bias), signatures)

        log_leave = jax.vmap(one)(stacked.weight, stacked.bias)[..., rc.LEAVE]
        log_absent = jnp.asarray(block.membership.toarray(), dtype=jnp.float32) @ log_leave.T
        free = ~block.stated
        named = jnp.asarray(block.gold & free)
        other = jnp.asarray(~block.gold & free)
        present = jnp.maximum(-jnp.expm1(log_absent), rc.EPS)
        return -jnp.sum(jnp.where(named, jnp.log(present), 0.0)) - weight * jnp.sum(
            jnp.where(other, log_absent, 0.0)
        )

    expected_loss, expected = jax.value_and_grad(dense)(controllers[shape])
    loss, gradient = rc.story_gradient(
        controllers, tables, round_, {shape: block}, against_weight=weight
    )
    assert loss == pytest.approx(float(expected_loss), rel=1e-4)
    assert np.allclose(gradient[shape].weight, expected.weight, rtol=1e-3, atol=1e-5)
    assert np.allclose(gradient[shape].bias, expected.bias, rtol=1e-3, atol=1e-5)


def test_a_rule_below_the_floor_explains_nothing_and_is_charged_nothing() -> None:
    """The hard-choice block again, with one rule at a time taken out of the considered rules."""
    kept, left = -50.0, 0.0
    block = rc.StoryBlock(
        key_ids=np.arange(3),
        membership=scipy.sparse.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        gold=np.array([[True, False], [False, False]]),
        stated=np.array([[False, False], [False, True]]),
    )
    right = np.array(
        [[kept, left, left], [left, left, left]]
    )  # then-part 0 kept under if-part 0 only
    allowed = np.ones((2, 3), dtype=bool)
    allowed[0, 0] = False  # the rule that explains the first question is not considered
    loss, slope = rc.answer_loss(right, block, allowed=allowed)
    assert loss == pytest.approx(-np.log(rc.EPS))
    assert slope[0, 0] == 0.0

    wrong = np.array(
        [[kept, left, kept], [left, left, left]]
    )  # then-part 0 kept under if-part 2 as well
    allowed = np.ones((2, 3), dtype=bool)
    allowed[0, 2] = False  # the rule the second question's answer is against is not considered
    loss, slope = rc.answer_loss(wrong, block, allowed=allowed)
    assert loss == pytest.approx(0.0, abs=1e-6)
    assert slope[0, 2] == 0.0


def test_a_rules_support_is_the_questions_that_match_its_if_part_and_name_its_then_part() -> None:
    """Every rule of the small world: its count here against a count over the questions."""
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    counts = rc.support_counts(round_, vocabulary)
    expected: Counter[tuple[object, str]] = Counter()
    for questions in nora.questions.iter_questions(STORIES):
        for question in questions:
            expected.update(
                ((if_part, question.shape), relation)
                for if_part in question.if_parts
                for relation in question.gold
            )
    checked = 0
    for shape in rc.SHAPES:
        for part, relation in enumerate(vocabulary[shape]):
            for at, key in enumerate(round_.keys):
                wanted = expected[key, relation] if key[1] == shape else 0
                assert counts[shape][part, at] == wanted, (key, relation)
                checked += wanted > 0
    assert checked > 0


@pytest.mark.parametrize("start", [1e-6, 1e-9, 1.0 - 1e-6])
def test_the_loss_and_gradient_hold_at_keep_probabilities_near_zero_and_one(start: float) -> None:
    """Every rule at one keep probability: the loss and the gradient against double precision.

    The reference is written out in double precision from the difference of a rule's two
    logits: its leave log-probability is minus the softplus of the difference, the loss's
    slope in the difference is its slope in the leave log-probability times minus the keep
    weight, the gradient's keep row is that slope times the key's unit-length halves, and
    the leave row is the keep row's negative. Single precision cannot hold one minus a
    weight this close to one, so a gradient taken through the leave log-probability alone
    loses its leave row here.
    """
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    tables = rc.key_tables(round_.facts, bins=64, seed=0)
    shift = np.zeros(2, dtype=np.float32)
    shift[rc.KEEP] = np.log(start / (1.0 - start))
    controllers = {
        shape: fhm.ControllerParams(p.weight, p.bias + jnp.asarray(shift))
        for shape, p in rc.init_controllers(vocabulary, bins=64, seed=1).items()
    }
    shape = nora.keys.BINARY
    block = round_.blocks[0][shape]
    scores = rc.log_probabilities(controllers[shape], tables, round_, block.key_ids).astype(
        np.float64
    )
    difference = scores[..., rc.KEEP] - scores[..., rc.LEAVE]
    expected_loss, slope = rc.answer_loss(-np.logaddexp(0.0, difference), block, 12000.0)
    signatures = rc.key_signatures(
        tables,
        jnp.asarray(round_.slots[block.key_ids]),
        jnp.asarray(round_.shape_index[block.key_ids]),
    )
    halves = np.asarray(fhm.signature_halves(signatures)).astype(np.float64)
    keep_row = (slope * -(1.0 / (1.0 + np.exp(-difference)))) @ halves
    top = np.abs(keep_row).max()
    assert top > 0.0

    loss, gradient = rc.story_gradient(
        controllers, tables, round_, {shape: block}, against_weight=12000.0
    )
    weight = np.asarray(gradient[shape].weight, dtype=np.float64)
    assert loss == pytest.approx(expected_loss, rel=1e-4)
    assert np.abs(weight[:, rc.KEEP] - keep_row).max() <= 1e-3 * top
    assert np.abs(weight[:, rc.LEAVE] + keep_row).max() <= 1e-3 * top


def test_scoring_in_chunks_does_not_change_the_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same keys scored five at a time and all at once."""
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    tables = rc.key_tables(round_.facts, bins=64, seed=0)
    controllers = rc.init_controllers(vocabulary, bins=64, seed=1)
    ids = np.nonzero(round_.shape_index == 0)[0]
    whole = rc.log_probabilities(controllers[nora.keys.BINARY], tables, round_, ids)
    monkeypatch.setattr(rc, "KEY_CHUNK", 5)
    chunked = rc.log_probabilities(controllers[nora.keys.BINARY], tables, round_, ids)
    assert whole.shape == chunked.shape == (len(vocabulary[nora.keys.BINARY]), len(ids), 2)
    assert np.allclose(whole, chunked, atol=1e-6)


def _redundant(item: tuple[Key, RuleFact], taken: list[tuple[Key, RuleFact]]) -> bool:
    """Whether a taken rule with the same then-part has some, not all, of the item's facts."""
    (if_part, shape), then_part = item
    facts = set(if_part)
    return any(
        other_shape == shape and other_then_part == then_part and set(other_if_part) < facts
        for (other_if_part, other_shape), other_then_part in taken
    )


def test_the_redundancy_filter_drops_a_rule_whose_if_part_holds_a_kept_rules() -> None:
    """Random rules over a few facts: shortest first, unless an earlier one makes it redundant."""
    rng = random.Random(0)
    facts = [RuleFact(f"r{at}", (X, Y)) for at in range(5)]
    then_parts = [RuleFact("h0", (X, Y)), RuleFact("h1", (X, Y))]
    chosen = list(
        {
            (
                (
                    nora.if_parts.canonical_if_part(rng.sample(facts, rng.randint(1, 3))),
                    nora.keys.BINARY,
                ),
                rng.choice(then_parts),
            )
            for _ in range(60)
        }
    )
    expected: list[tuple[Key, RuleFact]] = []
    for item in sorted(chosen, key=lambda item: (len(item[0][0]), repr(item))):
        if not _redundant(item, expected):
            expected.append(item)
    assert rc.without_redundant(chosen) == expected


def test_the_whole_round_is_the_sum_of_its_stories() -> None:
    """One block for the round against the stories one by one: the same loss and gradient."""
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    tables = rc.key_tables(round_.facts, bins=64, seed=0)
    controllers = rc.start_controllers(vocabulary, len(round_.keys), bins=64, seed=1)
    allowed = {
        shape: counts >= 2 for shape, counts in rc.support_counts(round_, vocabulary).items()
    }
    loss, gradient = rc.story_gradient(
        controllers, tables, round_, rc.whole_round(round_, allowed), 24.0, allowed
    )
    summed = 0.0
    weight = {shape: np.zeros(np.asarray(p.weight).shape) for shape, p in controllers.items()}
    for blocks in round_.blocks:
        value, piece = rc.story_gradient(controllers, tables, round_, blocks, 24.0, allowed)
        summed += value
        for shape, part in piece.items():
            weight[shape] += np.asarray(part.weight, dtype=np.float64)
    assert loss == pytest.approx(summed, rel=1e-6)
    checked = 0
    for shape, expected in weight.items():
        if not expected.size:  # the small world asks about no pair of one concept
            continue
        got = np.asarray(gradient[shape].weight, dtype=np.float64)
        assert np.abs(got - expected).max() <= 1e-3 * np.abs(expected).max()
        checked += 1
    assert checked


def test_a_rule_that_repeats_its_own_if_parts_fact_is_not_considered() -> None:
    """The small world closed under its rules: the rules considered against a plain membership test.

    Every listed rule whose then-part is among its if-part's facts is marked, no other
    is, and none is considered. Closed
    stories list such rules, since their if-parts can hold derived facts.
    """
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, WORLD, vocabulary)
    own = rc.own_fact_rules(round_, vocabulary)
    considered = rc.considered_rules(round_, vocabulary, threshold=1)
    marked = 0
    for shape in rc.SHAPES:
        for part, relation in enumerate(vocabulary[shape]):
            then_part = rc.then_part_of(relation, shape)
            for at, key in enumerate(round_.keys):
                trivial = key[1] == shape and then_part in key[0]
                assert own[shape][part, at] == trivial, (key, then_part)
                assert not (trivial and considered[shape][part, at])
                marked += trivial
    assert marked > 0


def test_every_rule_starts_at_one_over_the_if_parts_listed() -> None:
    """The starting controllers' keep probability for every listed rule, against 1/K."""
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, (), vocabulary)
    tables = rc.key_tables(round_.facts, bins=256, seed=0)
    controllers = rc.start_controllers(vocabulary, len(round_.keys), bins=256, seed=1)
    ids = np.nonzero(round_.shape_index == 0)[0]
    keep = np.exp(
        rc.log_probabilities(controllers[nora.keys.BINARY], tables, round_, ids)[..., rc.KEEP]
    )
    assert np.allclose(keep, 1.0 / len(round_.keys), rtol=0.2)


def _first_round_rules() -> tuple[nora.rules.Rule, ...]:
    """Rules over the stated facts alone, as a first round keeps them: they derive every answer."""
    return nora.rules.parse_rules(
        """
        parent_of(X,Y) :- father_of(X,Y).
        parent_of(X,Y) :- mother_of(X,Y).
        grandparent_of(X,Z) :- father_of(X,Y), father_of(Y,Z).
        grandparent_of(X,Z) :- father_of(X,Y), mother_of(Y,Z).
        grandparent_of(X,Z) :- mother_of(X,Y), father_of(Y,Z).
        grandparent_of(X,Z) :- mother_of(X,Y), mother_of(Y,Z).
        """
    )


def test_a_block_holds_what_the_solvers_closure_holds() -> None:
    """Each question's held relations in a round against the solver's closure of its story."""
    rules = _first_round_rules()
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, rules, vocabulary)
    shape = nora.keys.BINARY
    derived = 0
    for story, blocks in zip(STORIES, round_.blocks, strict=True):
        closure = _closed(story.facts, rules)
        block = blocks[shape]
        assert block.held is not None
        for row, (subject, target, _) in enumerate(story.pairs):
            for part, relation in enumerate(vocabulary[shape]):
                assert block.held[row, part] == ((relation, (subject, target)) in closure)
            derived += int((block.held[row] & ~block.stated[row]).sum())
    assert derived > 0


def test_an_kept_before_rule_is_held_up_by_its_own_answers() -> None:
    """Two rules kept before listed for the same held answers, one of them kept outright.

    The small world closed under a first round's rules and the general grandparent
    rule, all kept before. Each grandparent answer then lists a first-round rule and the
    general one. With the general rule's keep probability at one, each first-round rule is
    still pulled, by its answers times its leave probability over its keep probability: a
    rule kept before does not lose its place to another that covers the same answers.
    """
    general = nora.rules.parse_rules("grandparent_of(X,Z) :- parent_of(X,Y), parent_of(Y,Z).")
    rules = (*_first_round_rules(), *general)
    items = [nora_support.item_of(rule) for rule in rules]
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, rules, vocabulary)
    allowed = rc.considered_rules(round_, vocabulary, threshold=1)
    kept_before = rc.rules_kept_before(round_, vocabulary, items, allowed)
    shape = nora.keys.BINARY
    block = rc.whole_round(round_, allowed)[shape]
    considered = allowed[shape][:, block.key_ids]
    kept = kept_before[shape][:, block.key_ids]
    assert int(kept.sum()) == len(rules)
    key, then_part = items[-1]
    part = vocabulary[shape].index(then_part.relation)
    at = int(np.flatnonzero(block.key_ids == round_.keys.index(key))[0])
    log_leave = np.full(kept.shape, np.log(0.5))
    log_leave[part, at] = -50.0  # the general rule is kept outright
    _, slope = rc.answer_loss(
        log_leave, block, 0.0, considered, kept
    )  # at weight 0 only the pulls remain
    support = np.asarray(
        block.membership.T @ (block.gold & block.held & ~block.stated).astype(np.float64)
    ).T
    others = kept.copy()
    others[part, at] = False
    assert (support[others] > 0).all()
    assert np.allclose(
        slope[others], support[others]
    )  # leave probability over keep probability is 1 at one half
    assert slope[part, at] == pytest.approx(support[part, at] * np.exp(-50.0), rel=1e-6)
    assert not slope[~kept].any()


def test_a_dropped_rule_stays_dropped() -> None:
    """A first round's rules kept before, the controllers then choosing all but one of them.

    That one is dropped, a rule no longer listed is not, and the dropped rule is the
    only considered rule taken out of the next round.
    """
    rules = _first_round_rules()
    items = [nora_support.item_of(rule) for rule in rules]
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, rules, vocabulary)
    allowed = rc.considered_rules(round_, vocabulary, threshold=1)
    kept_before = rc.rules_kept_before(round_, vocabulary, items, allowed)
    unlisted = (
        ((RuleFact("mother_of", (Y, X)), RuleFact("mother_of", (X, Z))), nora.keys.BINARY),
        rc.then_part_of("parent_of", nora.keys.BINARY),
    )
    assert unlisted[0] not in round_.keys
    dropped = rc.newly_dropped([*items, unlisted], items[1:], round_, vocabulary, kept_before)
    assert dropped == {items[0]}
    left = rc.without_dropped(allowed, round_, vocabulary, dropped)
    shape = nora.keys.BINARY
    removed = allowed[shape] & ~left[shape]
    assert int(removed.sum()) == 1
    part = vocabulary[shape].index(items[0][1].relation)
    assert removed[part, round_.keys.index(items[0][0])]


def test_an_answer_the_closure_holds_pulls_only_its_kept_before_rules() -> None:
    """The small world closed under a first round's rules, with those rules kept before.

    Every answer is held, so no considered rule outside the rules kept before is pulled toward
    keep by any answer, each rule kept before is, and with no rule kept before the same
    answers pull other considered rules too.
    """
    rules = _first_round_rules()
    items = [nora_support.item_of(rule) for rule in rules]
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, rules, vocabulary)
    allowed = rc.considered_rules(round_, vocabulary, threshold=1)
    kept_before = rc.rules_kept_before(round_, vocabulary, items, allowed)
    shape = nora.keys.BINARY
    assert int(kept_before[shape].sum()) == len(rules)
    block = rc.whole_round(round_, allowed)[shape]
    assert block.held is not None
    assert not (block.gold & ~block.held).any()
    log_leave = np.full((len(vocabulary[shape]), len(block.key_ids)), np.log(0.5))
    considered = allowed[shape][:, block.key_ids]
    kept = kept_before[shape][:, block.key_ids]
    _, slope = rc.answer_loss(
        log_leave, block, 0.0, considered, kept
    )  # at weight 0 only the pulls remain
    assert (slope[kept] > 0).all()
    assert not slope[~kept].any()
    _, free = rc.answer_loss(log_leave, block, 0.0, considered)
    assert (free[considered & ~kept] > 0).any()


@pytest.mark.parametrize("with_kept_before", [False, True])
@pytest.mark.parametrize("start", [None, 1e-6, 1e-9, 1.0 - 1e-6])
def test_the_rounds_loss_on_the_accelerator_is_the_hosts(
    start: float | None, with_kept_before: bool
) -> None:
    """The whole round at one keep probability: `round_gradient` against `story_gradient`.

    The host's loss and gradient are in double precision; the accelerator's are in
    single precision through the softplus of each rule's logit difference. At the
    round's own start (1/K) and at keep probabilities near zero and near one, with no rule
    kept before and with a first round's rules kept before.
    """
    rules = _first_round_rules()
    vocabulary = rc.then_parts(STORIES)
    round_ = rc.prepare_round(STORIES, rules, vocabulary)
    tables = rc.key_tables(round_.facts, bins=64, seed=0)
    allowed = rc.considered_rules(round_, vocabulary, threshold=2 if not with_kept_before else 1)
    kept_before = (
        rc.rules_kept_before(
            round_, vocabulary, [nora_support.item_of(rule) for rule in rules], allowed
        )
        if with_kept_before
        else None
    )
    blocks = rc.whole_round(round_, allowed)
    if start is None:
        controllers = rc.start_controllers(vocabulary, len(round_.keys), bins=64, seed=1)
    else:
        shift = np.zeros(2, dtype=np.float32)
        shift[rc.KEEP] = np.log(start / (1.0 - start))
        controllers = {
            shape: fhm.ControllerParams(p.weight, p.bias + jnp.asarray(shift))
            for shape, p in rc.init_controllers(vocabulary, bins=64, seed=1).items()
        }
    placed = {
        shape: rc.device_block(
            block,
            round_,
            allowed[shape][:, block.key_ids],
            None if kept_before is None else kept_before[shape][:, block.key_ids],
        )
        for shape, block in blocks.items()
    }
    expected_loss, expected = rc.story_gradient(
        controllers, tables, round_, blocks, 24.0, allowed, kept_before
    )
    loss, gradient = rc.round_gradient(controllers, tables, placed, 24.0)
    assert loss == pytest.approx(expected_loss, rel=1e-4)
    checked = 0
    for shape in blocks:
        for name in ("weight", "bias"):
            want = np.asarray(getattr(expected[shape], name), dtype=np.float64)
            got = np.asarray(getattr(gradient[shape], name), dtype=np.float64)
            assert np.abs(got - want).max() <= 1e-3 * np.abs(want).max(), (shape, name)
            checked += 1
    assert checked


def test_an_if_part_has_the_same_key_in_every_round() -> None:
    """The if-parts listed before and after the stories are closed: the keys of those in both lists.

    The controllers are carried from round to round, so a rule's decision must be read
    from the same key in each.
    """
    vocabulary = rc.then_parts(STORIES)
    first = rc.prepare_round(STORIES, (), vocabulary)
    later = rc.prepare_round(STORIES, WORLD, vocabulary)
    place = {key: at for at, key in enumerate(later.keys)}
    shared = [(at, place[key]) for at, key in enumerate(first.keys) if key in place]
    assert len(shared) > 4
    assert len(later.keys) > len(first.keys)

    def signatures(round_: rc.Round, ids: list[int]) -> np.ndarray:
        tables = rc.key_tables(round_.facts, bins=64, seed=0)
        chosen = np.asarray(ids)
        return np.asarray(
            rc.key_signatures(
                tables, jnp.asarray(round_.slots[chosen]), jnp.asarray(round_.shape_index[chosen])
            )
        )

    before = signatures(first, [at for at, _ in shared])
    after = signatures(later, [at for _, at in shared])
    assert np.abs(before - after).max() < 1e-5


@pytest.mark.parametrize("on_device", [True, False])
def test_training_recovers_a_small_world_from_its_answers(on_device: bool) -> None:
    """Four three-person families; the kept rules derive every answer and nothing outside one.

    With the round's loss summed on the accelerator and on the host.
    """
    rules, reports, _ = rc.learn_rules(
        STORIES,
        seed=0,
        bins=256,
        steps=400,
        threshold=1,
        on_device=on_device,
    )
    assert reports[-1].violations == 0
    for story in STORIES:
        closure = _closed(story.facts, rules)
        for subject, target, gold in story.pairs:
            derived = {r for r in VOCABULARY if (r, (subject, target)) in closure}
            assert derived == gold, (subject, target, sorted(derived), sorted(gold))
