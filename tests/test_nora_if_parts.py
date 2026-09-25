"""Tests for the lister of the if-parts that hold for a question's two concepts.

For one pair of concepts in one story, the lister gives every if-part of up to three facts
that holds there: facts on the pair in either direction, chains through one other
concept, facts about one concept, and facts hanging from the pair to another concept.
If-parts are facts over X, Y, Z with constants, in canonical order, so a parsed rule's
if-part can be looked up among them.
"""

from __future__ import annotations

import nora_support

import nora.if_parts
import nora.rules
from nora.rules import RuleFact

STORY = nora_support.SetStore(
    [
        ("father_of", (0, 1)),
        ("father_of", (1, 2)),
        ("is_male", (1,)),
        ("is_male", (0,)),
        ("no_daughters", (3,)),
        ("grandparent_of", (3, 2)),
        ("aunt_of", (4, 2)),
    ]
)


def test_chain_and_conditioned_chain_if_parts_for_a_pair() -> None:
    """A two-fact path through Z gives the chain if-part, with and without Z's unary facts."""
    found = nora.if_parts.if_parts(STORY, 0, 2)
    chain = (RuleFact("father_of", ("X", "Z")), RuleFact("father_of", ("Z", "Y")))
    assert nora.if_parts.canonical_if_part(chain) in found
    conditioned = (*chain, RuleFact("is_male", ("Z",)))
    assert nora.if_parts.canonical_if_part(conditioned) in found
    with_x = (*chain, RuleFact("is_male", ("X",)))
    assert nora.if_parts.canonical_if_part(with_x) in found
    assert all(len(if_part) <= 3 for if_part in found)


def test_on_pair_and_off_path_if_parts() -> None:
    """A fact on the pair gives one-fact if-parts, and a hanging fact with a condition on Z."""
    found = nora.if_parts.if_parts(STORY, 4, 2)
    assert (RuleFact("aunt_of", ("X", "Y")),) in found
    off_path = nora.if_parts.canonical_if_part(
        (
            RuleFact("aunt_of", ("X", "Y")),
            RuleFact("grandparent_of", ("Z", "Y")),
            RuleFact("no_daughters", ("Z",)),
        )
    )
    assert off_path in found
    assert (RuleFact("grandparent_of", ("Z", "Y")),) not in found
    assert (RuleFact("no_daughters", ("Z",)),) not in found


def test_unary_target_if_parts() -> None:
    """For a unary target, if-parts include one fact touching X, alone or with a condition on Z."""
    found = nora.if_parts.if_parts(STORY, 1, None)
    assert (RuleFact("father_of", ("X", "Z")),) in found
    assert (RuleFact("father_of", ("Z", "X")),) in found
    assert (
        nora.if_parts.canonical_if_part(
            (RuleFact("father_of", ("Z", "X")), RuleFact("is_male", ("Z",)))
        )
        in found
    )
    assert (RuleFact("is_male", ("X",)),) in found


def test_to_rule_states_the_inequalities_evidence_satisfies() -> None:
    """X != Y on a binary then-part, Z != X when Z occurs, and Z != Y too on a binary then-part."""
    if_part = (RuleFact("father_of", ("X", "Z")), RuleFact("father_of", ("Z", "Y")))
    rule = nora.if_parts.to_rule(RuleFact("grandparent_of", ("X", "Y")), if_part)
    assert rule.inequalities == (
        nora.rules.Inequality("X", "Y"),
        nora.rules.Inequality("Z", "X"),
        nora.rules.Inequality("Z", "Y"),
    )
    unary = nora.if_parts.to_rule(RuleFact("is_male", ("X",)), if_part[:1])
    assert unary.inequalities == (nora.rules.Inequality("Z", "X"),)
    on_pair = nora.if_parts.to_rule(
        RuleFact("parent_of", ("X", "Y")), (RuleFact("father_of", ("X", "Y")),)
    )
    assert on_pair.inequalities == (nora.rules.Inequality("X", "Y"),)
    assert (
        nora.if_parts.to_rule(
            RuleFact("is_person", ("X",)), (RuleFact("is_male", ("X",)),)
        ).inequalities
        == ()
    )


def test_hanging_fact_with_a_condition_on_the_other_side() -> None:
    """An if-part may hang from X to Z with a condition on Y and no fact on the pair."""
    store = nora_support.SetStore([("living_in", (0, 5)), ("is_place", (5,)), ("is_place", (6,))])
    found = nora.if_parts.if_parts(store, 0, 6)
    assert (
        nora.if_parts.canonical_if_part(
            (RuleFact("living_in", ("X", "Z")), RuleFact("is_place", ("Y",)))
        )
        in found
    )


def test_to_rule_on_a_reflexive_then_part_states_only_the_z_inequalities() -> None:
    """A then-part naming X twice states no X and Y inequality, only Z apart from X."""
    rule = nora.if_parts.to_rule(
        RuleFact("colleague_of", ("X", "X")), (RuleFact("colleague_of", ("X", "Z")),)
    )
    assert rule.inequalities == (nora.rules.Inequality("Z", "X"),)


def _every_target(concepts: range) -> list[tuple[int, int | None]]:
    """Every ordered pair of distinct concepts, then every concept as a unary target."""
    targets: list[tuple[int, int | None]] = [(a, b) for a in concepts for b in concepts if a != b]
    targets.extend((a, None) for a in concepts)
    return targets


def test_if_parts_may_hold_two_facts_on_the_pair_a_triangle_and_a_bare_hanging_fact() -> None:
    """Two facts on the pair, a triangle, and a pair fact with a bare hanging fact."""
    store = nora_support.SetStore(
        [
            ("sister_of", (0, 1)),
            ("colleague_of", (1, 0)),
            ("mother_of", (2, 0)),
            ("mother_of", (2, 1)),
            ("is_female", (0,)),
        ]
    )
    found = nora.if_parts.if_parts(store, 0, 1)
    two_on_the_pair = nora.if_parts.canonical_if_part(
        (RuleFact("sister_of", ("X", "Y")), RuleFact("colleague_of", ("Y", "X")))
    )
    triangle = nora.if_parts.canonical_if_part(
        (
            RuleFact("sister_of", ("X", "Y")),
            RuleFact("mother_of", ("Z", "X")),
            RuleFact("mother_of", ("Z", "Y")),
        )
    )
    bare_hang = nora.if_parts.canonical_if_part(
        (RuleFact("sister_of", ("X", "Y")), RuleFact("mother_of", ("Z", "X")))
    )
    for if_part in (two_on_the_pair, triangle, bare_hang):
        assert if_part in found


def test_every_if_part_binds_its_then_part_and_ties_z_to_the_pair() -> None:
    """At most three facts; X and Y occur; Z occurs only beside a binary fact to X or Y."""
    for subject, target in _every_target(range(5)):
        for if_part in nora.if_parts.if_parts(STORY, subject, target):
            assert 1 <= len(if_part) <= nora.if_parts.MAX_FACTS
            assert len(set(if_part)) == len(if_part)
            concepts = [concept for fact in if_part for concept in fact.concepts]
            assert "X" in concepts
            assert (target is None) or ("Y" in concepts)
            assert (target is not None) or ("Y" not in concepts)
            if "Z" in concepts:
                assert any(
                    "Z" in fact.concepts and ({"X", "Y"} & set(fact.concepts)) for fact in if_part
                )


def _fact_holds(store: nora_support.SetStore, fact: RuleFact, names: dict[str, int]) -> bool:
    """Whether the story holds the rule fact once its placeholders take the named concepts."""
    if len(fact.concepts) == 2 and all(concept in names for concept in fact.concepts):
        return store.holds((fact.relation, (names[fact.concepts[0]], names[fact.concepts[1]])))
    value = None if len(fact.concepts) == 1 else fact.concepts[1]
    return (fact.relation, value) in store.unary(names[fact.concepts[0]])


def test_every_if_part_holds_for_its_evidence() -> None:
    """Bound to the evidence, and to some other concept as Z, each fact of an if-part is held."""
    concepts = range(5)
    for subject, target in _every_target(concepts):
        names = {"X": subject} if target is None else {"X": subject, "Y": target}
        others = [concept for concept in concepts if concept not in names.values()]
        for if_part in nora.if_parts.if_parts(STORY, subject, target):
            if any("Z" in fact.concepts for fact in if_part):
                assert any(
                    all(_fact_holds(STORY, fact, {**names, "Z": other}) for fact in if_part)
                    for other in others
                )
            else:
                assert all(_fact_holds(STORY, fact, names) for fact in if_part)
