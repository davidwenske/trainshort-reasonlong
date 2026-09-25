"""The if-parts that hold for a question's two concepts (Section 3.5).

For one pair of concepts in one story, `if_parts` lists every if-part that holds
there. An if-part is a canonical tuple of facts over the placeholders X, Y, Z with
constants kept: any set of up to three facts over X, Y and up to one other
concept Z that holds in the story, in which every placeholder of the then-part
occurs and Z, when it occurs, is tied to X or Y by a fact between two
concepts. No restriction is placed on which relations the facts use or how
they share placeholders.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

from nora.rules import Inequality, Rule, RuleFact

if TYPE_CHECKING:
    from collections.abc import Iterable

    from nora.store import Reads, Unary

X = "X"
Y = "Y"
Z = "Z"
IfPart = tuple[RuleFact, ...]
MAX_FACTS = 3


def canonical_if_part(facts: Iterable[RuleFact]) -> IfPart:
    """The facts in one fixed order."""
    return tuple(sorted(facts, key=lambda fact: (fact.relation, fact.concepts)))


def _unary_facts(store: Reads, concept: int, placeholder: str) -> list[RuleFact]:
    def fact_of(condition: Unary) -> RuleFact:
        relation, value = condition
        return RuleFact(relation, (placeholder,) if value is None else (placeholder, value))

    return [fact_of(condition) for condition in sorted(store.unary(concept), key=str)]


def _hanging(
    store: Reads, concept: int, placeholder: str, excluded: set[int]
) -> dict[int, list[RuleFact]]:
    """Binary facts between the concept and any concept not in `excluded`, in either direction.

    Each is a rule fact keyed by the other concept.
    """
    hangs: dict[int, list[RuleFact]] = {}
    for relation, concepts in store.touching(concept):
        left, right = concepts
        if not (isinstance(left, int) and isinstance(right, int)):
            continue
        other = right if left == concept else left
        if other in excluded or other == concept:
            continue
        rule_fact = RuleFact(relation, (placeholder, Z) if left == concept else (Z, placeholder))
        hangs.setdefault(other, []).append(rule_fact)
    return hangs


def if_parts(
    store: Reads, subject: int, target: int | None, max_facts: int = MAX_FACTS
) -> frozenset[IfPart]:
    """Every if-part of up to ``max_facts`` facts that holds for X=subject and Y=target.

    The limit is three unless a caller lowers it; a lower limit lists exactly the
    if-parts of the three-fact list that have no more facts than it.

    The facts are the binary facts between X and Y, the unary conditions on
    X and on Y, and, for each other concept in turn as Z, the binary facts
    between Z and X or Y and the unary conditions on Z. An if-part is any one,
    two or three of them in which X occurs, Y occurs when there is a target,
    and Z occurs only beside a binary fact that ties it to X or Y.
    """
    excluded = {subject} if target is None else {subject, target}
    base: list[RuleFact] = []
    if target is not None:
        for relation, concepts in store.touching(subject):
            if concepts == (subject, target):
                base.append(RuleFact(relation, (X, Y)))
            elif concepts == (target, subject):
                base.append(RuleFact(relation, (Y, X)))
    base.extend(_unary_facts(store, subject, X))
    from_x = _hanging(store, subject, X, excluded)
    from_y: dict[int, list[RuleFact]] = {}
    if target is not None:
        base.extend(_unary_facts(store, target, Y))
        from_y = _hanging(store, target, Y, excluded)
    needed = (X,) if target is None else (X, Y)

    def complete(if_part: IfPart) -> bool:
        return all(any(placeholder in fact.concepts for fact in if_part) for placeholder in needed)

    found: list[IfPart] = [
        if_part
        for size in range(1, max_facts + 1)
        for if_part in combinations(base, size)
        if complete(if_part)
    ]
    for other in sorted(from_x.keys() | from_y.keys()):
        hangs = from_x.get(other, []) + from_y.get(other, [])
        rest = base + _unary_facts(store, other, Z)
        for tied in range(1, max_facts + 1):
            for chosen in combinations(hangs, tied):
                found.extend(
                    (*chosen, *more)
                    for extra in range(max_facts - tied + 1)
                    for more in combinations(rest, extra)
                    if complete((*chosen, *more))
                )
    return frozenset(canonical_if_part(if_part) for if_part in found)


def to_rule(then_part: RuleFact, if_part: IfPart) -> Rule:
    """A rule from a then-part and an if-part.

    The rule states X != Y when Y is in the then-part, and Z != X when Z occurs,
    with Z != Y too when Y is in the then-part, since evidence never binds Z to
    a concept of the pair.
    """
    inequalities: list[Inequality] = []
    if Y in then_part.concepts:
        inequalities.append(Inequality(X, Y))
    if any(Z in fact.concepts for fact in if_part):
        inequalities.append(Inequality(Z, X))
        if Y in then_part.concepts:
            inequalities.append(Inequality(Z, Y))
    return Rule(then_part, if_part, tuple(inequalities))
