"""Reference pieces the NoRA tests check the code against.

A store over plain Python sets that answers exact reads of one story, the solver's
two entry points narrowed to one story, and a rule's key and then-part. None of them
is used outside the tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import nora.codes
import nora.fact_store
import nora.if_parts
import nora.keys
import nora.solve
from nora.rules import RuleFact, is_placeholder

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from nora.data import Fact, Instance
    from nora.keys import Key
    from nora.rules import Rule
    from nora.store import ScopedStore, Unary

# The scope a test's one story is filed under.
DEFAULT_SCOPE = 0


def _is_unary(fact: Fact) -> bool:
    concepts = fact[1]
    return len(concepts) == 1 or (len(concepts) == 2 and isinstance(concepts[1], str))


class SetStore:
    """Exact reads over one story's facts, held in Python sets."""

    def __init__(self, facts: Iterable[Fact] = ()) -> None:
        self._held: set[Fact] = set()
        self._by_relation: dict[str, list[Fact]] = {}
        self._by_concept: dict[int, list[Fact]] = {}
        self._unary: dict[int, set[Unary]] = {}
        self.add(facts)

    def holds(self, fact: Fact) -> bool:
        """Whether the fact is held."""
        return fact in self._held

    def facts(self, relation: str) -> Sequence[Fact]:
        """Every held fact of the relation."""
        return self._by_relation.get(relation, ())

    def touching(self, concept: int) -> Sequence[Fact]:
        """Every held fact between two concepts with this concept at either end."""
        return self._by_concept.get(concept, ())

    def unary(self, concept: int) -> frozenset[Unary]:
        """The concept's own facts as (relation, value), with value None when there is none."""
        return frozenset(self._unary.get(concept, ()))

    def add(self, facts: Iterable[Fact]) -> tuple[Fact, ...]:
        """Hold the facts, returning those not held before."""
        new: list[Fact] = []
        for fact in facts:
            if fact in self._held:
                continue
            self._held.add(fact)
            new.append(fact)
            relation, concepts = fact
            self._by_relation.setdefault(relation, []).append(fact)
            if _is_unary(fact):
                subject = concepts[0]
                if isinstance(subject, int):
                    value = None if len(concepts) == 1 else str(concepts[1])
                    self._unary.setdefault(subject, set()).add((relation, value))
            else:
                for concept in concepts:
                    if isinstance(concept, int):
                        self._by_concept.setdefault(concept, []).append(fact)
        return tuple(new)

    def __len__(self) -> int:
        """The number of held facts."""
        return len(self._held)


def fact_store(
    facts: Iterable[Fact] = (),
    n_bins: int = nora.codes.DEFAULT_BINS,
    codes: nora.codes.Codes | None = None,
    backend: nora.fact_store.Backend = "jax",
) -> nora.fact_store.FactStore:
    """A bundle store holding one story's facts."""
    store = nora.fact_store.FactStore(n_bins=n_bins, codes=codes, backend=backend)
    store.add_scoped({DEFAULT_SCOPE: tuple(facts)})
    return store


def reads(store: ScopedStore, scope: int = DEFAULT_SCOPE) -> nora.solve.Snapshot:
    """One scope's facts as the solver reads them from the store."""
    return nora.solve.snapshots(store).get(scope) or nora.solve.Snapshot({})


def held(store: ScopedStore, scope: int = DEFAULT_SCOPE) -> frozenset[Fact]:
    """Every fact the store reads in one scope."""
    return reads(store, scope).held()


def close(store: ScopedStore, rules: Sequence[Rule]) -> nora.solve.Closure:
    """Apply the rules to the store's one story until no new fact is derived."""
    return nora.solve.close_many(store, rules, [DEFAULT_SCOPE])[DEFAULT_SCOPE]


def answer(instance: Instance, rules: Sequence[Rule]) -> nora.solve.Verdict:
    """Answer one question in its own store."""
    return nora.solve.answer_many([instance], rules)[0]


def item_of(rule: Rule) -> tuple[Key, RuleFact]:
    """A rule's key and then-part, with its placeholders renamed to X, Y and Z.

    The then-part's placeholders become X then Y in order, and the one remaining
    placeholder of the if-part becomes Z.
    """
    assert rule.then_part is not None
    names: dict[str, str] = {}
    for concept in rule.then_part.concepts:
        if is_placeholder(concept) and concept not in names:
            names[concept] = (nora.if_parts.X, nora.if_parts.Y)[len(names)]
    others = dict.fromkeys(
        concept
        for fact in rule.if_part
        for concept in fact.concepts
        if is_placeholder(concept) and concept not in names
    )
    assert len(others) <= 1, rule
    names.update(dict.fromkeys(others, nora.if_parts.Z))

    def rename(fact: RuleFact) -> RuleFact:
        return RuleFact(
            fact.relation, tuple(names.get(concept, concept) for concept in fact.concepts)
        )

    then_part = rename(rule.then_part)
    reflexive = then_part.concepts == (nora.if_parts.X, nora.if_parts.X)
    shape = nora.keys.REFLEXIVE if reflexive else nora.keys.BINARY
    return (
        nora.if_parts.canonical_if_part(rename(fact) for fact in rule.if_part),
        shape,
    ), then_part
