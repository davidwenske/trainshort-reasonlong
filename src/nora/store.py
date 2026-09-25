"""The interfaces NoRA's stories are read through, and a store over Python sets (Section 3.4).

`Reads` is what the if-part lister reads from one story. `ScopedStore` is the
solver's interface: many stories kept apart by scope, read and edited in
batches. `ScopedSetStore` implements it over Python sets, with
`nora.fact_store.FactStore`'s keys, reads, and edits, so the solver runs
unchanged with a Python set in the store's place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from nora.data import Concept, Fact

# A key of the scoped interface: (scope, subject, relation, reverse), as in `nora.fact_store`.
Key = tuple[int, "Concept", str, bool]

Unary = tuple[str, str | None]


class Reads(Protocol):
    """Exact reads over one story's certain facts."""

    def touching(self, concept: int) -> Sequence[Fact]:
        """Every held binary fact with the concept as either argument."""
        ...

    def unary(self, concept: int) -> frozenset[Unary]:
        """The concept's unary facts as (relation, value), value None for arity one."""
        ...


class ScopedStore(Protocol):
    """The solver's scoped interface: many stories kept apart by scope, read and edited in batches.

    A forward key ``(scope, subject, relation, False)`` reads the values the
    subject holds under the relation, and a reverse key ``(scope, object,
    relation, True)`` reads the subjects holding that object, each in concept
    order (the order concepts were first filed).
    """

    reads: int

    def read_all(self) -> dict[Key, tuple[Concept, ...]]:
        """Every key's values."""
        ...

    def read_of(self, keys: Sequence[Key]) -> dict[Key, tuple[Concept, ...]]:
        """The named keys' values, known keys only."""
        ...

    def add_scoped(self, facts: Mapping[int, Iterable[Fact]]) -> dict[int, tuple[Fact, ...]]:
        """File each scope's facts not already held there, returning those filed."""
        ...


class ScopedSetStore:
    """`nora.fact_store.FactStore`'s scoped interface over Python sets, exact by construction.

    Keys and concepts are registered in the order the bundle store registers
    them, every key of every offered fact, held or not, so reads list the same
    keys with their values in the same concept order. The read counter counts
    key rows read as the bundle store's does, its check of each filed fact included.
    """

    def __init__(self) -> None:
        self.reads = 0
        self._concept_ids: dict[Concept, int] = {}
        self._keys: list[Key] = []
        self._rows: dict[Key, int] = {}
        self._values: list[set[Concept]] = []

    def _register(self, concepts: Iterable[Concept], keys: Iterable[Key]) -> None:
        for concept in concepts:
            self._concept_ids.setdefault(concept, len(self._concept_ids))
        for key in keys:
            if key not in self._rows:
                self._rows[key] = len(self._keys)
                self._keys.append(key)
                self._values.append(set())

    def _values_of(self, rows: Sequence[int]) -> list[tuple[Concept, ...]]:
        if rows and self._concept_ids:
            self.reads += len(rows)
        return [tuple(sorted(self._values[row], key=self._concept_ids.__getitem__)) for row in rows]

    def read_all(self) -> dict[Key, tuple[Concept, ...]]:
        """Every key's values."""
        return dict(zip(self._keys, self._values_of(range(len(self._keys))), strict=True))

    def read_of(self, keys: Sequence[Key]) -> dict[Key, tuple[Concept, ...]]:
        """The named keys' values, known keys only."""
        known = [key for key in dict.fromkeys(keys) if key in self._rows]
        return dict(zip(known, self._values_of([self._rows[key] for key in known]), strict=True))

    def add_scoped(self, facts: Mapping[int, Iterable[Fact]]) -> dict[int, tuple[Fact, ...]]:
        """File each scope's facts not already held there, returning those filed.

        As in the bundle store, every pending fact's presence is read before
        any is filed, so a fact offered twice in one scope's batch is filed once.
        """
        pending = [(scope, fact) for scope, found in facts.items() for fact in dict.fromkeys(found)]
        if not pending:
            return {}
        forward = [(scope, fact[1][0], fact[0], False) for scope, fact in pending]
        backward = [(scope, _value(fact), fact[0], True) for scope, fact in pending]
        self._register(
            (concept for _, fact in pending for concept in (fact[1][0], _value(fact))),
            [*forward, *backward],
        )
        if self._concept_ids:
            self.reads += len(forward)
        new = [
            (scope, fact)
            for (scope, fact), key in zip(pending, forward, strict=True)
            if _value(fact) not in self._values[self._rows[key]]
        ]
        added: dict[int, list[Fact]] = {}
        filed: dict[int, None] = {}
        for scope, fact in new:
            forward_row = self._rows[(scope, fact[1][0], fact[0], False)]
            backward_row = self._rows[(scope, _value(fact), fact[0], True)]
            self._values[forward_row].add(_value(fact))
            self._values[backward_row].add(fact[1][0])
            filed.update({forward_row: None, backward_row: None})
            added.setdefault(scope, []).append(fact)
        # The bundle store reads every filed key once more to check that it reads back.
        self.reads += len(filed)
        return {scope: tuple(found) for scope, found in added.items()}


def _value(fact: Fact) -> Concept:
    """The concept a fact files under its subject, the relation's name for arity one."""
    relation, concepts = fact
    return relation if len(concepts) == 1 else concepts[1]
