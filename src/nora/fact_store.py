"""The NoRA fact store, filed as bindings in bundles and answered by reads.

A fact `r(a, b)` is one binding, a's subject code bound with r's code and b's
code, filed in a bundle of the key `subject_code(a) ⊙ code(r)`. The same fact
is filed once more under b's subject code with r's code and the reverse code,
so it is read from either end. A tag `p(a, c)` files c as a concept, and
an arity-one fact `p(a)` files the concept named p. A key's bindings fill
one bundle up to the computed presence capacity before the next bundle
opens, and a key reads as the best score over its bundles. A read unbinds
by the key and scores the concept codebook, and every concept that clears
the presence floor is a value of the key. Every edit begins with that
read, so a fact already held is never filed twice. A filed binding that
does not read at the floor is an error, since the capacity is computed for
the floor. Each key's bundle list and bundle loads are kept beside the
bundle pool. A key carries a scope, so one store keeps many stories or
versions apart, each subject's subject code drawn per scope, with one concept
codebook shared by all. With the "jax" backend, reads and edits are two
compiled functions of padded shapes, so a shape compiles once. The class
answers the reads of the `Store` protocol of `nora.store` in scope zero.
"""

from __future__ import annotations

import os
from functools import cache
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

import fhm
import nora.codes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from jax import Array

    from nora.data import Concept, Fact

PRESENCE_FLOOR = 0.5
POOL_START = 256
TABLE_START = 64
READ_CHUNK = 512
REVERSE = "reverse"

type Key = tuple[int, Concept, str, bool]
type Backend = nora.codes.Backend
# Worker processes hold their stores and codebooks with this backend: "numpy" keeps
# the arrays in the process and runs the elementwise products and matrix products
# there, and "jax" uses the accelerator or its CPU backend.
WORKER_BACKEND = cast("Backend", os.environ.get("NORA_WORKER_BACKEND", "numpy"))
# A read over the process's own arrays is chunked so that its key rows times
# their deepest bundle list stays within this many bundle slots.
READ_SLOTS = 8192


class FactStoreError(RuntimeError):
    """A filed binding does not read at the floor."""


@cache
def presence_capacity(n_bins: int, floor: float, seed: int) -> int:
    """The computed presence capacity, evaluated once per process."""
    del seed  # the computed capacity depends on no draw
    return fhm.presence_capacity(n_bins=n_bins, floor=floor)


def _pow2(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


def _name(concept: Concept) -> str:
    return repr(concept)


def _compiled[**P](
    function: Callable[P, Array], static: tuple[str, ...] = ()
) -> Callable[P, Array]:
    """The function compiled once per shape of its array arguments."""
    jit = cast("Callable[..., Callable[P, Array]]", jax.jit)
    return jit(function, static_argnames=static)


def _score(
    pool: Array, key_codes: Array, concept_codes: Array, places: np.ndarray, key_rows: np.ndarray
) -> Array:
    """Best cosine over each key's bundles against every concept, ``[wide, n_table]``."""
    reads = fhm.unbind(pool[places], key_codes[key_rows][:, None, :])
    return fhm.cosine_scores(reads, concept_codes).max(axis=1)


def _edit(
    pool: Array,
    key_codes: Array,
    concept_codes: Array,
    key_rows: np.ndarray,
    concepts: np.ndarray,
    mask: np.ndarray,
    places: np.ndarray,
) -> Array:
    """Add each key's binding with its concept to its bundle, masked entries adding zero."""
    codes = fhm.bind(key_codes[key_rows], concept_codes[concepts]) * mask[:, None]
    return pool.at[places].add(codes)


score = _compiled(_score)
edit = _compiled(_edit)


def _table(code: Array, rows: int) -> Array:
    """An empty code table of `rows` rows."""
    return (code * 0)[None].repeat(rows, 0)


def _score_numpy(
    pool: np.ndarray,
    key_codes: np.ndarray,
    concept_codes: np.ndarray,
    places: np.ndarray,
    key_rows: np.ndarray,
) -> np.ndarray:
    """The read of `_score` in the process's own arrays: unbind, cosine, best over bundles."""
    reads = pool[places] * np.conj(key_codes[key_rows])[:, None, :]
    inner = np.real(reads @ np.conj(concept_codes).T)
    read_norm = np.sqrt(np.sum(np.abs(reads) ** 2, axis=-1).clip(min=fhm.MAGNITUDE_FLOOR**2))
    code_norm = np.sqrt(
        np.sum(np.abs(concept_codes) ** 2, axis=-1).clip(min=fhm.MAGNITUDE_FLOOR**2)
    )
    return (inner / (read_norm[:, :, None] * code_norm)).max(axis=1)


def _edit_numpy(
    pool: np.ndarray,
    key_codes: np.ndarray,
    concept_codes: np.ndarray,
    key_rows: np.ndarray,
    concepts: np.ndarray,
    mask: np.ndarray,
    places: np.ndarray,
) -> np.ndarray:
    """The edit of `_edit` in the process's own arrays, adding in place."""
    codes = key_codes[key_rows] * concept_codes[concepts] * mask[:, None]
    np.add.at(pool, places, codes)
    return pool


class FactStore:
    """Facts as bindings in bundles, kept apart by scope and answered by presence reads."""

    def __init__(
        self,
        n_bins: int = nora.codes.DEFAULT_BINS,
        seed: int = 0,
        floor: float = PRESENCE_FLOOR,
        capacity: int | None = None,
        codes: nora.codes.Codes | None = None,
        backend: Backend = "jax",
    ) -> None:
        self.codes = codes or nora.codes.Codes(n_bins, seed, backend)
        self.floor = floor
        self.capacity = capacity or presence_capacity(n_bins, floor, seed)
        self.reads = 0
        self.backend: Backend = backend
        self._concepts: list[Concept] = []
        self._concept_ids: dict[Concept, int] = {}
        self._concept_codes: Array | np.ndarray = self._table(TABLE_START)
        self._keys: list[Key] = []
        self._rows: dict[Key, int] = {}
        self._key_codes: Array | np.ndarray = self._table(TABLE_START)
        self._bundles: list[list[int]] = []
        self._loads: list[list[int]] = []
        # Bundle 0 stays empty and pads every read.
        self._pool: Array | np.ndarray = self._table(POOL_START)
        self._used = 1

    # --- Codebook ---

    def _table(self, rows: int) -> Array | np.ndarray:
        """An empty code table of `rows` rows in the store's backend."""
        if self.backend == "numpy":
            return np.zeros((rows, self.codes.n_bins), dtype=np.complex64)
        return _table(cast("Array", self.codes.named(nora.codes.MARKER_KIND, "anchor")), rows)

    def _append(
        self, table: Array | np.ndarray, used: int, rows: nora.codes.Table
    ) -> Array | np.ndarray:
        """Write code rows after the used rows of a table, in the store's backend."""
        if self.backend == "numpy":
            return nora.codes.append_rows_numpy(np.asarray(table), used, np.asarray(rows))
        return nora.codes.append_rows(cast("Array", table), used, cast("Array", rows))

    def _register_concepts(self, concepts: Iterable[Concept]) -> None:
        """Give new concepts ids and codes, in one batch."""
        new = [concept for concept in dict.fromkeys(concepts) if concept not in self._concept_ids]
        if not new:
            return
        rows = self.codes.named_rows(nora.codes.CONCEPT_KIND, [_name(concept) for concept in new])
        self._concept_codes = self._append(self._concept_codes, len(self._concepts), rows)
        for concept in new:
            self._concept_ids[concept] = len(self._concepts)
            self._concepts.append(concept)

    def _register_keys(self, keys: Iterable[Key]) -> None:
        """Give new keys rows and codes, in batches of `_slab` keys."""
        new = [key for key in dict.fromkeys(keys) if key not in self._rows]
        for start in range(0, len(new), self._slab(len(new))):
            slab = new[start : start + self._slab(len(new))]
            rows = self._key_codes_of(slab)
            self._key_codes = self._append(self._key_codes, len(self._keys), rows)
            for key in slab:
                self._rows[key] = len(self._keys)
                self._keys.append(key)
                self._bundles.append([])
                self._loads.append([])

    def _slab(self, count: int) -> int:
        """How many keys or bindings one batch of code products holds.

        On the accelerator the batch is the whole count, padded to a
        power of two by its caller. In the process's own arrays a batch
        holds at most `READ_SLOTS` rows, which bounds the products' size.
        """
        return max(1, min(count, READ_SLOTS)) if self.backend == "numpy" else max(count, 1)

    def _key_codes_of(self, keys: Sequence[Key]) -> nora.codes.Table:
        """The keys' codes, each a subject code in its scope bound with the relation and the side.

        Names gather rows of one matrix per kind, and the codes are one
        elementwise product over the gathered rows.
        """
        subject_codes = self.codes.named_rows(
            nora.codes.SUBJECT_KIND, [f"{scope}:{_name(subject)}" for scope, subject, _, _ in keys]
        )
        relations = self.codes.named_rows(
            nora.codes.RELATION_KIND, [relation for _, _, relation, _ in keys]
        )
        sides = self.codes.named_rows(
            nora.codes.SIDE_KIND, [REVERSE if reverse else None for _, _, _, reverse in keys]
        )
        return subject_codes * relations * sides

    def _allocate(self) -> int:
        """Take a fresh bundle from the pool, doubling the pool when it is full."""
        if self._used >= self._pool.shape[0]:
            if self.backend == "numpy":
                grown = np.asarray(self._pool)
                self._pool = np.concatenate([grown, np.zeros_like(grown)], axis=0)
            else:
                pool = cast("Array", self._pool)
                self._pool = jnp.concatenate([pool, pool * 0], axis=0)
        bundle = self._used
        self._used += 1
        return bundle

    # --- Reads ---

    def _read(self, rows: Sequence[int]) -> np.ndarray:
        """Presence of every concept under every key row, ``[len(rows), n_concepts]``.

        Each key's bundles are unbound by the key's code and scored against
        the concept codebook, and the best score over the bundles is
        compared with the floor. On the accelerator chunks of `READ_CHUNK`
        rows are padded to stable shapes. In the process's own arrays each
        chunk is as deep as its own deepest key and holds at most
        `READ_SLOTS` bundle slots.
        """
        n_concepts = len(self._concepts)
        present = np.zeros((len(rows), n_concepts), dtype=bool)
        if not rows or n_concepts == 0:
            return present
        self.reads += len(rows)
        local = self.backend == "numpy"
        deepest = max(1, *(len(self._bundles[row]) for row in rows))
        for start, chunk in self._chunks(rows):
            deep = max(1, *(len(self._bundles[row]) for row in chunk)) if local else _pow2(deepest)
            wide = len(chunk) if local else _pow2(len(chunk))
            places = np.zeros((wide, deep), dtype=np.int64)
            key_rows = np.zeros((wide,), dtype=np.int64)
            for at, row in enumerate(chunk):
                bundles = self._bundles[row]
                places[at, : len(bundles)] = bundles
                key_rows[at] = row
            if self.backend == "numpy":
                scores = _score_numpy(
                    np.asarray(self._pool),
                    np.asarray(self._key_codes),
                    np.asarray(self._concept_codes),
                    places,
                    key_rows,
                )
            else:
                scores = score(
                    cast("Array", self._pool),
                    cast("Array", self._key_codes),
                    cast("Array", self._concept_codes),
                    places,
                    key_rows,
                )
            present[start : start + len(chunk)] = (
                np.asarray(scores)[: len(chunk), :n_concepts] > self.floor
            )
        return present

    def _chunks(self, rows: Sequence[int]) -> list[tuple[int, Sequence[int]]]:
        """The read's chunks as (start, rows), by row count on the accelerator, by slots locally."""
        if self.backend != "numpy":
            return [
                (start, rows[start : start + READ_CHUNK])
                for start in range(0, len(rows), READ_CHUNK)
            ]
        chunks: list[tuple[int, Sequence[int]]] = []
        start = 0
        deep = 1
        for at, row in enumerate(rows):
            deep = max(deep, len(self._bundles[row]))
            if at > start and (at + 1 - start) * deep > READ_SLOTS:
                chunks.append((start, rows[start:at]))
                start = at
                deep = max(1, len(self._bundles[row]))
        chunks.append((start, rows[start:]))
        return chunks

    def _values_of(self, rows: Sequence[int]) -> list[tuple[Concept, ...]]:
        """The concepts present under each key row, in concept order."""
        present = self._read(rows)
        return [
            tuple(self._concepts[at] for at in np.flatnonzero(present[index]))
            for index in range(len(rows))
        ]

    def read_all(self) -> dict[Key, tuple[Concept, ...]]:
        """Every key's values, from one batched read over every key."""
        rows = list(range(len(self._keys)))
        return dict(zip(self._keys, self._values_of(rows), strict=True))

    def read_of(self, keys: Sequence[Key]) -> dict[Key, tuple[Concept, ...]]:
        """The named keys' values, from one batched read over them."""
        known = [key for key in dict.fromkeys(keys) if key in self._rows]
        rows = [self._rows[key] for key in known]
        return dict(zip(known, self._values_of(rows), strict=True))

    def add_scoped(self, facts: Mapping[int, Iterable[Fact]]) -> dict[int, tuple[Fact, ...]]:
        """File each scope's facts not already held there, one read and one edit for all."""
        pending = [(scope, fact) for scope, found in facts.items() for fact in dict.fromkeys(found)]
        if not pending:
            return {}
        self._register_concepts(
            concept for _, fact in pending for concept in (fact[1][0], _value(fact))
        )
        forward = [(scope, fact[1][0], fact[0], False) for scope, fact in pending]
        backward = [(scope, _value(fact), fact[0], True) for scope, fact in pending]
        self._register_keys([*forward, *backward])
        present = self._read([self._rows[key] for key in forward])
        new = [
            (scope, fact)
            for at, (scope, fact) in enumerate(pending)
            if not present[at, self._concept_ids[_value(fact)]]
        ]
        bindings = [
            (self._rows[key], self._concept_ids[concept])
            for scope, fact in new
            for key, concept in (
                ((scope, fact[1][0], fact[0], False), _value(fact)),
                ((scope, _value(fact), fact[0], True), fact[1][0]),
            )
        ]
        self._file(bindings)
        added: dict[int, list[Fact]] = {}
        for scope, fact in new:
            added.setdefault(scope, []).append(fact)
        return {scope: tuple(found) for scope, found in added.items()}

    def _file(self, bindings: list[tuple[int, int]]) -> None:
        """File each (key row, concept) binding by count into its key's bundles, then read.

        Raises:
            FactStoreError: A filed binding does not read at the floor.
        """
        if not bindings:
            return
        rows: list[int] = []
        places: list[int] = []
        for row, _concept in bindings:
            bundles, loads = self._bundles[row], self._loads[row]
            if not loads or loads[-1] >= self.capacity:
                bundles.append(self._allocate())
                loads.append(0)
            loads[-1] += 1
            rows.append(row)
            places.append(bundles[-1])
        wide = _pow2(len(bindings))
        pad = wide - len(bindings)
        key_rows = np.array([*rows, *([0] * pad)])
        concepts = np.array([*(concept for _, concept in bindings), *([0] * pad)])
        mask = np.array([*([1.0] * len(bindings)), *([0.0] * pad)])
        bundles = np.array([*places, *([0] * pad)])
        if self.backend == "numpy":
            pool = np.asarray(self._pool)
            slab = self._slab(len(bindings))
            for start in range(0, len(bindings), slab):
                stop = start + slab
                pool = _edit_numpy(
                    pool,
                    np.asarray(self._key_codes),
                    np.asarray(self._concept_codes),
                    key_rows[start:stop],
                    concepts[start:stop],
                    mask[start:stop],
                    bundles[start:stop],
                )
            self._pool = pool
        else:
            self._pool = edit(
                cast("Array", self._pool),
                cast("Array", self._key_codes),
                cast("Array", self._concept_codes),
                key_rows,
                concepts,
                mask,
                bundles,
            )
        distinct = list(dict.fromkeys(rows))
        present = self._read(distinct)
        index = {row: at for at, row in enumerate(distinct)}
        missed = sum(1 for row, concept in bindings if not present[index[row], concept])
        if missed:
            msg = f"{missed} filed bindings do not read at the floor {self.floor}"
            raise FactStoreError(msg)


def _value(fact: Fact) -> Concept:
    """The concept a fact files under its subject, the relation's name for arity one."""
    relation, concepts = fact
    return relation if len(concepts) == 1 else concepts[1]
