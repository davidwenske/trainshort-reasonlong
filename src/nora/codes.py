"""NoRA's codes for relations, concepts, and facts, drawn by name.

Each name's code is drawn from a seed fixed by the codebook's seed, the
name's kind, and the name, so a name has the same code on every call. A
fact's code binds its relation's code with each concept's code raised to the
power of the concept's place; binding commutes, so the power keeps the order of
the concepts. Codes are built in batches: names gather rows of one table per
kind, and fact codes are elementwise products of gathered rows. A codebook
keeps its tables in JAX arrays, or in NumPy arrays with the "numpy" backend;
either backend draws new codes with JAX.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

import fhm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax import Array

    from nora.rules import RuleFact

type Backend = Literal["jax", "numpy"]
type Table = Array | np.ndarray

DEFAULT_BINS = 256
SEED_SPACE = 2**31
TABLE_START = 64
MAX_CONCEPTS = 2

# The kinds a code is drawn under. A code's seed is fixed by its kind's name and its own
# name (`_seed_fold`), so these strings fix the codes the reported runs drew, and each
# stays as it was written for those runs.
RELATION_KIND = "predicate"
PLACEHOLDER_KIND = "term"
CONCEPT_KIND = "concept"
SUBJECT_KIND = "address"
SIDE_KIND = "role"
THEN_PART_KIND = "shape"
MARKER_KIND = "marker"


def _pow2(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


def append_rows(table: Array, used: int, rows: Array) -> Array:
    """Write `rows` after the first `used` rows of a table that doubles when full.

    The write is padded to a power of two, so tables of one size compile
    one write per batch size. Padding writes zeros past the used rows.
    """
    wide = _pow2(rows.shape[0])
    while used + wide > table.shape[0]:
        table = jnp.concatenate([table, table * 0], axis=0)
    padded = jnp.concatenate([rows, (rows[:1] * 0).repeat(wide - rows.shape[0], 0)], axis=0)
    return table.at[used + np.arange(wide)].set(padded)


def append_rows_numpy(table: np.ndarray, used: int, rows: np.ndarray) -> np.ndarray:
    """Write `rows` after the first `used` rows of a table that doubles when full.

    The write is in place unless the table must grow, and the table is returned.
    """
    while used + rows.shape[0] > table.shape[0]:
        table = np.concatenate([table, np.zeros_like(table)], axis=0)
    table[used : used + rows.shape[0]] = rows
    return table


def _seed_fold(kind: str, name: str) -> int:
    return zlib.crc32(f"{kind}:{name}".encode()) % SEED_SPACE


def _draw(seeds: np.ndarray, n_bins: int) -> Array:
    """One unitary code per seed, each the code `random_unitary_codes` draws from that seed.

    The batch is padded to a power of two, so a batch of one size compiles
    once.
    """

    def one(seed: Array | np.ndarray) -> Array:
        return fhm.unit_codes(jax.random.PRNGKey(seed), (1, n_bins))[0]

    padded = np.zeros(_pow2(len(seeds)), dtype=np.int32)
    padded[: len(seeds)] = seeds
    return jax.vmap(one)(padded)[: len(seeds)]


class Codes:
    """Unitary codes by name, one table per kind, built in batches.

    With the "numpy" backend the tables live in the process's own arrays
    and every gather and product runs there, so a process holding such a
    codebook compiles only the seeded draw.
    """

    def __init__(self, n_bins: int = DEFAULT_BINS, seed: int = 0, backend: Backend = "jax") -> None:
        self.n_bins = n_bins
        self.seed = seed
        self.backend: Backend = backend
        self._tables: dict[str, Table] = {}
        self._index: dict[str, dict[str, int]] = {}
        anchor = self.named(MARKER_KIND, "anchor")
        self._ones: Table = anchor * anchor.conj()

    def _register(self, kind: str, names: Sequence[str]) -> None:
        """Draw the codes of the names not yet in the kind's table, in one batch."""
        index = self._index.setdefault(kind, {})
        new = [name for name in dict.fromkeys(names) if name not in index]
        if not new:
            return
        seeds = np.array([(self.seed + _seed_fold(kind, name)) % SEED_SPACE for name in new])
        drawn = _draw(seeds, self.n_bins)
        table = self._tables.get(kind)
        if self.backend == "numpy":
            rows = np.asarray(drawn)
            if table is None:
                table = np.zeros((TABLE_START, self.n_bins), dtype=rows.dtype)
            self._tables[kind] = append_rows_numpy(np.asarray(table), len(index), rows)
        else:
            if table is None:
                table = (drawn[:1] * 0).repeat(TABLE_START, 0)
            self._tables[kind] = append_rows(cast("Array", table), len(index), drawn)
        for name in new:
            index[name] = len(index)

    def named(self, kind: str, name: str) -> Table:
        """The code of one name in one kind, the same on every call."""
        self._register(kind, [name])
        return self._tables[kind][self._index[kind][name]]

    def named_rows(self, kind: str, names: Sequence[str | None]) -> Table:
        """A matrix with the named codes as rows, an all-ones row for a missing name."""
        return self._rows(kind, names)

    def _rows(self, kind: str, names: Sequence[str | None]) -> Table:
        """A matrix with the named codes as rows, an all-ones row for a missing name.

        On the accelerator the gather is padded to a power of two, so a
        batch of one size compiles once.
        """
        present = [name for name in names if name is not None]
        self._register(kind, present)
        index = self._index.setdefault(kind, {})
        gather = [0 if name is None else index[name] for name in names]
        pad = 0 if self.backend == "numpy" else _pow2(len(gather)) - len(gather)
        mask = np.array([name is not None for name in names] + [False] * pad)
        gather.extend([0] * pad)
        # A kind with no name drawn yet has no table, and every row is the ones row.
        table = self._tables.get(kind, self._ones[None])
        rows = table[np.array(gather)]
        if self.backend == "numpy":
            return np.where(mask[:, None], rows, self._ones)
        return jnp.where(mask[:, None], rows, self._ones)[: len(names)]

    def fact_codes(self, facts: Sequence[RuleFact]) -> Table:
        """The codes of many facts, ``[n_facts, n_bins]``, as one batch."""
        if not facts:
            return self._ones[None][:0]
        relations = self._rows(RELATION_KIND, [fact.relation for fact in facts])
        code = relations
        for position in range(MAX_CONCEPTS):
            concepts = self._rows(
                PLACEHOLDER_KIND,
                [
                    fact.concepts[position] if len(fact.concepts) > position else None
                    for fact in facts
                ],
            )
            code = code * concepts ** (position + 1)
        return code
