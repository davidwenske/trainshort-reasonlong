"""Tests for the NoRA codes.

Every relation and placeholder is a unitary code drawn by name. A fact's code
binds its relation's code with the code of each of its concepts, raised to the power
of the concept's place.
"""

from __future__ import annotations

import zlib
from typing import cast

import jax.numpy as jnp
import numpy as np
from jax import Array

import fhm
import nora.codes
from nora.rules import RuleFact

N_BINS = 256
CODES = nora.codes.Codes(n_bins=N_BINS, seed=0)
FATHER = RuleFact("father_of", ("X", "Z"))
PARENT = RuleFact("parent_of", ("Z", "Y"))
MALE = RuleFact("belongs_to_group", ("X", "male"))


def _cosine(left: nora.codes.Table, right: nora.codes.Table) -> float:
    return float(fhm.cosine_scores(_device(left)[None], _device(right)[None])[0][0])


def _device(code: nora.codes.Table) -> Array:
    """The code as a JAX array; the default backend keeps every table on the accelerator."""
    return cast("Array", code)


def test_codes_are_unitary_and_stable() -> None:
    """A code's largest magnitude is one and the same name draws the same code."""
    code = CODES.fact_codes([FATHER])[0]
    assert code.shape == (N_BINS,)
    assert abs(float(abs(code).max()) - 1.0) < 1e-5
    again = nora.codes.Codes(n_bins=N_BINS, seed=0).fact_codes([FATHER])[0]
    assert _cosine(code, again) > 0.999


def test_batched_codes_equal_single_codes() -> None:
    """Fact codes built in a batch equal the codes built one at a time, and differ between facts."""
    facts = [FATHER, PARENT, MALE, RuleFact("is_person", ("X",))]
    batch = CODES.fact_codes(facts)
    for at, fact in enumerate(facts):
        assert _cosine(batch[at], CODES.fact_codes([fact])[0]) > 0.999
    assert _cosine(batch[0], batch[1]) < 0.3


def test_named_rows_equal_the_seeded_draws() -> None:
    """Each named row equals the draw from its name's seed alone; an unnamed row is all ones."""
    codes = nora.codes.Codes(N_BINS, seed=3)
    names = ["father_of", "mother_of", "father_of", None, "aunt_of"]
    rows = codes.named_rows(nora.codes.RELATION_KIND, names)
    for row, name in zip(rows, names, strict=True):
        if name is None:
            expected = jnp.ones(N_BINS, dtype=row.dtype)
        else:
            fold = zlib.crc32(f"{nora.codes.RELATION_KIND}:{name}".encode()) % nora.codes.SEED_SPACE
            expected = fhm.random_unitary_codes(1, N_BINS, (3 + fold) % nora.codes.SEED_SPACE)[0]
        assert jnp.allclose(row, expected)
    assert jnp.allclose(codes.named(nora.codes.RELATION_KIND, "aunt_of"), rows[4])


def test_a_named_code_is_the_same_in_every_batch_size() -> None:
    """A name's code is bitwise the same whether it is drawn alone or among any number of names."""
    alone = nora.codes.Codes(N_BINS, seed=5).named(nora.codes.PLACEHOLDER_KIND, "3")
    for others in range(6):
        codes = nora.codes.Codes(N_BINS, seed=5)
        rows = codes.named_rows(
            nora.codes.PLACEHOLDER_KIND, [str(at) for at in range(others)] + ["3"]
        )
        assert np.array_equal(np.asarray(rows[-1]), np.asarray(alone)), others


def test_the_numpy_backend_holds_the_accelerator_codes() -> None:
    """A drawn code is bitwise the same in both backends, and their products agree to rounding."""
    local = nora.codes.Codes(N_BINS, seed=7, backend="numpy")
    accelerated = nora.codes.Codes(N_BINS, seed=7)
    assert np.array_equal(
        np.asarray(local.named(nora.codes.RELATION_KIND, "father_of")),
        np.asarray(accelerated.named(nora.codes.RELATION_KIND, "father_of")),
    )
    names = ["father_of", None, "mother_of", "father_of"]
    assert np.allclose(
        np.asarray(local.named_rows(nora.codes.RELATION_KIND, names)),
        np.asarray(accelerated.named_rows(nora.codes.RELATION_KIND, names)),
        atol=1e-6,
    )
    facts = [FATHER, PARENT, MALE, RuleFact("is_person", ("X",))]
    assert np.allclose(
        np.asarray(local.fact_codes(facts)), np.asarray(accelerated.fact_codes(facts)), atol=1e-6
    )


def test_named_rows_of_a_kind_with_no_name_are_ones_rows() -> None:
    """A batch naming nothing of a kind gives ones rows, before any name of that kind is drawn."""
    for backend in ("jax", "numpy"):
        codes = nora.codes.Codes(N_BINS, seed=1, backend=backend)
        rows = np.asarray(codes.named_rows(nora.codes.SIDE_KIND, [None, None, None]))
        assert rows.shape == (3, N_BINS)
        assert np.allclose(rows, 1.0, atol=1e-6)
        assert np.allclose(
            np.asarray(codes.named_rows(nora.codes.SIDE_KIND, [None, "reverse"]))[0], 1.0, atol=1e-6
        )
