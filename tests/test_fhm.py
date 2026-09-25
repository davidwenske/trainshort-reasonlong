"""Tests for the holographic memory's options.

Each test checks one property of the memory's codes, binding, bundles, capacities, stores,
controller, or offset register.
"""

import jax
import jax.numpy as jnp
import numpy as np

import fhm

N_BINS = 128


def test_random_unitary_codes_are_deterministic_and_unit_magnitude() -> None:
    """A codebook is reproducible from its seed and unitary at every bin."""
    first = fhm.random_unitary_codes(n_codes=16, n_bins=N_BINS, seed=0)
    second = fhm.random_unitary_codes(n_codes=16, n_bins=N_BINS, seed=0)
    other = fhm.random_unitary_codes(n_codes=16, n_bins=N_BINS, seed=1)

    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    assert not np.allclose(np.asarray(first), np.asarray(other))
    np.testing.assert_allclose(np.abs(np.asarray(first)), 1.0, atol=1e-5)
    assert first.dtype == jnp.complex64


def test_unbind_inverts_bind_through_a_key_chain() -> None:
    """Recovery through a chain of unitary keys is exact to float precision."""
    codes = fhm.random_unitary_codes(n_codes=3, n_bins=N_BINS, seed=0)
    value, key_a, key_b = codes[0], codes[1], codes[2]

    recovered = fhm.unbind(fhm.bind(value, key_a, key_b), key_a, key_b)

    np.testing.assert_allclose(np.asarray(recovered), np.asarray(value), atol=1e-4)


def test_nonunit_key_breaks_recovery_and_projection_restores_it() -> None:
    """Exact unbinding requires unit magnitude at every bin, the unit-key invariant.

    A key with non-unit magnitudes distorts the recovered value (conjugate
    multiplication squares the magnitude profile instead of cancelling it);
    projecting the same key onto the unit circle restores exact recovery.
    """
    value = fhm.random_unitary_codes(n_codes=1, n_bins=N_BINS, seed=0)[0]
    key_generator = np.random.default_rng(1)
    raw_key = jnp.asarray(
        key_generator.normal(size=N_BINS) + 1j * key_generator.normal(size=N_BINS),
        dtype=jnp.complex64,
    )

    distorted = fhm.unbind(fhm.bind(value, raw_key), raw_key)
    projected = fhm.unit_magnitude(raw_key)
    recovered = fhm.unbind(fhm.bind(value, projected), projected)

    assert np.abs(np.asarray(distorted) - np.asarray(value)).max() > 0.1
    np.testing.assert_allclose(np.asarray(recovered), np.asarray(value), atol=1e-4)


def test_cosine_scores_identify_every_item_in_a_loaded_bundle() -> None:
    """Reads from a bundle of superposed bindings snap to the right codes.

    Four bindings share one bundle. Each read attenuates toward
    1/sqrt(load) but must still rank its true code first, and a probe at an
    subject code that was never written must score every code well below any
    present read's winning score.
    """
    values = fhm.random_unitary_codes(n_codes=12, n_bins=N_BINS, seed=2)
    subject_codes = fhm.random_unitary_codes(n_codes=5, n_bins=N_BINS, seed=3)
    stored = jnp.array([4, 7, 0, 9])
    bundle = fhm.bind(subject_codes[:4], values[stored]).sum(axis=0)

    present_scores = fhm.cosine_scores(fhm.unbind(bundle[None], subject_codes[:4]), values)
    absent_scores = fhm.cosine_scores(fhm.unbind(bundle[None], subject_codes[4:5]), values)

    np.testing.assert_array_equal(np.asarray(present_scores.argmax(axis=-1)), np.asarray(stored))
    assert float(absent_scores.max()) < 0.5 * float(present_scores.max(axis=-1).min())


def test_probed_argmax_capacity_snaps_exactly_on_fresh_draws() -> None:
    """The argmax capacity is deterministic and every read snaps to the right code at the probe.

    Bundles loaded to the probed capacity, built from draws the probe never
    saw, must still identify every stored item exactly. The probe is a pure
    function of its seed.
    """
    capacity = fhm.probe_argmax_capacity(n_bins=N_BINS, n_codes=64, seed=0)
    assert capacity == fhm.probe_argmax_capacity(n_bins=N_BINS, n_codes=64, seed=0)
    assert capacity >= 2

    values = fhm.random_unitary_codes(n_codes=64, n_bins=N_BINS, seed=11)
    rng = np.random.default_rng(12)
    for trial in range(20):
        subject_codes = fhm.random_unitary_codes(n_codes=capacity, n_bins=N_BINS, seed=100 + trial)
        stored = jnp.asarray(rng.integers(0, 64, size=capacity))
        bundle = fhm.bind(subject_codes, values[stored]).sum(axis=0)
        scores = fhm.cosine_scores(fhm.unbind(bundle[None], subject_codes), values)
        np.testing.assert_array_equal(np.asarray(scores.argmax(axis=-1)), np.asarray(stored))


def test_presence_capacity_respects_its_floor_and_shrinks_with_it() -> None:
    """The presence capacity keeps every present read above the floor.

    Every read's best score at the probed load must clear the floor on fresh
    draws. A higher floor can only shrink the capacity, and at this floor the
    presence capacity does not exceed the argmax capacity.
    """
    floor = 0.5
    capacity = fhm.probe_presence_capacity(n_bins=N_BINS, n_codes=64, floor=floor, seed=0)
    argmax_capacity = fhm.probe_argmax_capacity(n_bins=N_BINS, n_codes=64, seed=0)
    assert 2 <= capacity <= argmax_capacity
    assert fhm.probe_presence_capacity(n_bins=N_BINS, n_codes=64, floor=0.7, seed=0) <= capacity

    values = fhm.random_unitary_codes(n_codes=64, n_bins=N_BINS, seed=21)
    rng = np.random.default_rng(22)
    for trial in range(20):
        subject_codes = fhm.random_unitary_codes(n_codes=capacity, n_bins=N_BINS, seed=200 + trial)
        stored = jnp.asarray(rng.integers(0, 64, size=capacity))
        bundle = fhm.bind(subject_codes, values[stored]).sum(axis=0)
        scores = fhm.cosine_scores(fhm.unbind(bundle[None], subject_codes), values)
        best = np.asarray(scores.max(axis=-1))
        assert best.min() > floor


def test_presence_capacity_from_the_formula_is_two_at_the_paper_floor() -> None:
    """The computed presence capacity is the largest load whose true-code read clears the floor.

    Plate's statistics give a read of a value among ``m`` bindings a cosine
    near ``1/sqrt(m)``, so at a floor of 0.5 the capacity is two: at load
    three a read falls below the floor about 0.1% of the time, above the
    tolerance. A higher floor can only shrink the capacity and a lower one
    can only grow it, and the number depends on nothing random.
    """
    capacity = fhm.presence_capacity(n_bins=256, floor=0.5)
    assert capacity == 2
    assert capacity == fhm.presence_capacity(n_bins=256, floor=0.5)
    assert fhm.presence_capacity(n_bins=256, floor=0.7) <= capacity
    assert fhm.presence_capacity(n_bins=256, floor=0.3) > capacity


def test_argmax_capacity_from_the_formula_shrinks_with_the_codebook_and_grows_with_bins() -> None:
    """The computed argmax capacity is the largest load whose read still wins over every other code.

    More codes to discriminate over can only lower it, and more bins, which
    shrink the spurious cosine, can only raise it.
    """
    capacity = fhm.argmax_capacity(n_bins=256, n_codes=128)
    assert capacity >= 2
    assert fhm.argmax_capacity(n_bins=256, n_codes=1024) <= capacity
    assert fhm.argmax_capacity(n_bins=512, n_codes=128) >= capacity


def test_computed_capacities_agree_with_the_probes_at_the_paper_width() -> None:
    """The formula predicts the empirical probes at the paper's width.

    The probes load bundles with fresh random codes until a read fails; the
    formula predicts the same load from the crosstalk statistics, which are
    a first-order Gaussian account of one read. At 256 bins, for codebooks
    of 12, 128, and 1,024 codes, the two agree within one load on both
    criteria. At the narrower width the tests run at, the approximation is
    coarser and the argmax capacity agrees within two.
    """
    for n_codes in (12, 128, 1024):
        probed = fhm.probe_argmax_capacity(n_bins=256, n_codes=n_codes, seed=0)
        assert abs(fhm.argmax_capacity(n_bins=256, n_codes=n_codes) - probed) <= 1
        probed_presence = fhm.probe_presence_capacity(
            n_bins=256, n_codes=n_codes, floor=0.5, seed=0
        )
        assert abs(fhm.presence_capacity(n_bins=256, floor=0.5) - probed_presence) <= 1
    narrow = fhm.probe_argmax_capacity(n_bins=N_BINS, n_codes=64, seed=0)
    assert abs(fhm.argmax_capacity(n_bins=N_BINS, n_codes=64) - narrow) <= 2


def test_bundles_loaded_to_the_computed_argmax_capacity_decode_exactly() -> None:
    """Fresh bundles at the computed capacity still identify every stored item."""
    capacity = fhm.argmax_capacity(n_bins=N_BINS, n_codes=64)
    values = fhm.random_unitary_codes(n_codes=64, n_bins=N_BINS, seed=41)
    rng = np.random.default_rng(42)
    for trial in range(20):
        subject_codes = fhm.random_unitary_codes(n_codes=capacity, n_bins=N_BINS, seed=300 + trial)
        stored = jnp.asarray(rng.integers(0, 64, size=capacity))
        bundle = fhm.bind(subject_codes, values[stored]).sum(axis=0)
        scores = fhm.cosine_scores(fhm.unbind(bundle[None], subject_codes), values)
        np.testing.assert_array_equal(np.asarray(scores.argmax(axis=-1)), np.asarray(stored))


def _store_fixture(
    n_concepts: int, n_values: int, capacity_floor: float | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Store inputs: item subject codes, one relation code, a value codebook, and a capacity."""
    subject_codes = fhm.random_unitary_codes(n_codes=n_concepts, n_bins=N_BINS, seed=30)
    relation = fhm.random_unitary_codes(n_codes=1, n_bins=N_BINS, seed=31)[0]
    values = fhm.random_unitary_codes(n_codes=n_values, n_bins=N_BINS, seed=32)
    if capacity_floor is None:
        capacity = fhm.probe_argmax_capacity(n_bins=N_BINS, n_codes=n_values, seed=0)
    else:
        capacity = fhm.probe_presence_capacity(
            n_bins=N_BINS, n_codes=n_values, floor=capacity_floor, seed=0
        )
    return subject_codes, relation, values, capacity


def test_replace_law_survives_fifty_chained_updates() -> None:
    """After any update chain only the latest value remains, the replacement invariant.

    Fifty successive updates of one item must leave the final value exactly
    readable and the bundle's energy at one binding's worth, so nothing
    accumulates.
    """
    floor = 0.5
    subject_codes, relation, values, capacity = _store_fixture(4, 12, capacity_floor=floor)
    state = fhm.empty_state(n_concepts=4, capacity=capacity, n_bins=N_BINS)
    item = jnp.asarray(0)

    rng = np.random.default_rng(40)
    value = -1
    for _ in range(50):
        value = int(rng.integers(0, 12))
        state = fhm.write_value(
            state, item, jnp.asarray(value), subject_codes, relation, values, capacity, floor
        )

    scores = fhm.value_scores(state, item, subject_codes, relation, values, capacity)
    assert int(scores.argmax()) == value
    assert float(scores[value]) > floor
    energy = float(jnp.sum(jnp.abs(state) ** 2))
    np.testing.assert_allclose(energy, N_BINS, rtol=0.05)


def test_scale_law_every_item_survives_an_edit_in_loaded_bundles() -> None:
    """An edit touches only its own item, at full load.

    Sixty items fill their bundles to the presence capacity; updating one
    item must leave every item, the updated one and all bystanders,
    exactly readable.
    """
    floor = 0.5
    n_concepts = 60
    subject_codes, relation, values, capacity = _store_fixture(n_concepts, 12, capacity_floor=floor)
    state = fhm.empty_state(n_concepts=n_concepts, capacity=capacity, n_bins=N_BINS)

    rng = np.random.default_rng(50)
    truth = [int(v) for v in rng.integers(0, 12, size=n_concepts)]
    for item, value in enumerate(truth):
        state = fhm.write_value(
            state,
            jnp.asarray(item),
            jnp.asarray(value),
            subject_codes,
            relation,
            values,
            capacity,
            floor,
        )
    edited = int(rng.integers(0, n_concepts))
    new_value = (truth[edited] + 1) % 12
    truth[edited] = new_value
    state = fhm.write_value(
        state,
        jnp.asarray(edited),
        jnp.asarray(new_value),
        subject_codes,
        relation,
        values,
        capacity,
        floor,
    )

    read_back = [
        int(
            fhm.value_scores(
                state, jnp.asarray(item), subject_codes, relation, values, capacity
            ).argmax()
        )
        for item in range(n_concepts)
    ]
    assert read_back == truth


def test_zero_gate_writes_nothing_bitwise() -> None:
    """A fully closed gate is a bitwise no-op on the state."""
    floor = 0.5
    subject_codes, relation, values, capacity = _store_fixture(4, 12, capacity_floor=floor)
    state = fhm.empty_state(n_concepts=4, capacity=capacity, n_bins=N_BINS)
    state = fhm.write_value(
        state, jnp.asarray(1), jnp.asarray(5), subject_codes, relation, values, capacity, floor
    )

    after = fhm.write_value(
        state,
        jnp.asarray(1),
        jnp.asarray(7),
        subject_codes,
        relation,
        values,
        capacity,
        floor,
        gate=jnp.asarray(0.0),
    )

    np.testing.assert_array_equal(np.asarray(after), np.asarray(state))


def test_select_option_hard_is_one_hot_of_soft_argmax() -> None:
    """Soft selection is a proper mixture and hard selection is its exact argmax.

    The same parameters must produce, for any signature, soft weights that
    form a distribution and hard weights that are exactly the one-hot of
    the soft argmax. Initialization is a pure function of its seed.
    """
    params = fhm.init_controller(n_options=2, n_bins=N_BINS, seed=0)
    again = fhm.init_controller(n_options=2, n_bins=N_BINS, seed=0)
    np.testing.assert_array_equal(np.asarray(params.weight), np.asarray(again.weight))

    signatures = fhm.random_unitary_codes(n_codes=16, n_bins=N_BINS, seed=70)
    soft = fhm.select_option(params, signatures, hard=False)
    hard = fhm.select_option(params, signatures, hard=True)

    np.testing.assert_allclose(np.asarray(soft.sum(axis=-1)), 1.0, atol=1e-5)
    assert np.asarray(soft).min() > 0.0
    expected = np.eye(2, dtype=np.float32)[np.asarray(soft.argmax(axis=-1))]
    np.testing.assert_array_equal(np.asarray(hard), expected)

    # Scale invariance: the controller reads a signature's direction, not its
    # magnitude, so selection cannot depend on a signature's overall scale
    rescaled = fhm.select_option(params, 100.0 * signatures, hard=False)
    np.testing.assert_allclose(np.asarray(rescaled), np.asarray(soft), atol=1e-5)


def test_binding_power_codes_adds_their_exponents() -> None:
    """Binding integer powers of a step code adds the integers (Equation 1).

    Power codes are unit magnitude and mutually discriminable across a wide
    exponent range. Binding twelve offsets' codes recovers the exact sum even
    when intermediate partial sums leave the offset range.
    """
    step = fhm.random_unitary_codes(n_codes=1, n_bins=N_BINS, seed=98)[0]
    power_exponents = jnp.arange(-15, 16)
    ruler = fhm.power_codes(step, power_exponents)

    np.testing.assert_allclose(np.abs(np.asarray(ruler)), 1.0, atol=1e-5)
    self_scores = fhm.cosine_scores(ruler, ruler)
    np.testing.assert_array_equal(
        np.asarray(self_scores.argmax(axis=-1)), np.arange(power_exponents.shape[0])
    )

    offset_codes = fhm.power_codes(step, jnp.arange(-2, 3))
    rng = np.random.default_rng(99)
    for _ in range(20):
        offsets = rng.integers(-2, 3, size=12)
        total = fhm.bind(*(offset_codes[offset + 2] for offset in offsets))
        snapped = int(power_exponents[fhm.cosine_scores(total[None], ruler).argmax()])
        assert snapped == int(offsets.sum())


def test_cosine_scores_gradient_survives_an_empty_read() -> None:
    """Check that a read where nothing was written has finite scores and gradient.

    Most slots in a store stay empty, so a read of exactly zero is the common case.
    """
    codebook = fhm.random_unitary_codes(n_codes=8, n_bins=N_BINS, seed=96)
    key = fhm.random_unitary_codes(n_codes=1, n_bins=N_BINS, seed=97)[0]

    def loss(gate: jax.Array) -> jax.Array:
        # A closed gate admits nothing, so the bundle and its read are zero
        bundle = gate * fhm.bind(key, codebook[0])
        return fhm.cosine_scores(fhm.unbind(bundle, key), codebook).sum()

    value, gradient = jax.value_and_grad(loss)(jnp.asarray(0.0))

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))


def test_word_signatures_are_stable_masked_and_order_sensitive() -> None:
    """A word's signature is a function of its characters and their order.

    The same characters produce the same signature regardless of padding
    length, and a permutation with no fixed points produces a signature
    with low similarity to the original.
    """
    char_codes = fhm.random_unitary_codes(n_codes=128, n_bins=N_BINS, seed=4)
    position_codes = fhm.random_unitary_codes(n_codes=8, n_bins=N_BINS, seed=5)

    def signature(word: str, span: int) -> jax.Array:
        padded = list(word.encode("ascii")) + [0] * (span - len(word))
        return fhm.word_signature(char_codes, position_codes, jnp.array([padded]))[0]

    original = signature("abc", span=6)
    repadded = signature("abc", span=8)
    rotated = signature("bca", span=6)

    def cosine(left: jax.Array, right: jax.Array) -> float:
        product = float(jnp.abs(jnp.vdot(left, right)))
        return product / (float(jnp.linalg.norm(left)) * float(jnp.linalg.norm(right)))

    np.testing.assert_allclose(np.asarray(original), np.asarray(repadded[:N_BINS]), atol=1e-5)
    assert cosine(original, rotated) < 0.3
