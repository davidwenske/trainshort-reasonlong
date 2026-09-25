# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Primitives for Frozen Holographic Memory (FHM).

Codes, binding, cosine scoring, capacities, the fact store, the controller,
and the offset register. The codes are the complex unitary form of Plate's holographic reduced
representations (Plate 1995). Randomness comes only from explicit seeds and
PRNG keys.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jaxtyping import Array, Complex, Float, Int

# The floor on magnitudes and norms used as divisors.
MAGNITUDE_FLOOR = 1e-6

# Bundles built per load in the capacity probes.
PROBE_TRIALS = 256

# The largest load the capacity probes and computed capacities try.
PROBE_MAX_LOAD = 64

# --- The boundary from numpy to the device ---


def device_array(values: npt.NDArray[np.generic]) -> Array:
    """Place a numpy array on the device, the one typed boundary from numpy to JAX.

    JAX leaves part of ``jax.numpy.asarray``'s type unknown, so the call is made here once
    and array construction elsewhere stays fully typed.
    """
    return jnp.asarray(values)  # pyright: ignore[reportUnknownMemberType]


# --- Algebraic primitives ---


def bind(*operands: Complex[Array, "... nb"]) -> Complex[Array, "... nb"]:
    """Bind codes by their elementwise product.

    The product of unitary codes is unitary.

    Args:
        operands: codes with a common broadcastable shape.

    Returns:
        The elementwise product of all operands.
    """
    result = operands[0]
    for operand in operands[1:]:
        result = result * operand
    return result


def unbind(
    bound: Complex[Array, "... nb"], *keys: Complex[Array, "... nb"]
) -> Complex[Array, "... nb"]:
    """Multiply a spectrum by the conjugate of each key.

    For a unitary key this exactly inverts :func:`bind`. For any other key, the
    result is scaled by the key's squared magnitude.

    Args:
        bound: the spectrum to read from.
        keys: one or more keys, each broadcastable to ``bound``.

    Returns:
        ``bound`` multiplied by the conjugate of every key.
    """
    result = bound
    for key in keys:
        result = result * key.conj()
    return result


def unit_magnitude(spectrum: Complex[Array, "... nb"]) -> Complex[Array, "... nb"]:
    """Rescale every bin of a spectrum to magnitude 1, keeping its phase.

    Args:
        spectrum: a complex array of any shape.

    Returns:
        The same shape, each element divided by its magnitude, or by
        ``MAGNITUDE_FLOOR`` where the magnitude is smaller, so a bin below the
        floor keeps a magnitude below 1.
    """
    return spectrum / jnp.abs(spectrum).clip(min=MAGNITUDE_FLOOR)


def unit_codes(key: Array, shape: tuple[int, ...]) -> Complex[Array, "..."]:
    """Draw unitary codes with independent uniform phases in [0, 2π).

    Args:
        key: the PRNG key.
        shape: the array shape, frequency bins last.

    Returns:
        A complex64 array of the given shape, every element of magnitude 1.
    """
    phases = jax.random.uniform(key, shape, dtype=jnp.float32, maxval=2 * jnp.pi)
    return jnp.exp(1j * phases)


def random_unitary_codes(n_codes: int, n_bins: int, seed: int) -> Complex[Array, "n_codes nb"]:
    """Draw a codebook of unitary codes from an integer seed.

    Equivalent to ``unit_codes(jax.random.PRNGKey(seed), (n_codes, n_bins))``.

    Args:
        n_codes: the number of codes.
        n_bins: the number of frequency bins per code.
        seed: the integer seed.

    Returns:
        A ``[n_codes, n_bins]`` complex64 array.
    """
    return unit_codes(jax.random.PRNGKey(seed), (n_codes, n_bins))


def cosine_scores(
    read: Complex[Array, "... nb"], codebook: Complex[Array, "n_codes nb"]
) -> Float[Array, "... n_codes"]:
    """Score each read against every code by cosine similarity.

    The similarity is the real part of the complex inner product divided by
    both norms, so scores lie in [-1, 1]. Norms are floored at
    ``MAGNITUDE_FLOOR``, so an all-zero read scores 0 against every code.

    Args:
        read: the reads, shape ``[..., n_bins]``.
        codebook: the codes, shape ``[n_codes, n_bins]``.

    Returns:
        Cosine similarities of shape ``[..., n_codes]``.
    """
    inner = jnp.real(read @ codebook.conj().T)
    # The floor goes inside the square root, not after it. An empty read is
    # exactly zero, where the derivative of sqrt is unbounded, so clipping
    # the radicand keeps a read of an unwritten subject code differentiable.
    read_norm = jnp.sqrt(jnp.sum(jnp.abs(read) ** 2, axis=-1).clip(min=MAGNITUDE_FLOOR**2))
    code_norm = jnp.sqrt(jnp.sum(jnp.abs(codebook) ** 2, axis=-1).clip(min=MAGNITUDE_FLOOR**2))
    return inner / (read_norm[..., None] * code_norm)


# --- Capacity probes ---


def probe_argmax_capacity(
    n_bins: int,
    n_codes: int,
    seed: int,
    trials: int = PROBE_TRIALS,
    max_load: int = PROBE_MAX_LOAD,
) -> int:
    """Measure one below the largest bundle load at which every read snaps to the right code.

    For each load from 2 to ``max_load``, builds ``trials`` bundles that bind
    random subject codes to random codes of an ``n_codes`` codebook, unbinds each
    subject code, and checks that the argmax over the codebook is the stored code.
    Stops at the first load where any read fails.

    Args:
        n_bins: the number of frequency bins.
        n_codes: the codebook size.
        seed: the seed for the codebook and the bundles.
        trials: bundles built per load.
        max_load: the largest load to try.

    Returns:
        One less than the last load at which every read was exact, at least 1.
    """
    values = random_unitary_codes(n_codes, n_bins, seed)
    key = jax.random.PRNGKey(seed)
    best = 1
    for load in range(2, max_load + 1):
        key_subjects, key_picks = jax.random.split(jax.random.fold_in(key, load))
        subject_codes = unit_codes(key_subjects, (trials, load, n_bins))
        picks = jax.random.randint(key_picks, (trials, load), 0, n_codes)
        bundle = bind(subject_codes, values[picks]).sum(axis=1)
        scores = cosine_scores(unbind(bundle[:, None], subject_codes), values)
        if not bool((scores.argmax(axis=-1) == picks).all()):
            break
        best = load
    return max(1, best - 1)


def probe_presence_capacity(
    n_bins: int,
    n_codes: int,
    floor: float,
    seed: int,
    trials: int = PROBE_TRIALS,
    max_load: int = PROBE_MAX_LOAD,
) -> int:
    """Measure the largest bundle load at which every read clears a cosine floor.

    Builds bundles as :func:`probe_argmax_capacity` does and checks that every
    read's cosine against its stored code is above ``floor``. Stops at the first
    load where any read fails.

    Args:
        n_bins: the number of frequency bins.
        n_codes: the codebook size.
        floor: the cosine floor.
        seed: the seed for the codebook and the bundles.
        trials: bundles built per load.
        max_load: the largest load to try.

    Returns:
        The last load at which every read cleared the floor, at least 1.
    """
    values = random_unitary_codes(n_codes, n_bins, seed)
    key = jax.random.PRNGKey(seed)
    best = 1
    for load in range(2, max_load + 1):
        key_subjects, key_picks = jax.random.split(jax.random.fold_in(key, load))
        subject_codes = unit_codes(key_subjects, (trials, load, n_bins))
        picks = jax.random.randint(key_picks, (trials, load), 0, n_codes)
        bundle = bind(subject_codes, values[picks]).sum(axis=1)
        scores = cosine_scores(unbind(bundle[:, None], subject_codes), values)
        at_true = jnp.take_along_axis(scores, picks[..., None], axis=-1)
        if not bool((at_true > floor).all()):
            break
        best = load
    return best


# --- Computed capacities ---

# The largest failure probability per read the computed capacities allow.
CAPACITY_TOLERANCE = 1e-4

# Grid points over which argmax_capacity averages the signal.
_SIGNAL_GRID = 4001


def _normal_cdf(z: jax.Array) -> jax.Array:
    """The standard normal distribution function, elementwise."""
    return jax.scipy.special.ndtr(z)


def _read_statistics(n_bins: int, load: int) -> tuple[float, float, float]:
    """Cosine statistics of one read from a bundle of ``m`` bindings of ``D`` bins.

    Against its own code, the read's cosine has mean ``1/sqrt(m)``. Its
    standard deviation combines in quadrature ``((m - 1)/m)^(3/2) / sqrt(2 D)``,
    from the crosstalk's projection onto the code, and
    ``sqrt((m - 1)(m - 2)) / (2 m^(3/2) sqrt(D))``, from the crosstalk's norm.
    Against any other code, the cosine has mean zero and standard deviation
    ``1/sqrt(2 D)``. The statistics of unitary codes are Plate (1994), Table 4.2.

    Args:
        n_bins: the number of frequency bins, ``D``.
        load: the number of bindings in the bundle, ``m``.

    Returns:
        The signal mean, the signal standard deviation, and the spurious
        standard deviation.
    """
    signal_mean = 1.0 / math.sqrt(load)
    projection_sd = ((load - 1) / load) ** 1.5 / math.sqrt(2.0 * n_bins)
    norm_sd = math.sqrt((load - 1) * (load - 2)) / (2.0 * load**1.5 * math.sqrt(n_bins))
    signal_sd = math.hypot(projection_sd, norm_sd) + 1e-12
    spurious_sd = 1.0 / math.sqrt(2.0 * n_bins)
    return signal_mean, signal_sd, spurious_sd


def presence_capacity(
    n_bins: int,
    floor: float,
    tolerance: float = CAPACITY_TOLERANCE,
    max_load: int = PROBE_MAX_LOAD,
) -> int:
    """Compute the largest bundle load at which a read clears a cosine floor.

    A load passes when the probability that a read's cosine against its own
    code falls below ``floor``, under a normal distribution with the statistics
    of :func:`_read_statistics`, is at most ``tolerance``. Loads are tried from
    2 up, stopping at the first that fails.

    Args:
        n_bins: the number of frequency bins.
        floor: the cosine floor.
        tolerance: the largest failure probability allowed per read.
        max_load: the largest load to try.

    Returns:
        The last load that passed, at least 1.
    """
    best = 1
    for load in range(2, max_load + 1):
        mean, sd, _ = _read_statistics(n_bins, load)
        if float(_normal_cdf(jnp.asarray((floor - mean) / sd, dtype=jnp.float32))) > tolerance:  # pyright: ignore[reportUnknownMemberType]
            break
        best = load
    return best


def argmax_capacity(
    n_bins: int,
    n_codes: int,
    tolerance: float = CAPACITY_TOLERANCE,
    max_load: int = PROBE_MAX_LOAD,
) -> int:
    """Compute the largest bundle load at which a read wins the argmax over a codebook.

    With the statistics of :func:`_read_statistics`, the probability that all
    ``n_codes - 1`` other codes score below a signal value ``x`` is
    ``Phi(x / spurious_sd) ** (n_codes - 1)``. That probability is averaged over
    a normal signal on ``_SIGNAL_GRID`` points spanning six standard deviations
    either side of its mean. A load passes when the resulting failure
    probability is at most ``tolerance``. Loads are tried from 2 up, stopping
    at the first that fails.

    Args:
        n_bins: the number of frequency bins.
        n_codes: the codebook size.
        tolerance: the largest failure probability allowed per read.
        max_load: the largest load to try.

    Returns:
        The last load that passed, at least 1.
    """
    best = 1
    for load in range(2, max_load + 1):
        mean, sd, spurious_sd = _read_statistics(n_bins, load)
        grid = np.linspace(mean - 6.0 * sd, mean + 6.0 * sd, _SIGNAL_GRID, dtype=np.float32)
        signal = jnp.asarray(grid)  # pyright: ignore[reportUnknownMemberType]
        weights = jnp.exp(-0.5 * ((signal - mean) / sd) ** 2)
        weights = weights / weights.sum()
        all_below = _normal_cdf(signal / spurious_sd) ** (n_codes - 1)
        if 1.0 - float(jnp.sum(weights * all_below)) > tolerance:
            break
        best = load
    return best


# --- The replace-semantics store ---


def empty_state(n_concepts: int, capacity: int, n_bins: int) -> Complex[Array, "n_bundles nb"]:
    """Allocate a zeroed fact store with one bundle per ``capacity`` concepts.

    Concept ``i`` is stored in bundle ``i // capacity``.

    Args:
        n_concepts: the number of concepts.
        capacity: the number of concepts per bundle, a static int.
        n_bins: the number of frequency bins.

    Returns:
        complex64 zeros of shape ``[ceil(n_concepts / capacity), n_bins]``.
    """
    n_bundles = -(-n_concepts // capacity)
    return jnp.zeros((n_bundles, n_bins), dtype=jnp.complex64)  # pyright: ignore[reportUnknownMemberType]


def value_scores(
    state: Complex[Array, "n_bundles nb"],
    concept: Int[Array, ""],
    subject_codes: Complex[Array, "n_concepts nb"],
    relation: Complex[Array, "nb"],
    value_codes: Complex[Array, "n_values nb"],
    capacity: int,
) -> Float[Array, "n_values"]:
    """Score a concept's read against every value code.

    Unbinds the concept's bundle by the concept's subject code bound with
    ``relation`` and scores the result with :func:`cosine_scores`.

    Args:
        state: the fact store.
        concept: the concept to read.
        subject_codes: the concepts' subject codes.
        relation: the relation code the value is bound under.
        value_codes: the value codebook.
        capacity: the store's concepts per bundle, a static int.

    Returns:
        Cosine scores of shape ``[n_values]``.
    """
    key = bind(subject_codes[concept], relation)
    return cosine_scores(unbind(state[concept // capacity], key), value_codes)


def write_value(
    state: Complex[Array, "n_bundles nb"],
    concept: Int[Array, ""],
    value: Int[Array, ""],
    subject_codes: Complex[Array, "n_concepts nb"],
    relation: Complex[Array, "nb"],
    value_codes: Complex[Array, "n_values nb"],
    capacity: int,
    floor: float,
    gate: Float[Array, ""] | float = 1.0,
) -> Complex[Array, "n_bundles nb"]:
    """Create or replace a concept's value in one gated edit.

    Reads the concept first. If its best cosine is above ``floor``, the edit
    subtracts the binding of the best-scoring code and adds the new binding.
    Otherwise the edit only adds the new binding. The edit is multiplied by
    ``gate`` before it is applied.

    Args:
        state: the fact store.
        concept: the concept to write.
        value: the id of the new value code.
        subject_codes: the concepts' subject codes.
        relation: the relation code to bind the value under.
        value_codes: the value codebook.
        capacity: the store's concepts per bundle, a static int.
        floor: the cosine floor for replacing.
        gate: the edit's scale, 1.0 by default.

    Returns:
        The updated fact store.
    """
    key = bind(subject_codes[concept], relation)
    scores = value_scores(state, concept, subject_codes, relation, value_codes, capacity)
    present = (scores.max() > floor).astype(jnp.float32)
    old_code = value_codes[scores.argmax()]
    delta = bind(key, value_codes[value]) - present * bind(key, old_code)
    return state.at[concept // capacity].add(gate * delta)


# --- The task-trained controller ---


class ControllerParams(NamedTuple):
    """The controller's parameters.

    Attributes:
        weight: shape ``[n_options, 2 * n_bins]``, over a signature's real and
            imaginary parts.
        bias: shape ``[n_options]``.
    """

    weight: Float[Array, "n_options two_nb"]
    bias: Float[Array, "n_options"]


def init_controller(n_options: int, n_bins: int, seed: int) -> ControllerParams:
    """Draw the controller's parameters uniformly from ±1/sqrt(2 ``n_bins``).

    Args:
        n_options: the number of options.
        n_bins: the number of frequency bins in a signature.
        seed: the integer seed.

    Returns:
        The parameters.
    """
    fan_in = 2 * n_bins
    bound = 1.0 / fan_in**0.5
    key_weight, key_bias = jax.random.split(jax.random.PRNGKey(seed))
    weight = jax.random.uniform(
        key_weight, (n_options, fan_in), dtype=jnp.float32, minval=-bound, maxval=bound
    )
    bias = jax.random.uniform(
        key_bias, (n_options,), dtype=jnp.float32, minval=-bound, maxval=bound
    )
    return ControllerParams(weight, bias)


def signature_halves(signature: Complex[Array, "... nb"]) -> Float[Array, "... two_nb"]:
    """Concatenate a signature's real and imaginary parts and scale to unit length.

    The norm is floored at ``MAGNITUDE_FLOOR``.
    """
    halves = jnp.concatenate([signature.real, signature.imag], axis=-1)
    norm = jnp.sqrt(jnp.sum(halves**2, axis=-1, keepdims=True))
    return halves / norm.clip(min=MAGNITUDE_FLOOR)


def select_option(
    params: ControllerParams,
    signature: Complex[Array, "... nb"],
    hard: bool,
) -> Float[Array, "... n_options"]:
    """Weight the options for each signature.

    The weights are a softmax over a linear map of the signature's real and
    imaginary parts, scaled to unit length. With ``hard`` set, they are the
    one-hot of the softmax's argmax instead.

    Args:
        params: the controller's parameters.
        signature: signatures of shape ``[..., n_bins]``.
        hard: return the one-hot. Static.

    Returns:
        Option weights of shape ``[..., n_options]``.
    """
    scores = signature_halves(signature) @ params.weight.T + params.bias
    weights = jax.nn.softmax(scores, axis=-1)
    if hard:
        n_options = params.weight.shape[0]
        return jax.nn.one_hot(weights.argmax(axis=-1), n_options, dtype=jnp.float32)
    return weights


def option_log_probabilities(
    params: ControllerParams,
    signature: Complex[Array, "... nb"],
) -> Float[Array, "... n_options"]:
    """The log of :func:`select_option`'s soft weights, computed without underflow.

    The same controller and the same quantity as ``log(select_option(...))``,
    taken as a log-softmax of the logits, so an option whose weight underflows to
    zero keeps a finite log-probability and a finite gradient.

    Args:
        params: the controller's parameters.
        signature: signatures of shape ``[..., n_bins]``.

    Returns:
        Log-probabilities of shape ``[..., n_options]``.
    """
    scores = signature_halves(signature) @ params.weight.T + params.bias
    return jax.nn.log_softmax(scores, axis=-1)


# --- The offset register ---


def power_codes(step: Complex[Array, "nb"], exponents: Int[Array, "k"]) -> Complex[Array, "k nb"]:
    """Raise a step code elementwise to each integer exponent.

    For a unitary step code, each power is unitary with every bin's phase
    multiplied by the exponent, and exponent zero gives all ones.

    Args:
        step: the step code.
        exponents: the integer exponents.

    Returns:
        One code per exponent, shape ``[k, n_bins]``.
    """
    return step[None, :] ** exponents[:, None]


def word_signature(
    char_codes: Complex[Array, "vocab nb"],
    position_codes: Complex[Array, "max_len nb"],
    words: Int[Array, "... span"],
) -> Complex[Array, "... nb"]:
    """Sum each word's characters, each bound to its position's code, into one spectrum.

    Character id zero is padding and contributes nothing.

    Args:
        char_codes: the character codebook.
        position_codes: one code per position, at least as many as the span.
        words: character ids per word, zero-padded to a common span.

    Returns:
        One signature per word, shape ``[..., n_bins]``.
    """
    span = words.shape[-1]
    mask = (words > 0).astype(jnp.float32)[..., None]
    bindings = bind(position_codes[:span], char_codes[words]) * mask
    return bindings.sum(axis=-2)
