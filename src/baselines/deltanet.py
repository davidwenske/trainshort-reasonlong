"""The DeltaNet baseline, with the negative-eigenvalue extension.

Every part follows a source, cited where it is built.

- Yang et al. (2024), *Parallelizing Linear Transformers with the Delta Rule over
  Sequence Length*, Section 3.3 and Figure 2: a LLaMA-style model with the
  self-attention layer replaced by the DeltaNet layer; SiLU then L2 normalization
  on keys and queries; normalization before the output projection; a short
  convolution after the query, key, and value projections; a SwiGLU feed-forward
  layer.
- Grazzi et al. (2025), *Unlocking State-Tracking in Linear RNNs Through Negative
  Eigenvalues*, Figure 13: the write strength becomes 2 * sigmoid(.), so the state
  transition I - beta k k^T has eigenvalues in [-1, 1].
- Their code (``automl/unlocking_state_tracking``, its modified flash-linear-attention):
  ``fla/layers/delta_net_no_triton.py`` for the layer, ``fla/ops/delta_rule/naive.py``
  (``delta_rule_recurrence``) for the recurrence, ``fla/modules/convolution.py`` for
  the short convolution, ``fla/models/delta_net/modeling_delta_net.py`` for the block,
  the MLP, and the model, and ``configuration_delta_net.py`` for the defaults. Where
  the Triton-free model file departs from the Triton one (its MLP residual and its
  sigmoid gate), the Triton model and the paper are followed.
- fla's ``rms_norm_ref`` (``fla/modules/layernorm.py``) for RMSNorm, including the
  block's fused add-then-norm, which is the pre-norm residual computed here.
- PyTorch v2.4.0 for the defaults those modules leave to it: L2 normalization, and
  the initialization of linear and convolution weights.

The layer initializes its own linear maps (Xavier-uniform, gain 2^-2.5) and marks
every submodule as initialized, so the model-level initialization leaves the
layer's maps, its convolutions, and its output projection as they are: the output
projection is not rescaled. That is the reference's evident intent, and it is
what is followed here. The head count is this repository's choice: 8 heads of 64, as
in the transformer baseline.
"""

import math
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

if TYPE_CHECKING:
    from collections.abc import Callable


class DeltaNetConfig(NamedTuple):
    """The model's static shape and the reference configuration's defaults.

    ``beta_scale`` is 2.0 for the negative-eigenvalue extension (Grazzi et al.'s
    ``sigmoid_scale``) and 1.0 for the original DeltaNet.
    """

    vocab: int
    n_layers: int
    d_model: int
    n_heads: int
    conv_size: int = 4
    beta_scale: float = 2.0
    norm_eps: float = 1e-6
    hidden_ratio: int = 4
    initializer_range: float = 0.02


def mlp_width(d_model: int, hidden_ratio: int = 4) -> int:
    """The SwiGLU width: 2/3 of ``hidden_ratio * d_model``, rounded up to a multiple of 256.

    As ``DeltaNetMLP`` computes ``intermediate_size`` when none is given.
    """
    width = int(d_model * hidden_ratio * 2 / 3)
    return 256 * ((width + 256 - 1) // 256)


class DeltaNetLayer(NamedTuple):
    """One block: the DeltaNet layer and the SwiGLU MLP, each behind its RMSNorm.

    Linear weights are stored ``[in, out]`` and applied as ``x @ w``. Convolution
    weights are ``[channels, width]``, one depthwise filter per channel.
    """

    attn_norm: Float[Array, "d"]
    query: Float[Array, "d d"]
    key: Float[Array, "d d"]
    value: Float[Array, "d d"]
    beta: Float[Array, "d heads"]
    query_conv: Float[Array, "d width"]
    key_conv: Float[Array, "d width"]
    value_conv: Float[Array, "d width"]
    output_norm: Float[Array, "head_dim"]
    output: Float[Array, "d d"]
    mlp_norm: Float[Array, "d"]
    gate: Float[Array, "d two_ff"]
    down: Float[Array, "ff d"]


class DeltaNetParams(NamedTuple):
    """The embedding, the blocks, the final norm, and the untied output head."""

    embedding: Float[Array, "vocab d"]
    layers: tuple[DeltaNetLayer, ...]
    final_norm: Float[Array, "d"]
    head: Float[Array, "d vocab"]


def _xavier_uniform(key: Array, fan_in: int, fan_out: int, gain: float) -> Float[Array, "i o"]:
    """PyTorch's ``xavier_uniform_``: uniform within gain * sqrt(6 / (fan_in + fan_out))."""
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, (fan_in, fan_out), jnp.float32, -bound, bound)


def _normal(key: Array, shape: tuple[int, ...], std: float) -> Array:
    return std * jax.random.normal(key, shape, dtype=jnp.float32)


def init_deltanet(config: DeltaNetConfig, seed: int) -> DeltaNetParams:
    """Initialize as the reference does.

    The DeltaNet layer's linear maps, its output projection among them, take the
    layer's own Xavier-uniform initialization with gain 2^-2.5, and are left so
    by the model's initialization. Its short convolutions keep PyTorch's
    default: uniform within 1/sqrt(fan-in), with fan-in equal to the width,
    since each filter reads one channel. The MLP's maps, the embedding, and the
    head draw from a normal with std ``initializer_range``, and the MLP's down
    projection is divided by sqrt(2 * layers). Every norm's gain starts at one.

    Args:
        config: the model's shape.
        seed: the initialization seed.

    Returns:
        The parameters.
    """
    d, heads = config.d_model, config.n_heads
    ff = mlp_width(d, config.hidden_ratio)
    std = config.initializer_range
    rescale = 1.0 / math.sqrt(2 * config.n_layers)
    gain = 2.0**-2.5
    conv_bound = 1.0 / math.sqrt(config.conv_size)
    key_embed, key_head, *layer_keys = jax.random.split(
        jax.random.PRNGKey(seed), 2 + config.n_layers
    )
    layers: list[DeltaNetLayer] = []
    for layer_key in layer_keys:
        kq, kk, kv, kb, kcq, kck, kcv, ko, kg, kd = jax.random.split(layer_key, 10)

        def conv(key: Array) -> Array:
            return jax.random.uniform(
                key, (d, config.conv_size), jnp.float32, -conv_bound, conv_bound
            )

        layers.append(
            DeltaNetLayer(
                attn_norm=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
                query=_xavier_uniform(kq, d, d, gain),
                key=_xavier_uniform(kk, d, d, gain),
                value=_xavier_uniform(kv, d, d, gain),
                beta=_xavier_uniform(kb, d, heads, gain),
                query_conv=conv(kcq),
                key_conv=conv(kck),
                value_conv=conv(kcv),
                output_norm=jnp.ones(d // heads, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
                output=_xavier_uniform(ko, d, d, gain),
                mlp_norm=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
                gate=_normal(kg, (d, 2 * ff), std),
                down=_normal(kd, (ff, d), std) * rescale,
            )
        )
    return DeltaNetParams(
        embedding=_normal(key_embed, (config.vocab, d), std),
        layers=tuple(layers),
        final_norm=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
        head=_normal(key_head, (d, config.vocab), std),
    )


def rms_norm(
    x: Float[Array, "... d"], gain: Float[Array, "d"], eps: float
) -> Float[Array, "... d"]:
    """RMSNorm as fla's ``rms_norm_ref``: ``x * rsqrt(mean(x^2) + eps) * gain``, last axis."""
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * gain


def short_convolution(
    x: Float[Array, "batch time d"], weight: Float[Array, "d width"]
) -> Float[Array, "batch time d"]:
    """The ``ShortConvolution`` of fla, without bias or activation: a causal depthwise convolution.

    As ``nn.Conv1d`` with ``groups=channels`` and ``padding=width - 1``, cut to the
    first ``time`` outputs: output t sums ``weight[:, j] * x[t - (width - 1) + j]``,
    with zeros before the sequence starts.

    Args:
        x: the projected sequence.
        weight: one filter per channel.

    Returns:
        The convolved sequence, same shape.
    """
    width = weight.shape[1]
    time = x.shape[1]
    padded = jnp.pad(x, ((0, 0), (width - 1, 0), (0, 0)))  # pyright: ignore[reportUnknownMemberType]
    return sum(padded[:, j : j + time, :] * weight[:, j] for j in range(width))  # pyright: ignore[reportReturnType]


def l2_normalize(x: Float[Array, "... d"], eps: float = 1e-6) -> Float[Array, "... d"]:
    """PyTorch's ``F.normalize``: ``x / max(||x||, eps)`` over the last axis.

    The norm is taken through a guarded square root, so the gradient stays
    finite at an all-zero vector, where it is zero; the forward value is the
    same everywhere.
    """
    squared = jnp.sum(x * x, axis=-1, keepdims=True)
    positive = squared > 0
    norm = jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)
    return x / jnp.maximum(norm, eps)


def delta_rule(
    query: Float[Array, "batch heads time dk"],
    key: Float[Array, "batch heads time dk"],
    value: Float[Array, "batch heads time dv"],
    beta: Float[Array, "batch heads time"],
) -> Float[Array, "batch heads time dv"]:
    """The delta rule, step for step as fla's ``delta_rule_recurrence``.

    Queries are scaled by dk^-1/2. At each step, v' = beta (v - S^T k) and
    S <- S + k v'^T, so S_t = (I - beta k k^T) S_{t-1} + beta k v^T; the output is
    S_t^T q_t. The state starts at zero. The scan body is gradient-checkpointed,
    which changes the backward pass's memory, not its result.

    Args:
        query: the queries, L2-normalized.
        key: the keys, L2-normalized.
        value: the values.
        beta: the write strength per head and step.

    Returns:
        The outputs.
    """
    dk = query.shape[-1]
    query = query * dk**-0.5
    batch, heads, _, dv = value.shape
    state = jnp.zeros((batch, heads, dk, dv), dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]

    def step(
        s: Float[Array, "batch heads dk dv"],
        inputs: tuple[Array, Array, Array, Array],
    ) -> tuple[Float[Array, "batch heads dk dv"], Float[Array, "batch heads dv"]]:
        q_t, k_t, v_t, beta_t = inputs
        corrected = beta_t[..., None] * (v_t - jnp.einsum("bhkv,bhk->bhv", s, k_t))  # pyright: ignore[reportUnknownMemberType]
        s = s + jnp.einsum("bhk,bhv->bhkv", k_t, corrected)  # pyright: ignore[reportUnknownMemberType]
        return s, jnp.einsum("bhk,bhkv->bhv", q_t, s)  # pyright: ignore[reportUnknownMemberType]

    time_major = (
        jnp.moveaxis(query, 2, 0),
        jnp.moveaxis(key, 2, 0),
        jnp.moveaxis(value, 2, 0),
        jnp.moveaxis(beta, 2, 0),
    )
    # The step runs under ``jax.checkpoint``: the backward pass recomputes each step's
    # intermediates from the carried state instead of storing all of them. At the
    # possession batch of 128 the training step needs 8.8 GiB of temporaries
    # instead of 15.1 GiB, which did not fit a 16 GiB card. The
    # forward pass and the gradient are unchanged; checked bit-identical on CPU.
    checkpointed = cast("Callable[..., tuple[Array, Array]]", jax.checkpoint(step))  # pyright: ignore[reportUnknownMemberType]
    _, outputs = jax.lax.scan(checkpointed, state, time_major)
    return jnp.moveaxis(outputs, 0, 2)


def deltanet_layer(
    layer: DeltaNetLayer, h: Float[Array, "batch time d"], config: DeltaNetConfig
) -> Float[Array, "batch time d"]:
    """The DeltaNet layer on normalized input, ``DeltaNetNoTriton.forward`` in ``chunk``-free form.

    Projections, each followed by its short convolution and SiLU; split into heads;
    L2 normalization of queries and keys; beta = beta_scale * sigmoid(h w_beta);
    the delta rule; RMSNorm per head; the output projection.
    """
    batch, time, d = h.shape
    heads = config.n_heads

    def heads_first(x: Array) -> Array:
        return jnp.moveaxis(x.reshape(batch, time, heads, d // heads), 2, 1)

    q = heads_first(jax.nn.silu(short_convolution(h @ layer.query, layer.query_conv)))
    k = heads_first(jax.nn.silu(short_convolution(h @ layer.key, layer.key_conv)))
    v = heads_first(jax.nn.silu(short_convolution(h @ layer.value, layer.value_conv)))
    q, k = l2_normalize(q), l2_normalize(k)
    beta = jnp.moveaxis(config.beta_scale * jax.nn.sigmoid(h @ layer.beta), 2, 1)
    o = jnp.moveaxis(delta_rule(q, k, v, beta), 1, 2)
    o = rms_norm(o, layer.output_norm, config.norm_eps)
    return o.reshape(batch, time, d) @ layer.output


def apply_deltanet(
    params: DeltaNetParams, ids: Int[Array, "batch time"], *, config: DeltaNetConfig
) -> Float[Array, "batch time vocab"]:
    """Embed, run the blocks, normalize, and read out through the untied head.

    Each block is pre-norm, as the Triton ``DeltaNetBlock``: RMSNorm, the DeltaNet
    layer, the residual; RMSNorm, the SwiGLU MLP (SiLU(gate) * up, then down), the
    residual.

    Args:
        params: the model's parameters.
        ids: the token ids.
        config: the static shape.

    Returns:
        Next-token logits.
    """
    x = params.embedding[ids]
    for layer in params.layers:
        x = x + deltanet_layer(layer, rms_norm(x, layer.attn_norm, config.norm_eps), config)
        h = rms_norm(x, layer.mlp_norm, config.norm_eps)
        gate, up = jnp.split(h @ layer.gate, 2, axis=-1)
        x = x + (jax.nn.silu(gate) * up) @ layer.down
    return rms_norm(x, params.final_norm, config.norm_eps) @ params.head


def bind_config(config: DeltaNetConfig) -> "type(apply_deltanet)":  # type: ignore[valid-type]
    """An apply function with the configuration bound in."""

    def bound(params: DeltaNetParams, ids: Int[Array, "batch time"]) -> Array:
        return apply_deltanet(params, ids, config=config)

    return bound


def n_parameters(params: DeltaNetParams) -> int:
    """The trained parameter count, for the results record."""
    return sum(int(jnp.size(leaf)) for leaf in jax.tree.leaves(params))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
