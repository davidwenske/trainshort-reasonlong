"""The transformer baseline, a pre-norm decoder with rotary positions.

Positions enter through rotary embeddings (Su et al., 2021) applied to the
queries and keys of every layer. The block is pre-norm with RMSNorm (Zhang and
Sennrich, 2019), SwiGLU MLPs (Shazeer, 2020), no bias vectors in attention
or MLP, tied input-output embeddings, and residual-scaled output
projections (Radford et al., 2019). The optimizer settings come from
:mod:`baselines.common`. Attention runs through the fused
scaled-dot-product kernel in bf16 with fp32 residuals. A quadratic fp32
path computes the same attention for the test that checks the two agree.
"""

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

# The standard deviation of the embedding and every matrix at initialization.
# Output projections are further shrunk by the square root of twice the layer count.
INIT_SCALE = 0.02


class TransformerConfig(NamedTuple):
    """The architecture's static shape, attention path, and position scheme.

    Attention defaults to the fused bf16 kernel, which needs a cuDNN GPU.
    ``"reference"`` selects the quadratic fp32 path used by the equivalence
    test. ``max_position`` of zero gives each token its index as its rotary
    position. A positive ``max_position`` L gives randomized positions
    (Ruoss et al., 2023): see :func:`randomized_positions`.
    """

    vocab: int
    n_layers: int
    d_model: int
    n_heads: int
    attention: Literal["flash", "reference"] = "flash"
    rope_theta: float = 10000.0
    max_position: int = 0
    position_seed: int = 0


class AttentionParams(NamedTuple):
    """One attention block's projections, without bias vectors."""

    query: Float[Array, "d d"]
    key: Float[Array, "d d"]
    value: Float[Array, "d d"]
    output: Float[Array, "d d"]


class MlpParams(NamedTuple):
    """One SwiGLU block's matrices, without bias vectors."""

    gate: Float[Array, "ff d"]
    up: Float[Array, "ff d"]
    down: Float[Array, "d ff"]


class TransformerLayer(NamedTuple):
    """One pre-norm layer holds the norm gains and the two residual branches."""

    attention_gain: Float[Array, "d"]
    attention: AttentionParams
    mlp_gain: Float[Array, "d"]
    mlp: MlpParams


class TransformerParams(NamedTuple):
    """The tied embedding, the layer stack, and the final norm gain."""

    embedding: Float[Array, "vocab d"]
    layers: tuple[TransformerLayer, ...]
    final_gain: Float[Array, "d"]


def _mlp_width(d_model: int) -> int:
    """The SwiGLU hidden width: eight-thirds of the model width, rounded up to a multiple of 32."""
    return -(-8 * d_model // 3 // 32) * 32


def init_transformer(config: TransformerConfig, seed: int) -> TransformerParams:
    """Initialize the transformer's parameters from one seed.

    The embedding and every matrix draw from a normal with standard
    deviation INIT_SCALE, and every norm gain starts at one. The two output
    projections of each layer are additionally shrunk by the square root of
    twice the layer count.

    Args:
        config: the architecture's shape.
        seed: the initialization seed.

    Returns:
        The initialized parameters.
    """
    d, ff = config.d_model, _mlp_width(config.d_model)
    residual_scale = 1.0 / math.sqrt(2 * config.n_layers)
    key = jax.random.PRNGKey(seed)
    key_embed, *layer_keys = jax.random.split(key, 1 + config.n_layers)

    def matrix(k: Array, shape: tuple[int, int], scale: float = INIT_SCALE) -> Array:
        return scale * jax.random.normal(k, shape, dtype=jnp.float32)

    layers: list[TransformerLayer] = []
    for layer_key in layer_keys:
        kq, kk, kv, ko, kg, ku, kd = jax.random.split(layer_key, 7)
        layers.append(
            TransformerLayer(
                attention_gain=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
                attention=AttentionParams(
                    query=matrix(kq, (d, d)),
                    key=matrix(kk, (d, d)),
                    value=matrix(kv, (d, d)),
                    output=matrix(ko, (d, d), INIT_SCALE * residual_scale),
                ),
                mlp_gain=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
                mlp=MlpParams(
                    gate=matrix(kg, (ff, d)),
                    up=matrix(ku, (ff, d)),
                    down=matrix(kd, (d, ff), INIT_SCALE * residual_scale),
                ),
            )
        )
    return TransformerParams(
        embedding=matrix(key_embed, (config.vocab, d)),
        layers=tuple(layers),
        final_gain=jnp.ones(d, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
    )


def _rms_norm(x: Float[Array, "... d"], gain: Float[Array, "d"]) -> Float[Array, "... d"]:
    """Root-mean-square normalization with a learned gain."""
    scale = jax.lax.rsqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)
    return x * scale * gain


def rotate(
    x: Float[Array, "... dh"], positions: Int[Array, "..."], theta: float = 10000.0
) -> Float[Array, "... dh"]:
    """Apply the rotary position transform along the last axis.

    The dot product of a
    rotated query and key depends on their positions only through the
    offset between them.

    Args:
        x: the vectors to rotate, last axis even-sized.
        positions: the integer positions, broadcastable to ``x``'s batch.
        theta: the rotary base.

    Returns:
        The rotated vectors.
    """
    half = x.shape[-1] // 2
    exponent = jnp.arange(half, dtype=jnp.float32) / half  # pyright: ignore[reportUnknownMemberType]
    rates = theta ** (-exponent)
    angles = positions[..., None].astype(jnp.float32) * rates
    first, second = x[..., :half], x[..., half:]
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    return jnp.concatenate([first * cos - second * sin, first * sin + second * cos], axis=-1)


def randomized_positions(
    ids: Int[Array, "batch time"], max_position: int, seed: int
) -> Int[Array, "batch time"]:
    """Randomized positional encodings' positions (Ruoss et al., 2023, Section 3).

    For a row of n tokens, n positions are sampled uniformly without replacement
    from {0, ..., max_position - 1} and sorted ascending; token j takes the j-th.
    The paper sizes the sample by the sequence's length, in training and at test
    time alike, so every sequence's positions spread over the whole range and a
    longer sequence is denser. A row's n is its count of non-pad tokens (the pad
    is 0 in every view); the padded tail takes the positions after the sample,
    which no real token attends to. One permutation serves the whole batch, so
    rows of equal length share their positions (a question's candidates in the
    evaluator) and a row's positions do not change when the batch is padded
    wider. The key folds the seed with a hash of each row's first token, so each
    batch draws its own permutation while the apply function keeps its
    two-argument interface. Token j's position depends on the row's length, as
    the paper's does, and not on which tokens follow it.

    Args:
        ids: the batch's tokens, zero-padded after each row.
        max_position: the maximum position L, well above the longest test sequence.
        seed: the scheme's base seed.

    Returns:
        Each row's positions, strictly increasing along time.
    """
    batch, time = ids.shape
    weights = jnp.arange(1, batch + 1, dtype=jnp.uint32) * jnp.uint32(2654435761)  # pyright: ignore[reportUnknownMemberType]
    digest = jnp.sum(ids[:, 0].astype(jnp.uint32) * weights, dtype=jnp.uint32)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), digest)
    # The first n entries of one random permutation are a uniform n-subset for every n.
    permutation = jax.random.permutation(key, max_position)[:time]
    lengths = jnp.sum(ids != 0, axis=1)
    index = jnp.arange(time)  # pyright: ignore[reportUnknownMemberType]
    tail = max_position + index
    values = jnp.where(index[None, :] < lengths[:, None], permutation[None, :], tail[None, :])
    positions = jnp.sort(values, axis=1)
    return jnp.minimum(positions, max_position - 1).astype(jnp.int32)


def apply_transformer(
    params: TransformerParams,
    ids: Int[Array, "batch time"],
    *,
    config: TransformerConfig,
    dropout: float = 0.0,
    key: Array | None = None,
) -> Float[Array, "batch time vocab"]:
    """Embed, run the layer stack, and read out through the tied embedding.

    Args:
        params: the model parameters.
        ids: the byte ids.
        config: the static architecture description.
        dropout: residual-branch dropout rate. Zero disables it.
        key: the dropout key. Without one, dropout is skipped.

    Returns:
        Next-byte logits.
    """
    batch, time = ids.shape
    head_dim = config.d_model // config.n_heads
    if config.max_position:
        positions = randomized_positions(ids, config.max_position, config.position_seed)
    else:
        positions = jnp.broadcast_to(
            jnp.arange(time, dtype=jnp.int32)[None, :],  # pyright: ignore[reportUnknownMemberType]
            (batch, time),
        )

    def drop(x: Float[Array, "..."], subkey: Array | None) -> Float[Array, "..."]:
        if dropout <= 0.0 or subkey is None:
            return x
        keep = jax.random.bernoulli(subkey, 1.0 - dropout, x.shape)
        return x * keep / (1.0 - dropout)

    x = params.embedding[ids]
    for layer in params.layers:
        normed = _rms_norm(x, layer.attention_gain)

        def project(matrix: Float[Array, "d d"], values: Float[Array, "batch time d"]) -> Array:
            return (values @ matrix.T).reshape(batch, time, config.n_heads, head_dim)

        q = project(layer.attention.query, normed)
        k = project(layer.attention.key, normed)
        v = project(layer.attention.value, normed)
        q = rotate(q, positions[:, :, None], config.rope_theta)
        k = rotate(k, positions[:, :, None], config.rope_theta)
        if config.attention == "flash":
            # the fused kernel path, bf16 compute with fp32 residual
            attended = jax.nn.dot_product_attention(  # pyright: ignore[reportUnknownMemberType]
                q.astype(jnp.bfloat16),
                k.astype(jnp.bfloat16),
                v.astype(jnp.bfloat16),
                is_causal=True,
                implementation="cudnn",
            ).astype(jnp.float32)
        else:
            causal = jnp.tril(jnp.ones((time, time), dtype=bool))  # pyright: ignore[reportUnknownMemberType]
            qh, kh, vh = (jnp.swapaxes(part, 1, 2) for part in (q, k, v))
            scores = (qh @ jnp.swapaxes(kh, -1, -2)) / math.sqrt(head_dim)
            scores = jnp.where(causal[None, None], scores, -jnp.inf)
            weights = jax.nn.softmax(scores, axis=-1)
            attended = jnp.swapaxes(weights @ vh, 1, 2)
        attended = attended.reshape(batch, time, config.d_model)
        if key is not None:
            key, sub = jax.random.split(key)
        else:
            sub = None
        x = x + drop(attended @ layer.attention.output.T, sub)

        normed = _rms_norm(x, layer.mlp_gain)
        mixed = jax.nn.silu(normed @ layer.mlp.gate.T) * (normed @ layer.mlp.up.T)
        if key is not None:
            key, sub = jax.random.split(key)
        else:
            sub = None
        x = x + drop(mixed @ layer.mlp.down.T, sub)

    x = _rms_norm(x, params.final_gain)
    return x @ params.embedding.T


def bind_config(config: TransformerConfig) -> "type(apply_transformer)":  # type: ignore[valid-type]
    """An apply function with the configuration bound in."""

    def bound(params: TransformerParams, ids: Int[Array, "batch time"]) -> Array:
        return apply_transformer(params, ids, config=config)

    return bound


def n_parameters(params: TransformerParams) -> int:
    """The trained parameter count, for the results record."""
    return sum(int(jnp.size(leaf)) for leaf in jax.tree.leaves(params))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
