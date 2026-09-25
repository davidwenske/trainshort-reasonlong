"""The LSTM baseline: Delétang et al.'s single-layer LSTM over one-hot tokens.

Every part follows a source, cited where it is built.

- Delétang et al. (2023), *Neural Networks and the Chomsky Hierarchy*, Appendix A:
  "a vanilla single-layer LSTM (Hochreiter & Schmidhuber, 1997)". Their
  ``models/rnn.py`` (``make_rnn``) feeds one-hot tokens to the LSTM, applies a ReLU
  to its outputs, and maps them to the output size with one linear layer.
- Haiku's ``LSTM`` (dm-haiku v0.0.12, ``haiku/_src/recurrent.py``), the cell
  Delétang et al. use: one linear map over the concatenation [x, h] gives the gates
  in the order i, g, f, o; f = sigmoid(f + 1), the forget bias of Jozefowicz et al.
  (2015); c = f c + sigmoid(i) tanh(g); h = sigmoid(o) tanh(c). There are no
  peephole connections. The initial state is zero.
- Haiku's ``Linear`` (``haiku/_src/basic.py``) draws weights from a normal truncated
  at two standard deviations, scaled by 1/sqrt(fan-in) (``initializers.py``), and
  sets biases to zero.

The hidden size is this repository's choice, made to match the transformer
baseline's size. Delétang et al. use 256 for their small tasks.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


class LstmConfig(NamedTuple):
    """The LSTM's static shape: the token vocabulary and the hidden size."""

    vocab: int
    hidden: int


class LstmParams(NamedTuple):
    """The gate map over [one-hot token, hidden state] and the readout.

    Attributes:
        gate_weight: shape ``[vocab + hidden, 4 * hidden]``, columns in gate order
            i, g, f, o, as Haiku's single ``hk.Linear(4 * hidden_size)``.
        gate_bias: shape ``[4 * hidden]``.
        out_weight: shape ``[hidden, vocab]``, the readout's ``hk.Linear``.
        out_bias: shape ``[vocab]``.
    """

    gate_weight: Float[Array, "fan_in four_h"]
    gate_bias: Float[Array, "four_h"]
    out_weight: Float[Array, "h vocab"]
    out_bias: Float[Array, "vocab"]


def _haiku_linear_weight(key: Array, fan_in: int, fan_out: int) -> Float[Array, "i o"]:
    """Haiku's default ``Linear`` weight: truncated normal in (-2, 2), times 1/sqrt(fan-in)."""
    stddev = 1.0 / fan_in**0.5
    return stddev * jax.random.truncated_normal(key, -2.0, 2.0, (fan_in, fan_out), jnp.float32)


def init_lstm(config: LstmConfig, seed: int) -> LstmParams:
    """Initialize the LSTM as Haiku initializes its ``LSTM`` and ``Linear`` modules.

    Args:
        config: the vocabulary and hidden size.
        seed: the initialization seed.

    Returns:
        The parameters: truncated-normal weights, zero biases.
    """
    key_gate, key_out = jax.random.split(jax.random.PRNGKey(seed))
    fan_in = config.vocab + config.hidden
    return LstmParams(
        gate_weight=_haiku_linear_weight(key_gate, fan_in, 4 * config.hidden),
        gate_bias=jnp.zeros(4 * config.hidden, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
        out_weight=_haiku_linear_weight(key_out, config.hidden, config.vocab),
        out_bias=jnp.zeros(config.vocab, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
    )


def lstm_cell(
    params: LstmParams,
    token_gates: Float[Array, "batch four_h"],
    hidden: Float[Array, "batch h"],
    cell: Float[Array, "batch h"],
) -> tuple[Float[Array, "batch h"], Float[Array, "batch h"]]:
    """One step of Haiku's LSTM cell.

    ``token_gates`` is the one-hot token's share of the gate map, ``onehot(x) @
    gate_weight[:vocab]``, computed ahead of the scan as a row lookup, which gives
    the same sum. The hidden state's share and the bias are added here.

    Args:
        params: the LSTM's parameters.
        token_gates: the input's contribution to the four gates.
        hidden: the previous hidden state h.
        cell: the previous cell state c.

    Returns:
        The new hidden state and cell state.
    """
    vocab = params.gate_weight.shape[0] - hidden.shape[-1]
    gated = token_gates + hidden @ params.gate_weight[vocab:] + params.gate_bias
    i, g, f, o = jnp.split(gated, 4, axis=-1)
    f = jax.nn.sigmoid(f + 1.0)
    new_cell = f * cell + jax.nn.sigmoid(i) * jnp.tanh(g)
    new_hidden = jax.nn.sigmoid(o) * jnp.tanh(new_cell)
    return new_hidden, new_cell


def apply_lstm(
    params: LstmParams, ids: Int[Array, "batch time"], *, config: LstmConfig
) -> Float[Array, "batch time vocab"]:
    """Run the LSTM over a token sequence and read out next-token logits at every position.

    Args:
        params: the LSTM's parameters.
        ids: the token ids, read as one-hot vectors.
        config: the static shape.

    Returns:
        Logits: the ReLU of each hidden state through the readout.
    """
    batch = ids.shape[0]
    token_gates = params.gate_weight[: config.vocab][ids]  # one-hot(ids) @ W_x, as a lookup
    zeros = jnp.zeros((batch, config.hidden), dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]

    def step(
        state: tuple[Float[Array, "batch h"], Float[Array, "batch h"]],
        gates_t: Float[Array, "batch four_h"],
    ) -> tuple[tuple[Float[Array, "batch h"], Float[Array, "batch h"]], Float[Array, "batch h"]]:
        hidden, cell = lstm_cell(params, gates_t, *state)
        return (hidden, cell), hidden

    _, hiddens = jax.lax.scan(step, (zeros, zeros), jnp.swapaxes(token_gates, 0, 1))
    hiddens = jnp.swapaxes(hiddens, 0, 1)
    return jax.nn.relu(hiddens) @ params.out_weight + params.out_bias


def bind_config(config: LstmConfig) -> "type(apply_lstm)":  # type: ignore[valid-type]
    """An apply function with the configuration bound in."""

    def bound(params: LstmParams, ids: Int[Array, "batch time"]) -> Array:
        return apply_lstm(params, ids, config=config)

    return bound


def n_parameters(params: LstmParams) -> int:
    """The trained parameter count, for the results record."""
    return sum(int(jnp.size(leaf)) for leaf in jax.tree.leaves(params))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
