"""Write the reference outputs the baseline tests compare against.

Run once, outside this repository's environment, in an environment with PyTorch, JAX,
and Haiku. It writes ``tests/fixtures/reference_outputs.npz``, which the tests read.
This repository itself depends on neither PyTorch nor Haiku.

    uv venv /tmp/fixtures --python 3.12
    uv pip install --python /tmp/fixtures torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python /tmp/fixtures numpy jax==0.4.30 jaxlib==0.4.30 dm-haiku==0.0.12
    /tmp/fixtures/bin/python tools/make_reference_fixtures.py

Every reference below is the official code, called directly or copied with only its
formatting changed. A copied function keeps its authors' names and signatures, so each line
of it that a lint rule would change names that rule.

- ``delta_rule_recurrence``: copied from Grazzi et al.'s modified
  flash-linear-attention, ``fla/ops/delta_rule/naive.py``
  (github.com/automl/unlocking_state_tracking, MIT licence).
- The short convolution: ``torch.nn.Conv1d`` with ``groups=channels``,
  ``padding=width - 1`` and no bias, cut to the sequence length, the path fla's
  ``ShortConvolution.forward`` takes without the CUDA kernel.
- RMSNorm and L2 normalization: ``torch.nn.functional.rms_norm`` and
  ``torch.nn.functional.normalize``.
- The LSTM: Delétang et al.'s ``make_rnn``, copied from
  ``models/rnn.py`` (github.com/google-deepmind/neural_networks_chomsky_hierarchy,
  Apache-2.0), with the Tape-RNN branch removed, over Haiku's own ``hk.LSTM``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import haiku as hk
import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import torch
from torch.nn import functional

if TYPE_CHECKING:
    from collections.abc import Callable

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "reference_outputs.npz"


# --- Copied, formatting only: fla/ops/delta_rule/naive.py (Grazzi et al.'s modified fla) ---
def delta_rule_recurrence(q, k, v, beta):  # noqa: ANN001, ANN201, D103
    b, h, l, d_k = q.shape  # noqa: E741
    d_v = v.shape[-1]
    o = torch.zeros_like(v)
    S = torch.zeros(b, h, d_k, d_v).to(v)  # noqa: N806
    q = q * (d_k**-0.5)

    if beta.ndim < v.ndim:
        beta = beta[..., None]

    for i in range(l):
        _k = k[:, :, i]
        _q = q[:, :, i]
        _v = v[:, :, i].clone()
        beta_i = beta[:, :, i]
        _v = _v - (S.clone() * _k[..., None]).sum(-2)
        _v = _v * beta_i
        S = S.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2)  # noqa: N806
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", _q, S)

    return o


# --- Copied, formatting only: neural_networks_chomsky_hierarchy/models/rnn.py, with the
# Tape-RNN branch removed ---
def make_rnn(  # noqa: D103
    output_size: int,
    rnn_core: type[hk.RNNCore],
    return_all_outputs: bool = False,
    input_window: int = 1,
    **rnn_kwargs: Any,  # noqa: ANN401
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    def rnn_model(x: jnp.ndarray, input_length: int = 1) -> jnp.ndarray:
        core = rnn_core(**rnn_kwargs)
        initial_state = core.initial_state(x.shape[0])

        batch_size, seq_length, embed_size = x.shape
        if seq_length % input_window != 0:
            x = jnp.pad(x, ((0, 0), (0, input_window - seq_length % input_window), (0, 0)))
        new_seq_length = x.shape[1]
        x = jnp.reshape(x, (batch_size, new_seq_length // input_window, input_window, embed_size))

        x = hk.Flatten(preserve_dims=2)(x)

        output, _ = hk.dynamic_unroll(
            core, x, initial_state, time_major=False, return_all_states=True
        )
        output = jnp.reshape(output, (batch_size, new_seq_length, output.shape[-1]))

        if not return_all_outputs:
            output = output[:, -1, :]  # (batch, time, alphabet_dim)
        output = jnn.relu(output)
        return hk.Linear(output_size)(output)

    return rnn_model


def main() -> None:
    """Compute every reference output and write the fixtures file."""
    rng = np.random.default_rng(20261106)
    torch.manual_seed(0)
    arrays: dict[str, np.ndarray] = {}

    # The delta rule: L2-normalized queries and keys, write strengths in (0, 2).
    b, h, steps, dk, dv = 2, 3, 11, 8, 5
    q = functional.normalize(
        torch.tensor(rng.standard_normal((b, h, steps, dk)), dtype=torch.float32), dim=-1
    )
    k = functional.normalize(
        torch.tensor(rng.standard_normal((b, h, steps, dk)), dtype=torch.float32), dim=-1
    )
    v = torch.tensor(rng.standard_normal((b, h, steps, dv)), dtype=torch.float32)
    beta = torch.tensor(2.0 * rng.random((b, h, steps)), dtype=torch.float32)
    arrays |= {
        "delta_q": q.numpy(),
        "delta_k": k.numpy(),
        "delta_v": v.numpy(),
        "delta_beta": beta.numpy(),
    }
    arrays["delta_out"] = delta_rule_recurrence(q, k, v, beta).numpy()

    # The short convolution: depthwise, causal, no bias.
    channels, width, length = 6, 4, 13
    conv = torch.nn.Conv1d(
        channels, channels, width, groups=channels, padding=width - 1, bias=False
    )
    x = torch.tensor(rng.standard_normal((2, length, channels)), dtype=torch.float32)
    with torch.no_grad():
        y = conv(x.transpose(1, 2))[..., :length].transpose(1, 2)
    arrays |= {
        "conv_x": x.numpy(),
        "conv_weight": conv.weight.detach()[:, 0, :].numpy(),
        "conv_out": y.numpy(),
    }

    # RMSNorm and L2 normalization, at the reference's epsilon of 1e-6.
    x = torch.tensor(rng.standard_normal((3, 7, 10)), dtype=torch.float32)
    gain = torch.tensor(rng.standard_normal(10), dtype=torch.float32)
    arrays |= {
        "norm_x": x.numpy(),
        "norm_gain": gain.numpy(),
        "rms_out": functional.rms_norm(x, [10], gain, 1e-6).numpy(),
        "l2_out": functional.normalize(x, eps=1e-6, dim=-1).numpy(),
    }

    # The LSTM: one-hot tokens through Delétang et al.'s model over Haiku's LSTM.
    vocab, hidden, batch, time = 7, 9, 2, 6
    model = hk.transform(make_rnn(vocab, hk.LSTM, return_all_outputs=True, hidden_size=hidden))
    ids = rng.integers(0, vocab, size=(batch, time))
    onehot = jnn.one_hot(ids, vocab)
    params = model.init(jax.random.PRNGKey(0), onehot)
    logits = model.apply(params, None, onehot)
    arrays |= {
        "lstm_ids": ids.astype(np.int32),
        "lstm_gate_weight": np.asarray(params["lstm/linear"]["w"]),
        "lstm_gate_bias": np.asarray(params["lstm/linear"]["b"]),
        "lstm_out_weight": np.asarray(params["linear"]["w"]),
        "lstm_out_bias": np.asarray(params["linear"]["b"]),
        "lstm_logits": np.asarray(logits),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **arrays)
    print(f"wrote {OUT} with {sorted(arrays)}")


if __name__ == "__main__":
    main()
