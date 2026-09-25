"""Tests for the LSTM baseline.

Run on Haiku's own initialized parameters, the LSTM must give the logits of Delétang et
al.'s ``make_rnn`` over ``hk.LSTM``, stored in ``tests/fixtures/reference_outputs.npz`` by
``tools/make_reference_fixtures.py``. Its initialization must be Haiku's, its size the one
the design gives, and no output may depend on a later token.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from baselines import lstm

FIXTURES = np.load(Path(__file__).parent / "fixtures" / "reference_outputs.npz")


def test_logits_match_the_reference_model_on_its_own_parameters() -> None:
    """With Haiku's parameters loaded, ``apply_lstm`` gives the reference logits to 1e-5."""
    gate_weight = jnp.asarray(FIXTURES["lstm_gate_weight"])
    out_weight = jnp.asarray(FIXTURES["lstm_out_weight"])
    hidden, vocab = out_weight.shape
    params = lstm.LstmParams(
        gate_weight=gate_weight,
        gate_bias=jnp.asarray(FIXTURES["lstm_gate_bias"]),
        out_weight=out_weight,
        out_bias=jnp.asarray(FIXTURES["lstm_out_bias"]),
    )
    logits = lstm.apply_lstm(
        params, jnp.asarray(FIXTURES["lstm_ids"]), config=lstm.LstmConfig(vocab, hidden)
    )
    np.testing.assert_allclose(np.asarray(logits), FIXTURES["lstm_logits"], atol=1e-5)


def test_initialization_is_haikus_and_the_size_is_the_designs() -> None:
    """Weights lie within two standard deviations of 1/sqrt(fan-in), biases are zero.

    Over the 153-token event vocabulary with 2,048 hidden units, the model has 18,352,281
    parameters.
    """
    config = lstm.LstmConfig(vocab=153, hidden=2_048)
    params = lstm.init_lstm(config, seed=0)
    assert lstm.n_parameters(params) == 18_352_281
    gate_bound = 2.0 / (153 + 2_048) ** 0.5
    out_bound = 2.0 / 2_048**0.5
    assert float(jnp.abs(params.gate_weight).max()) <= gate_bound
    assert float(jnp.abs(params.out_weight).max()) <= out_bound
    assert not params.gate_bias.any()
    assert not params.out_bias.any()


def test_outputs_never_depend_on_later_tokens() -> None:
    """Changing the tokens after a position leaves every logit up to that position unchanged."""
    config = lstm.LstmConfig(vocab=20, hidden=32)
    params = lstm.init_lstm(config, seed=1)
    ids = jax.random.randint(jax.random.PRNGKey(2), (2, 12), 0, 20)
    changed = ids.at[:, 7:].set((ids[:, 7:] + 3) % 20)
    first = lstm.apply_lstm(params, ids, config=config)
    second = lstm.apply_lstm(params, changed, config=config)
    np.testing.assert_allclose(np.asarray(first[:, :7]), np.asarray(second[:, :7]), atol=1e-6)
    assert not np.allclose(np.asarray(first[:, 7:]), np.asarray(second[:, 7:]))
