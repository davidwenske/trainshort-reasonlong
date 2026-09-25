"""Tests for the DeltaNet baseline.

The recurrence, the short convolution, RMSNorm, and L2 normalization must match the
official reference code's outputs, stored in ``tests/fixtures/reference_outputs.npz`` by
``tools/make_reference_fixtures.py``. The model must have the size its sources give, and no
output may depend on a later token.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from baselines import deltanet

FIXTURES = np.load(Path(__file__).parent / "fixtures" / "reference_outputs.npz")
TOLERANCE = 1e-5


def test_the_delta_rule_matches_the_reference_recurrence() -> None:
    """``delta_rule`` equals fla's ``delta_rule_recurrence`` with write strengths up to 2."""
    out = deltanet.delta_rule(
        jnp.asarray(FIXTURES["delta_q"]),
        jnp.asarray(FIXTURES["delta_k"]),
        jnp.asarray(FIXTURES["delta_v"]),
        jnp.asarray(FIXTURES["delta_beta"]),
    )
    np.testing.assert_allclose(np.asarray(out), FIXTURES["delta_out"], atol=TOLERANCE)


def test_the_short_convolution_matches_a_causal_depthwise_conv1d() -> None:
    """``short_convolution`` equals ``nn.Conv1d`` with groups, padding, and the cut fla uses."""
    out = deltanet.short_convolution(
        jnp.asarray(FIXTURES["conv_x"]), jnp.asarray(FIXTURES["conv_weight"])
    )
    np.testing.assert_allclose(np.asarray(out), FIXTURES["conv_out"], atol=TOLERANCE)


def test_rms_norm_and_l2_normalization_match_pytorch() -> None:
    """``rms_norm`` and ``l2_normalize`` equal PyTorch's at the reference's epsilon of 1e-6."""
    x = jnp.asarray(FIXTURES["norm_x"])
    rms = deltanet.rms_norm(x, jnp.asarray(FIXTURES["norm_gain"]), 1e-6)
    np.testing.assert_allclose(np.asarray(rms), FIXTURES["rms_out"], atol=TOLERANCE)
    np.testing.assert_allclose(
        np.asarray(deltanet.l2_normalize(x)), FIXTURES["l2_out"], atol=TOLERANCE
    )


def test_the_model_has_its_sources_size() -> None:
    """At 6 layers of 512 over the 153-token event vocabulary, the model has 20,672,384 parameters.

    The SwiGLU width is 1,536, 2/3 of 4 x 512 rounded up to a multiple of 256, and the head is
    untied from the embedding.
    """
    config = deltanet.DeltaNetConfig(vocab=153, n_layers=6, d_model=512, n_heads=8)
    params = deltanet.init_deltanet(config, seed=0)
    assert deltanet.mlp_width(512) == 1_536
    assert deltanet.n_parameters(params) == 20_672_384
    assert params.head.shape == (512, 153)
    assert params.embedding.shape == (153, 512)


def test_outputs_never_depend_on_later_tokens() -> None:
    """Changing the tokens after a position leaves every logit up to that position unchanged."""
    config = deltanet.DeltaNetConfig(vocab=20, n_layers=2, d_model=64, n_heads=2)
    params = deltanet.init_deltanet(config, seed=1)
    ids = jax.random.randint(jax.random.PRNGKey(2), (2, 12), 0, 20)
    changed = ids.at[:, 7:].set((ids[:, 7:] + 3) % 20)
    first = deltanet.apply_deltanet(params, ids, config=config)
    second = deltanet.apply_deltanet(params, changed, config=config)
    np.testing.assert_allclose(np.asarray(first[:, :7]), np.asarray(second[:, :7]), atol=1e-6)
    assert not np.allclose(np.asarray(first[:, 7:]), np.asarray(second[:, 7:]))


def test_l2_normalization_has_a_finite_gradient_at_zero() -> None:
    """At an all-zero vector the gradient is zero, not NaN, and elsewhere the value is unchanged."""

    def total(x: jax.Array) -> jax.Array:
        return deltanet.l2_normalize(x).sum()

    grad = jax.grad(total)(jnp.zeros(4))
    assert np.isfinite(np.asarray(grad)).all()
    x = jnp.asarray([3.0, 4.0])
    np.testing.assert_allclose(np.asarray(deltanet.l2_normalize(x)), [0.6, 0.8], rtol=1e-6)


def test_the_layers_own_initialization_is_left_in_place() -> None:
    """The layer's own initialization stands, and only the MLP's down projection is rescaled.

    The output projection keeps the layer's Xavier initialization; the MLP's down
    projection is the normal draw divided by sqrt(2 * layers).
    """
    config = deltanet.DeltaNetConfig(vocab=153, n_layers=6, d_model=512, n_heads=8)
    layer = deltanet.init_deltanet(config, seed=0).layers[0]
    xavier_bound = 2.0**-2.5 * np.sqrt(6.0 / 1_024)
    largest = float(jnp.abs(layer.output).max())
    assert largest <= xavier_bound
    assert largest > xavier_bound / np.sqrt(12) * 1.5  # far above a rescaled draw's bound
    assert abs(float(jnp.std(layer.down)) - 0.02 / np.sqrt(12)) < 1e-3
