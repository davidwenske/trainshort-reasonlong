"""Tests for the transformer baseline and its batching, metrics, and training.

The tests check the batches and their answer weights, both metrics on an oracle model,
the transformer's parameters, rotary positions, and causality, that a small transformer
overfits a tiny set, and that fused attention matches the fp32 reference attention.
"""

import random

import baseline_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tasks
from baselines import common, transformer
from tasks import possession


def _possession_examples(n: int, depth: int = 2) -> list[tasks.TextExample]:
    pools = possession.build_concept_pools(seed=0)
    rng = random.Random(11)
    return [
        possession.text_view(
            possession.possession_story(rng, pools.train_people, pools.train_items, depth, 4),
            pools,
        )
        for _ in range(n)
    ]


def test_batching_aligns_supervision_with_the_answer_bytes() -> None:
    """Ids round-trip and weights sit exactly on the positions that predict the answer.

    Each example's ids must decode back to its text plus the terminator,
    targets must be the next-byte shift, and the loss weights must be one
    exactly on the positions predicting the answer bytes and the terminator
    and zero everywhere else, padding included.
    """
    examples = _possession_examples(8)
    pad_to = max(len(e.text) for e in examples) + 1
    batch = common.batch_examples(examples, pad_to)

    for row, example in enumerate(examples):
        ids = np.asarray(batch.ids[row])
        text = bytes(ids[ids > 0].astype(np.uint8)).decode("ascii")
        assert text == example.text + chr(common.TERMINATOR)

        n = len(example.text)
        np.testing.assert_array_equal(
            np.asarray(batch.targets[row, :n]), np.asarray(batch.ids[row, 1 : n + 1])
        )
        weights = np.asarray(batch.weights[row])
        supervised = set(range(example.answer_start - 1, n))  # predicts answer + terminator
        for position in range(pad_to - 1):
            expected = 1.0 if position in supervised else 0.0
            assert weights[position] == expected, (row, position)


def test_metrics_are_exact_on_an_oracle_model() -> None:
    """Check that both metrics are exact on an oracle model.

    The oracle continues one scripted string. Candidate scoring ranks the scripted answer
    first among four names, and greedy generation reproduces it and stops at the terminator.
    """
    script = "bob has cat . cat ? bob" + chr(common.TERMINATOR)
    script_ids = np.frombuffer(script.encode("ascii"), dtype=np.uint8)

    def oracle_apply(params: None, ids: jnp.ndarray) -> jnp.ndarray:
        del params
        batch, time = ids.shape
        logits = np.full((batch, time, common.VOCAB), -30.0, dtype=np.float32)
        for t in range(time):
            nxt = script_ids[t + 1] if t + 1 < len(script_ids) else common.TERMINATOR
            logits[:, t, nxt] = 30.0
        return jnp.asarray(logits)

    prefix = script[: script.index("? ") + 2]
    candidates = ["bob", "sam", "eve", "kim"]
    picked = baseline_support.score_candidates(oracle_apply, None, prefix, candidates)
    assert candidates[picked] == "bob"

    generated = baseline_support.generate_answer(oracle_apply, None, prefix, max_len=8)
    assert generated == "bob"


def test_embedding_is_the_only_vocab_sized_matrix_and_blocks_have_no_bias_vectors() -> None:
    """The output head is the tied embedding, and every attention and MLP parameter is a matrix."""
    config = transformer.TransformerConfig(vocab=common.VOCAB, n_layers=2, d_model=64, n_heads=4)
    params = transformer.init_transformer(config, seed=0)

    vocab_sized = [
        leaf
        for leaf in jax.tree.leaves(params)
        if hasattr(leaf, "shape") and common.VOCAB in getattr(leaf, "shape", ())
    ]
    assert len(vocab_sized) == 1  # the embedding, tied as the head

    for layer in params.layers:
        for leaf in jax.tree.leaves((layer.attention, layer.mlp)):
            assert jnp.ndim(leaf) == 2
        assert jnp.ndim(layer.attention_gain) == 1
        assert jnp.ndim(layer.mlp_gain) == 1


def test_reference_configuration_has_about_nineteen_million_parameters() -> None:
    """The six-layer, 512-wide configuration counts between 15 and 30 million parameters."""
    reference = transformer.TransformerConfig(
        vocab=common.VOCAB, n_layers=6, d_model=512, n_heads=8
    )
    count = transformer.n_parameters(transformer.init_transformer(reference, seed=0))
    assert 15_000_000 < count < 30_000_000


def test_rotary_scores_depend_on_offset_only() -> None:
    """Shifting both positions by the same amount leaves the attention dot product unchanged."""
    head_dim = 16
    key = jax.random.PRNGKey(0)
    query = jax.random.normal(key, (head_dim,))
    keys = jax.random.normal(jax.random.PRNGKey(1), (head_dim,))
    positions_a = (jnp.asarray(5), jnp.asarray(2))
    positions_b = (jnp.asarray(105), jnp.asarray(102))
    dot_a = (
        transformer.rotate(query[None], positions_a[0][None])[0]
        @ transformer.rotate(keys[None], positions_a[1][None])[0]
    )
    dot_b = (
        transformer.rotate(query[None], positions_b[0][None])[0]
        @ transformer.rotate(keys[None], positions_b[1][None])[0]
    )
    np.testing.assert_allclose(float(dot_a), float(dot_b), atol=1e-4)


def test_transformer_is_causal() -> None:
    """Perturbing a future byte may not change any earlier logit."""
    ids = jnp.asarray(np.frombuffer(b"ab cd ef gh", dtype=np.uint8).astype(np.int32))[None]
    perturbed = ids.at[0, -1].set(122)
    config = transformer.TransformerConfig(
        vocab=common.VOCAB, n_layers=2, d_model=64, n_heads=4, attention="reference"
    )
    params = transformer.init_transformer(config, seed=0)
    base = transformer.apply_transformer(params, ids, config=config)
    early = transformer.apply_transformer(params, perturbed, config=config)
    assert base.shape == (1, ids.shape[1], common.VOCAB)
    np.testing.assert_array_equal(np.asarray(base[:, :-1]), np.asarray(early[:, :-1]))


def test_transformer_overfits_the_tiny_possession_set() -> None:
    """A small transformer memorizes the fixed story set to perfect candidate accuracy."""
    examples = _possession_examples(16)
    pools = possession.build_concept_pools(seed=0)
    pad_to = max(len(e.text) for e in examples) + 1
    batch = common.batch_examples(examples, pad_to)
    candidates = [pools.people[p] for p in pools.train_people[:4]]

    config = transformer.TransformerConfig(
        vocab=common.VOCAB, n_layers=2, d_model=128, n_heads=4, attention="reference"
    )
    params = transformer.init_transformer(config, seed=0)
    apply = transformer.bind_config(config)
    params, losses = baseline_support.train_lm(
        apply, params, iter(lambda: batch, None), n_steps=800, learning_rate=1e-3
    )
    assert all(np.isfinite(loss) for loss in losses)
    assert losses[-1] < 0.05, losses[-1]

    correct = 0
    for example in examples:
        prefix = example.text[: example.answer_start]
        answer = example.answer
        options = [answer, *[c for c in candidates if c != answer][:3]]
        picked = baseline_support.score_candidates(apply, params, prefix, options)
        correct += int(options[picked] == answer)
    assert correct == len(examples)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="the fused attention kernel needs a GPU")
def test_flash_attention_matches_the_reference_and_scales() -> None:
    """Check that fused attention matches the reference attention and runs long sequences.

    The fused bf16 kernel agrees with the fp32 reference attention within bf16 tolerance,
    stays causal, and runs the six-layer model on a batch of eight 3,327-byte sequences.
    """
    ids = jnp.asarray(np.frombuffer(b"ab cd ef gh ij kl", dtype=np.uint8).astype(np.int32))[None]
    flash_config = transformer.TransformerConfig(
        vocab=common.VOCAB, n_layers=2, d_model=64, n_heads=4
    )
    reference_config = flash_config._replace(attention="reference")
    params = transformer.init_transformer(flash_config, seed=0)
    flash = transformer.apply_transformer(params, ids, config=flash_config)
    reference = transformer.apply_transformer(params, ids, config=reference_config)
    deviation = np.abs(np.asarray(flash) - np.asarray(reference))
    assert deviation.max() < 0.1, deviation.max()
    assert deviation.mean() < 0.02, deviation.mean()

    perturbed = ids.at[0, -1].set(122)
    early = transformer.apply_transformer(params, perturbed, config=flash_config)
    np.testing.assert_array_equal(np.asarray(flash[:, :-1]), np.asarray(early[:, :-1]))

    deep = transformer.TransformerConfig(vocab=common.VOCAB, n_layers=6, d_model=512, n_heads=8)
    deep_params = transformer.init_transformer(deep, seed=0)
    long_ids = jnp.zeros((8, 3327), dtype=jnp.int32)  # pyright: ignore[reportUnknownMemberType]
    logits = transformer.apply_transformer(deep_params, long_ids, config=deep)
    assert logits.shape == (8, 3327, common.VOCAB)


def test_randomized_positions_are_each_rows_sorted_sample_of_its_own_length() -> None:
    """Each row's real tokens get a strictly increasing sample of the row's length in [0, L).

    Rows of equal length share their positions, a shorter row's sample is nested in a
    longer one's, the padded tail comes after the sample, and the spacing scales with the
    row's length as in Ruoss et al. A wider padding of the same batch leaves every row's
    positions unchanged. A different first token draws another sample, and other later
    tokens of the same length draw the same one.
    """
    rng = np.random.default_rng(0)
    lengths = (50, 50, 37, 12)
    ids = np.zeros((4, 50), dtype=np.int32)
    for row, n in enumerate(lengths):
        ids[row, :n] = rng.integers(1, 128, size=n)
    positions = np.asarray(transformer.randomized_positions(jnp.asarray(ids), 2_048, seed=0))
    assert positions.shape == (4, 50)
    for row, n in enumerate(lengths):
        real = positions[row, :n]
        assert (np.diff(real) > 0).all()
        assert real.min() >= 0
        assert real.max() < 2_048
        assert (positions[row, n:] >= real.max()).all()
        assert 0.5 * 2_048 / n < np.mean(np.diff(real)) < 2.0 * 2_048 / n
    assert (positions[0] == positions[1]).all()
    assert set(positions[3, :12].tolist()) <= set(positions[2, :37].tolist())
    wider = np.zeros((4, 200), dtype=np.int32)
    wider[:, :50] = ids
    wide = np.asarray(transformer.randomized_positions(jnp.asarray(wider), 2_048, seed=0))
    for row, n in enumerate(lengths):
        assert (wide[row, :n] == positions[row, :n]).all()
    other = ids.copy()
    other[:, 0] = other[:, 0] % 127 + 1
    assert not (
        positions == np.asarray(transformer.randomized_positions(jnp.asarray(other), 2_048, 0))
    ).all()
    later = ids.copy()
    real_later = later != 0
    real_later[:, 0] = False
    later[real_later] = later[real_later] % 127 + 1
    assert (
        positions == np.asarray(transformer.randomized_positions(jnp.asarray(later), 2_048, 0))
    ).all()


def test_randomized_position_logits_do_not_depend_on_the_padded_width() -> None:
    """A row's logits at its real positions are the same under a wider padding.

    Ruoss et al. size the sample by the sequence's length, so the padding the batch
    happens to carry must not move a row's positions.
    """
    config = transformer.TransformerConfig(
        vocab=common.VOCAB,
        n_layers=2,
        d_model=32,
        n_heads=4,
        attention="reference",
        max_position=1_024,
    )
    params = transformer.init_transformer(config, seed=0)
    rng = np.random.default_rng(1)
    ids = np.zeros((2, 24), dtype=np.int32)
    ids[0, :24] = rng.integers(1, common.VOCAB, size=24)
    ids[1, :15] = rng.integers(1, common.VOCAB, size=15)
    wider = np.zeros((2, 96), dtype=np.int32)
    wider[:, :24] = ids
    narrow = np.asarray(transformer.apply_transformer(params, jnp.asarray(ids), config=config))
    wide = np.asarray(transformer.apply_transformer(params, jnp.asarray(wider), config=config))
    np.testing.assert_allclose(narrow[0, :24], wide[0, :24], atol=1e-5)
    np.testing.assert_allclose(narrow[1, :15], wide[1, :15], atol=1e-5)


def test_the_transformer_with_randomized_positions_is_causal() -> None:
    """Changing tokens after a position leaves every logit up to that position unchanged."""
    config = transformer.TransformerConfig(
        vocab=common.VOCAB,
        n_layers=2,
        d_model=32,
        n_heads=4,
        attention="reference",
        max_position=1_024,
    )
    params = transformer.init_transformer(config, seed=0)
    ids = jax.random.randint(jax.random.PRNGKey(1), (2, 16), 1, common.VOCAB)
    changed = ids.at[:, 9:].set(ids[:, 9:] % (common.VOCAB - 1) + 1)
    first = transformer.apply_transformer(params, ids, config=config)
    second = transformer.apply_transformer(params, changed, config=config)
    np.testing.assert_allclose(np.asarray(first[:, :9]), np.asarray(second[:, :9]), atol=1e-5)
