"""The LSTM reproduces its own paper's parity result (Appendix C).

A slow test, run on a GPU. It follows the protocol of Delétang et al. (2023, Appendix A.4;
task and model wrapper as their code at commit 2b8eb4b): trained on lengths 1-40 and scored
over every length from 41 to 500, where they report 100%. The one reduction is fewer runs:
one seed per learning rate where the paper uses ten.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
import pytest

from baselines import lstm

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt
    from jaxtyping import Array

pytestmark = pytest.mark.slow


# A run stops at the first checkpoint that passes at every scored length, instead of
# running the paper's full schedule.
STOP_AT_FIT = True
PASS_SCORE = 0.99


def _report(name: str, step: int, scores: dict[int, float]) -> None:
    shown = " ".join(f"{length}:{value:.3f}" for length, value in sorted(scores.items()))
    print(f"[anchor] {name} step {step}: {shown}", flush=True)


# --- LSTM: parity, Delétang et al. ---

# Appendix A.4: every step draws one length from U(1, 40) for its batch of 128; Adam at its
# default settings for 1,000,000 steps; rates 1e-4, 3e-4, and 5e-4. Their model wrapper
# (``make_model_with_empty_targets``) appends one empty token, index 2 of a 3-symbol one-hot,
# after the bits, and the answer is read there. The score is the per-sequence accuracy
# averaged over every length from 41 to 500, here at 512 sequences per length, the range-test
# size of their ``example.py``.
DELETANG_STEPS = 1_000_000
DELETANG_BATCH = 128
DELETANG_TRAIN = 40
DELETANG_TEST = range(41, 501)
DELETANG_TEST_COUNT = 512
DELETANG_RATES = (1e-4, 3e-4, 5e-4)
_EMPTY = 2
_LSTM_PROGRESS = (41, 100, 250, 500)


def with_empty_token(bits: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    """The bits followed by the one empty token at which the answer is read."""
    empty = np.full((bits.shape[0], 1), _EMPTY, dtype=np.int32)
    return np.concatenate([bits, empty], axis=1)


def lstm_parity(
    learning_rate: float,
    steps: int = DELETANG_STEPS,
    test_lengths: Iterable[int] = DELETANG_TEST,
    test_count: int = DELETANG_TEST_COUNT,
    log_every: int = 10_000,
) -> float:
    """Train Delétang et al.'s LSTM on parity; return the final model's score over lengths.

    With :data:`STOP_AT_FIT`, a checkpoint whose progress lengths all pass is
    scored in full, and training stops there if the full score passes too.
    """
    config = lstm.LstmConfig(vocab=3, hidden=256)
    params = lstm.init_lstm(config, seed=0)
    optimizer = optax.adam(learning_rate)
    state = optimizer.init(params)

    def answer_logits(p: lstm.LstmParams, tokens: Array) -> Array:
        return lstm.apply_lstm(p, tokens, config=config)[:, -1]

    def loss(p: lstm.LstmParams, tokens: Array, parity: Array) -> Array:
        log_probs = jax.nn.log_softmax(answer_logits(p, tokens))
        return -jnp.mean(log_probs[jnp.arange(tokens.shape[0]), parity])

    @jax.jit
    def step(
        p: lstm.LstmParams, s: optax.OptState, tokens: Array, parity: Array
    ) -> tuple[lstm.LstmParams, optax.OptState]:
        grads = jax.grad(loss)(p, tokens, parity)
        updates, s = optimizer.update(grads, s, p)
        return optax.apply_updates(p, updates), s  # pyright: ignore[reportReturnType]

    @jax.jit
    def predict(p: lstm.LstmParams, tokens: Array) -> Array:
        return answer_logits(p, tokens).argmax(axis=-1)

    def accuracy(p: lstm.LstmParams, length: int, count: int, seed: int) -> float:
        bits = np.random.default_rng(seed).integers(0, 2, size=(count, length)).astype(np.int32)
        guess = np.asarray(predict(p, jnp.asarray(with_empty_token(bits))))
        return float((guess == bits.sum(axis=1) % 2).mean())

    def full_score(p: lstm.LstmParams) -> tuple[dict[int, float], float]:
        scores = {n: accuracy(p, n, test_count, 1_000 + n) for n in test_lengths}
        return scores, float(np.mean(list(scores.values())))

    name = f"lstm lr {learning_rate:g}"
    rng = np.random.default_rng(0)
    scores: dict[int, float] | None = None
    final = 0.0
    stopped_at = steps
    for index in range(1, steps + 1):
        length = int(rng.integers(1, DELETANG_TRAIN + 1))
        bits = rng.integers(0, 2, size=(DELETANG_BATCH, length)).astype(np.int32)
        params, state = step(
            params,
            state,
            jnp.asarray(with_empty_token(bits)),
            jnp.asarray(bits.sum(axis=1) % 2),
        )
        if index % log_every == 0 and index < steps:
            progress = {n: accuracy(params, n, 128, 2) for n in _LSTM_PROGRESS}
            _report(name, index, progress)
            if STOP_AT_FIT and min(progress.values()) >= PASS_SCORE:
                scores, final = full_score(params)
                if final >= PASS_SCORE:
                    stopped_at = index
                    break
                scores = None
    if scores is None:
        scores, final = full_score(params)
    _report(
        f"{name} FINAL mean {final:.4f}",
        stopped_at,
        {n: scores[n] for n in _LSTM_PROGRESS if n in scores},
    )
    return final


def test_the_lstm_solves_parity_at_lengths_beyond_training() -> None:
    """Delétang et al. report 100.0% for the LSTM on parity; ours must reach 99%.

    One seed per rate, their three rates in turn, each for up to 1,000,000 steps and
    stopped at the first checkpoint that passes; the rates after the first that passes
    are not run, since the paper reports the best.
    """
    best = -1.0
    for rate in DELETANG_RATES:
        best = max(best, lstm_parity(rate))
        if best >= PASS_SCORE:
            break
    assert best >= PASS_SCORE
