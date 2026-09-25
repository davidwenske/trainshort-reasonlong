"""Reference pieces the baseline tests check the code against.

A plain training loop for the tiny models the tests train, and the two metrics computed
one example at a time: the candidate ranked by teacher-forced log-likelihood and the
greedy answer. The batched evaluation that scores the reported runs is checked against
them. None of them is used outside the tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]

from baselines import common

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from jaxtyping import Array, Float


def train_lm(
    apply: common.ApplyFn,
    params: common.ModelParams,
    batches: Iterator[common.TextBatch],
    n_steps: int,
    learning_rate: float,
) -> tuple[common.ModelParams, list[float]]:
    """Train a language model on answer-span cross-entropy.

    The optimizer is the cited fixed recipe. Only the learning rate and
    step budget vary per run. Weight decay applies to matrices only.

    Args:
        apply: the model's apply function.
        params: the model's initial parameters.
        batches: an iterator yielding training batches.
        n_steps: the number of optimizer steps.
        learning_rate: the peak learning rate.

    Returns:
        The trained parameters and the per-step loss history.
    """
    warmup = max(1, min(100, n_steps // 10))
    schedule = optax.warmup_cosine_decay_schedule(0.0, learning_rate, warmup, n_steps)

    def decay_mask(tree: common.ModelParams) -> common.ModelParams:
        return jax.tree.map(lambda leaf: jnp.ndim(leaf) >= 2, tree)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType, reportUnknownLambdaType]

    optimizer = optax.chain(
        optax.clip_by_global_norm(common.GRADIENT_CLIP),
        optax.adamw(
            schedule,
            b1=common.ADAM_BETA1,
            b2=common.ADAM_BETA2,
            weight_decay=common.WEIGHT_DECAY,
            mask=decay_mask,
        ),
    )
    opt_state: common.OptimizerState = optimizer.init(params)

    def loss_fn(p: common.ModelParams, batch: common.TextBatch) -> Float[Array, ""]:
        logits = apply(p, batch.ids)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        picked = jnp.take_along_axis(log_probs, batch.targets[..., None], axis=-1)[..., 0]
        total = (batch.weights * -picked).sum()
        return total / batch.weights.sum().clip(min=1.0)

    def step(
        p: common.ModelParams, state: common.OptimizerState, batch: common.TextBatch
    ) -> tuple[common.ModelParams, common.OptimizerState, Float[Array, ""]]:
        loss, grads = jax.value_and_grad(loss_fn)(p, batch)  # pyright: ignore[reportUnknownMemberType]
        updates, new_state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), new_state, loss

    compiled = cast(
        "Callable[[Any, Any, common.TextBatch], tuple[Any, Any, Float[Array, '']]]",
        jax.jit(step),  # pyright: ignore[reportUnknownMemberType]
    )
    losses: list[float] = []
    for _ in range(n_steps):
        params, opt_state, loss = compiled(params, opt_state, next(batches))
        losses.append(float(loss))
    return params, losses


def _encode(text: str) -> Array:
    """Ascii bytes of a string as a device array."""
    return common.device_array(np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(np.int32))


def score_candidates(
    apply: common.ApplyFn, params: common.ModelParams, prefix: str, candidates: list[str]
) -> int:
    """Rank candidate answers by teacher-forced log-likelihood.

    Each candidate is appended to the prefix with the terminator, and its
    continuation bytes, the candidate plus the terminator, are scored under
    the model. The total log-likelihood decides. This is the
    candidate-restricted metric, matching FHM's restricted readout.

    Args:
        apply: the model's apply function.
        params: the model's parameters.
        prefix: the story and query text up to the answer.
        candidates: the candidate answer strings.

    Returns:
        The index of the best-scoring candidate.
    """
    scores: list[float] = []
    for candidate in candidates:
        ids = _encode(prefix + candidate + chr(common.TERMINATOR))
        logits = apply(params, ids[None])[0]
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        start = len(prefix) - 1
        positions = jnp.arange(start, ids.shape[0] - 1)  # pyright: ignore[reportUnknownMemberType]
        picked = log_probs[positions, ids[positions + 1]]
        scores.append(float(picked.sum()))
    return int(np.argmax(np.asarray(scores)))


def generate_answer(
    apply: common.ApplyFn, params: common.ModelParams, prefix: str, max_len: int
) -> str:
    """Generate an answer greedily until the terminator.

    This is the unrestricted metric. There is no candidate list, bytes are
    decoded greedily, and the string is scored downstream by exact match,
    matching FHM's unrestricted readout.

    Args:
        apply: the model's apply function.
        params: the model's parameters.
        prefix: the story and query text up to the answer.
        max_len: the generation budget in bytes.

    Returns:
        The generated string, terminator excluded.
    """
    ids = _encode(prefix)
    out: list[str] = []
    for _ in range(max_len):
        logits = apply(params, ids[None])[0, -1]
        nxt = int(logits.argmax())
        if nxt == common.TERMINATOR:
            break
        out.append(chr(nxt))
        ids = jnp.concatenate([ids, common.device_array(np.asarray([nxt], dtype=np.int32))])
    return "".join(out)
