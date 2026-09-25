"""Shared baseline batching and the optimizer's fixed settings.

The comparison protocol, applied identically to every baseline:

- **Data**: the byte-level text views, with a terminator byte appended so
  free generation has a defined stopping point. Supervision is the
  answer span plus the terminator.
- **Optimization**: AdamW with betas (0.9, 0.95), weight decay 0.1 applied
  to matrices only, global-norm gradient clipping at 1.0, and linear
  warmup into cosine decay (Touvron et al., 2023; Zhang et al., 2024;
  Zhou et al., 2024).
- **Metrics**: candidate-restricted scoring ranks the gold answer's
  teacher-forced log-likelihood against distractor candidates;
  unrestricted scoring greedily generates until the terminator and
  demands an exact string match (:mod:`experiments.evaluation`). The
  test suite checks both against one-example-at-a-time references.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

if TYPE_CHECKING:
    import tasks

# The byte-level vocabulary and the generation terminator (newline). The
# batcher appends the terminator; the task views do not.
VOCAB = 128
TERMINATOR = 10

# The optimizer's fixed hyperparameters, from the recipe cited above.
# The learning rate itself is a swept axis.
ADAM_BETA1, ADAM_BETA2 = 0.9, 0.95
WEIGHT_DECAY = 0.1
GRADIENT_CLIP = 1.0

# Any model's apply function, taking parameters and [batch, time] ids to
# [batch, time, vocab] next-byte logits. Parameters are model-specific.
ApplyFn = Callable[[Any, Int[Array, "batch time"]], Float[Array, "batch time vocab"]]

# The optimizer's internal state and any model's parameter pytree, both
# opaque here, since the training code serves every architecture.
OptimizerState = Any
ModelParams = Any


class TextBatch(NamedTuple):
    """One padded batch of terminated text with answer-span supervision."""

    ids: Int[Array, "batch time"]
    targets: Int[Array, "batch time"]
    weights: Float[Array, "batch time"]


def device_array(values: np.ndarray) -> Array:
    """Copy a numpy array to the device as a JAX array."""
    return jnp.asarray(values)  # pyright: ignore[reportUnknownMemberType]


def batch_examples(examples: list[tasks.TextExample], pad_to: int) -> TextBatch:
    """Batch text examples with next-byte targets and answer-span weights.

    Each example becomes its text plus the terminator, zero-padded.
    Targets are the one-byte shift, and weights are one exactly at the
    positions predicting the answer bytes and the terminator.

    Args:
        examples: the rendered examples.
        pad_to: the static padded length. Must fit text plus terminator.

    Returns:
        The batch.

    Raises:
        ValueError: if an example exceeds the padded length.
    """
    ids = np.zeros((len(examples), pad_to), dtype=np.int32)
    targets = np.zeros((len(examples), pad_to), dtype=np.int32)
    weights = np.zeros((len(examples), pad_to), dtype=np.float32)
    for row, example in enumerate(examples):
        raw = example.text.encode("ascii") + bytes([TERMINATOR])
        if len(raw) > pad_to:
            message = f"example of {len(raw)} bytes exceeds pad_to {pad_to}"
            raise ValueError(message)
        ids[row, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        targets[row, : len(raw) - 1] = ids[row, 1 : len(raw)]
        # positions predicting the answer's first byte through the terminator
        weights[row, example.answer_start - 1 : len(raw) - 1] = 1.0
    return TextBatch(device_array(ids), device_array(targets), device_array(weights))
