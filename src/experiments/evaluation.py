"""Batched, on-device versions of the per-example metrics in :mod:`baselines.common`.

Each runs many examples per forward pass so a full grid evaluates quickly, with the
same semantics as the per-example metrics:

- **Candidate scoring** appends each candidate and the terminator to its prefix and
  sums the log-likelihood of those continuation tokens. The highest total wins, the
  first candidate on a tie.
- **Generation** decodes greedily, the argmax token at each step, stopping at the
  terminator or the budget.

Three things keep it fast:

- Each forward pass is one compiled program that returns, per row, only the span's
  log-likelihood and the number of leading span positions where the argmax is the
  next token. The full table of log-probabilities never leaves the device.
- Generation reuses the scoring pass. Under a causal model, the logits at a
  candidate's span positions are exactly the logits greedy decoding sees while its
  output still agrees with that candidate. So when the argmax agrees with a
  candidate's tokens for as long as the decode would run (through its terminator,
  or to the budget), the greedy output is that candidate, and no further pass is
  needed. Every other example is decoded step by step, from its prefix.
- Questions are sorted by length and grouped into passes of one padded width each,
  every question's candidates in the same pass. A pass holds as many rows as
  ``batch_size`` rows of the call's widest row would cost, so short rows share a pass
  and the memory bound the batch size was set for still holds.

Padding sits after each row and every model here is causal, so it changes no logit
that is read. The exception is randomized positions, which draw one position sample
per pass: there the draw depends on how questions are grouped, as it did before, and
any grouping gives an equally valid draw. A question's candidates always share a pass,
and so share one draw.

The test suite checks the per-example metrics on an oracle model, and checks that the
batched versions return the same choices and the same strings.
"""

import functools
from collections.abc import Callable, Sequence
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jaxtyping import Array, Bool, Float, Int

from baselines import common

# Padded widths are multiples of this, so a grid compiles a handful of shapes.
WIDTH_STEP = 256

Tokens = npt.NDArray[np.int32]
_Readout = Callable[
    [common.ModelParams, Int[Array, "batch time"], Bool[Array, "batch time"]],
    tuple[Float[Array, " batch"], Int[Array, " batch"]],
]
_NextToken = Callable[
    [common.ModelParams, Int[Array, "batch time"], Int[Array, " batch"]], Int[Array, " batch"]
]
_Argmax = Callable[[common.ModelParams, Int[Array, "batch time"]], Int[Array, "batch time"]]


@functools.cache
def _readout(apply: common.ApplyFn) -> _Readout:
    """One compiled pass: each row's span log-likelihood and its leading greedy agreement.

    Position p's logits predict token p + 1. The mask marks the scored positions. The
    agreement counts the span positions, from the first, until the argmax first
    differs from the next token.
    """

    def run(
        params: common.ModelParams, ids: Int[Array, "batch time"], mask: Bool[Array, "batch time"]
    ) -> tuple[Float[Array, " batch"], Int[Array, " batch"]]:
        logits = apply(params, ids)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        targets = jnp.roll(ids, -1, axis=1)
        picked = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
        scores = jnp.sum(jnp.where(mask, picked, 0.0), axis=1)
        agree = jnp.where(mask, logits.argmax(axis=-1) == targets, True)
        unbroken = jnp.cumprod(agree.astype(jnp.int32), axis=1) == 1
        return scores, jnp.sum(mask & unbroken, axis=1)

    return cast("_Readout", jax.jit(run))  # pyright: ignore[reportUnknownMemberType]


@functools.cache
def _next_token(apply: common.ApplyFn) -> _NextToken:
    """One compiled pass: each row's argmax token at its given position."""

    def run(
        params: common.ModelParams, ids: Int[Array, "batch time"], last: Int[Array, " batch"]
    ) -> Int[Array, " batch"]:
        logits = apply(params, ids)
        rows = jnp.arange(ids.shape[0])  # pyright: ignore[reportUnknownMemberType]
        return logits[rows, last].argmax(axis=-1).astype(jnp.int32)

    return cast("_NextToken", jax.jit(run))  # pyright: ignore[reportUnknownMemberType]


@functools.cache
def _argmax(apply: common.ApplyFn) -> _Argmax:
    """One compiled pass: the argmax token at every position."""

    def run(params: common.ModelParams, ids: Int[Array, "batch time"]) -> Int[Array, "batch time"]:
        return apply(params, ids).argmax(axis=-1)

    return cast("_Argmax", jax.jit(run))  # pyright: ignore[reportUnknownMemberType]


def argmax_tokens(
    apply: common.ApplyFn, params: common.ModelParams, ids: Int[Array, "batch time"]
) -> npt.NDArray[np.int64]:
    """The argmax token at every position, from one compiled pass."""
    return np.asarray(_argmax(apply)(params, ids))


def round_up_width(length: int) -> int:
    """A padded width: the length rounded up to a multiple of ``WIDTH_STEP``."""
    return -(-length // WIDTH_STEP) * WIDTH_STEP


def plan_passes(
    lengths: Sequence[int], sizes: Sequence[int], batch_size: int
) -> list[tuple[list[int], int, int]]:
    """Group whole groups of rows into forward passes: ``(group indices, padded width, rows)``.

    A group is one question's candidate rows, or a single row. A group's rows always
    share a pass, so under randomized positions a question's candidates share one
    position draw, as they did before. Groups go in order of length (each group's
    longest row). A pass is padded to its longest row, rounded up to ``WIDTH_STEP``, and
    holds a power of two of rows: the largest whose cost, rows times width, stays within
    ``batch_size`` rows at the call's widest width, and never fewer than its first group
    needs. Unused rows are empty, so each width compiles once.
    """
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    budget = batch_size * round_up_width(max(lengths))

    def fill(start: int, rows: int) -> int:
        end, used = start, 0
        while end < len(order) and used + sizes[order[end]] <= rows:
            used += sizes[order[end]]
            end += 1
        return end

    passes: list[tuple[list[int], int, int]] = []
    start = 0
    while start < len(order):
        rows = 1
        while rows < sizes[order[start]]:
            rows *= 2
        end = fill(start, rows)
        while end < len(order):
            bigger_end = fill(start, rows * 2)
            if rows * 2 * round_up_width(lengths[order[bigger_end - 1]]) > budget:
                break
            rows, end = rows * 2, bigger_end
        passes.append((order[start:end], round_up_width(lengths[order[end - 1]]), rows))
        start = end
    return passes


def _pack(rows: Sequence[Tokens], chosen: list[int], width: int, size: int) -> Tokens:
    ids = np.zeros((size, width), dtype=np.int32)
    for slot, index in enumerate(chosen):
        ids[slot, : len(rows[index])] = rows[index]
    return ids


def _rank(
    apply: common.ApplyFn,
    params: common.ModelParams,
    prefixes: Sequence[Tokens],
    candidates: Sequence[Sequence[Tokens]],
    terminator: int,
    max_len: int,
    batch_size: int,
) -> tuple[list[int], list[Tokens | None]]:
    """The scoring pass: best candidates, and the greedy outputs it already proves."""
    rows: list[Tokens] = []
    spans: list[tuple[int, int]] = []
    owner: list[tuple[int, int]] = []
    rows_of: list[list[int]] = []
    for example, (prefix, options) in enumerate(zip(prefixes, candidates, strict=True)):
        rows_of.append([])
        for option_index, option in enumerate(options):
            row = np.concatenate([prefix, option, [terminator]]).astype(np.int32)
            rows_of[example].append(len(rows))
            rows.append(row)
            spans.append((len(prefix) - 1, len(row) - 1))
            owner.append((example, option_index))

    readout = _readout(apply)
    scores = np.zeros(len(rows), dtype=np.float64)
    agreement = np.zeros(len(rows), dtype=np.int64)
    lengths = [
        max((len(rows[r]) for r in members), default=len(prefixes[example]) + 1)
        for example, members in enumerate(rows_of)
    ]
    for examples, width, size in plan_passes(lengths, [len(m) for m in rows_of], batch_size):
        chosen = [r for example in examples for r in rows_of[example]]
        mask = np.zeros((size, width), dtype=bool)
        for slot, index in enumerate(chosen):
            begin, end = spans[index]
            mask[slot, begin:end] = True
        pass_scores, pass_agreement = readout(
            params,
            common.device_array(_pack(rows, chosen, width, size)),
            common.device_array(mask),
        )
        scores[chosen] = np.asarray(pass_scores)[: len(chosen)]
        agreement[chosen] = np.asarray(pass_agreement)[: len(chosen)]

    best: list[int] = [0] * len(prefixes)
    best_score = [-np.inf] * len(prefixes)
    verified: list[Tokens | None] = [None] * len(prefixes)
    for row_index, (example, option_index) in enumerate(owner):
        if scores[row_index] > best_score[example]:
            best_score[example] = float(scores[row_index])
            best[example] = option_index
        option = candidates[example][option_index]
        # The decode emits the option's tokens, then stops at the terminator or the budget.
        if agreement[row_index] >= min(len(option) + 1, max_len):
            verified[example] = np.asarray(option[:max_len], dtype=np.int32)
    return best, verified


def _decode(
    apply: common.ApplyFn,
    params: common.ModelParams,
    prefixes: Sequence[Tokens],
    terminator: int,
    max_len: int,
    batch_size: int,
) -> list[Tokens]:
    """Greedy decoding, step by step, from each prefix."""
    answers: list[Tokens] = [np.zeros(0, dtype=np.int32) for _ in prefixes]
    if not prefixes:
        return answers
    step = _next_token(apply)
    lengths = [len(p) + max_len for p in prefixes]
    for chosen, width, size in plan_passes(lengths, [1] * len(prefixes), batch_size):
        buffer = _pack(prefixes, chosen, width, size)
        pointers = np.ones(size, dtype=np.int32)
        for slot, index in enumerate(chosen):
            pointers[slot] = len(prefixes[index])
        finished = np.arange(size) >= len(chosen)
        for _ in range(max_len):
            tokens = np.asarray(
                step(params, common.device_array(buffer), common.device_array(pointers - 1))
            )
            for slot in np.flatnonzero(~finished):
                if tokens[slot] == terminator:
                    finished[slot] = True
                    continue
                buffer[slot, pointers[slot]] = tokens[slot]
                pointers[slot] += 1
            if finished.all():
                break
        for slot, index in enumerate(chosen):
            answers[index] = buffer[slot, len(prefixes[index]) : pointers[slot]].copy()
    return answers


def rank_and_decode(
    apply: common.ApplyFn,
    params: common.ModelParams,
    prefixes: Sequence[Tokens],
    candidates: Sequence[Sequence[Tokens]],
    terminator: int,
    max_len: int,
    batch_size: int,
) -> tuple[list[int], list[Tokens]]:
    """Score every candidate and greedy-decode every prefix, sharing the scoring pass.

    Args:
        apply: the model's apply function.
        params: the model's parameters.
        prefixes: one token prefix per example.
        candidates: the candidate answers per example, as tokens without the terminator.
        terminator: the token that ends an answer.
        max_len: the generation budget in tokens.
        batch_size: rows per pass at the call's widest row.

    Returns:
        The index of the best candidate per example, and the greedy output per example,
        terminator excluded.
    """
    best, verified = _rank(apply, params, prefixes, candidates, terminator, max_len, batch_size)
    pending = [index for index, answer in enumerate(verified) if answer is None]
    decoded = _decode(
        apply, params, [prefixes[index] for index in pending], terminator, max_len, batch_size
    )
    answers = [answer if answer is not None else np.zeros(0, dtype=np.int32) for answer in verified]
    for index, answer in zip(pending, decoded, strict=True):
        answers[index] = answer
    return best, answers


def _encode(text: str) -> Tokens:
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(np.int32)


def _text(tokens: Tokens) -> str:
    return bytes(tokens.astype(np.uint8)).decode("ascii")


def rank_and_generate_batched(
    apply: common.ApplyFn,
    params: common.ModelParams,
    prefixes: list[str],
    candidates: list[list[str]],
    max_len: int,
    batch_size: int = 128,
) -> tuple[list[int], list[str]]:
    """Both byte-level metrics at once: the best candidate and the greedy answer per example.

    Args:
        apply: the model's apply function.
        params: the model's parameters.
        prefixes: one prefix per example.
        candidates: the candidate strings per example.
        max_len: the generation budget in bytes.
        batch_size: rows per pass at the call's widest row.

    Returns:
        The best candidate's index and the generated string (terminator excluded), per example.
    """
    best, answers = rank_and_decode(
        apply,
        params,
        [_encode(prefix) for prefix in prefixes],
        [[_encode(option) for option in options] for options in candidates],
        common.TERMINATOR,
        max_len,
        batch_size,
    )
    return best, [_text(answer) for answer in answers]
