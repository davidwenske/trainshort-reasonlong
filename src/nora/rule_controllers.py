"""NoRA's rule controllers and their training (Section 2.5, Appendix C.1).

For each then-part, one two-option controller (Section 2.3) reads an if-part's
key and keeps or leaves the rule that pairs the if-part with the then-part. The
controllers train on the answers alone. For a question, a relation holds between
its two concepts when the story states it, and otherwise with the noisy-or, over
the if-parts that hold for the pair, of each rule's probability of being kept.
The loss is the cross-entropy of every relation against the question's answer.
Which if-parts hold is exact and is listed before training (`nora.questions`);
only the keep probabilities are soft.

- The key is Equation 6 (Appendix B.3): the facts of the if-part, raised to the
  powers 1, 4 and 16, bound with a code for the kind of then-part. It is 8,192
  bins wide.
- A relation outside an answer is weighted by the number of training questions,
  so one answer against a rule outweighs any support it can have.
- A rule is considered in a round when at least ten of the round's questions
  match its if-part and name its then-part, and its then-part is not a fact of
  its own if-part.
- Every rule starts at keep probability 1/K, where K is the number of if-parts
  the round lists.
- Each step takes the gradient of every story, with Adam at 5e-3, for 3,000
  steps a round.
- Each round applies the rules kept so far to the stories, lists the considered
  rules, trains, and keeps. The rounds stop when one keeps what the round before
  kept, or after eight. The controllers are carried from round to round. A rule
  kept in the round before answers for itself: each question that lists its
  if-part and whose answer names its then-part pulls it toward keep, and each
  whose answer does not name it charges it. A newly considered rule is pulled
  only by an answer the stories do not already hold.
- A rule that one round keeps and the next round does not is dropped, and is not
  considered in any later round.
- The loss and its gradient are computed from the difference of a rule's two
  logits in double precision, since single precision cannot hold one minus a
  probability close to one.

Only the relations a story states are constants in the answer. A relation a
kept rule derives is recomputed from that rule's keep probability every round,
so a kept rule that derives a relation outside an answer can be pushed out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
import scipy.sparse

import fhm
import nora.codes
import nora.if_parts
import nora.keys
import nora.questions
import nora.stories
from nora.rules import RuleFact

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from jax import Array

    from nora.keys import Key
    from nora.rules import Rule
    from nora.stories import Story

# The key's width and its facts' powers (Appendix B.3).
KEY_BINS = 8192
FACT_POWERS = (1, 4, 16)

# The controller's two options.
KEEP, LEAVE = 0, 1

# The controllers' learning rate and their steps per round (Appendix C.1).
LEARNING_RATE = 5e-3
STEPS_PER_ROUND = 3000

# A rule is considered when at least this many of a round's questions match its
# if-part and name its then-part (Appendix C.1).
QUESTION_THRESHOLD = 10

# The most rounds the controllers train for (Appendix C.1).
MAX_ROUNDS = 8

# The floor under a named relation's presence inside the logarithm.
EPS = 1e-6

# If-parts scored per compiled call. A story's if-parts are scored in chunks of
# this size, so its memory does not grow with the story; the result is the same.
KEY_CHUNK = 4096

# Then-parts per call of the round's loss on the accelerator, so the listings gathered
# for one call stay within its memory. The result does not depend on it.
PART_GROUP = 12

SHAPES = (nora.keys.BINARY, nora.keys.REFLEXIVE)

type Controllers = dict[str, fhm.ControllerParams]
type ThenParts = dict[str, tuple[str, ...]]


def then_parts(stories: Sequence[Story]) -> ThenParts:
    """The relations the training answers name, for pairs of two concepts and of one."""
    found: dict[str, set[str]] = {shape: set() for shape in SHAPES}
    for story in stories:
        for subject, target, gold in story.pairs:
            found[SHAPES[int(subject == target)]].update(gold)
    return {shape: tuple(sorted(relations)) for shape, relations in found.items()}


def then_part_of(relation: str, shape: str) -> RuleFact:
    """The then-part a relation makes for a shape, over the placeholders X and Y."""
    concepts = (
        (nora.if_parts.X, nora.if_parts.X)
        if shape == nora.keys.REFLEXIVE
        else (nora.if_parts.X, nora.if_parts.Y)
    )
    return RuleFact(relation, concepts)


class StoryBlock(NamedTuple):
    """One story's questions of one shape, ready for training.

    Attributes:
        key_ids: the distinct if-parts listed for the questions, as ids into the round's keys.
        membership: questions by if-parts, 1 where the if-part is listed for the question.
        gold: questions by then-parts, whether the answer names the relation.
        stated: questions by then-parts, whether the story states the relation between the pair.
        held: questions by then-parts, whether the closed story holds the relation between
            the pair, stated or derived by the rules kept so far; None is read as ``stated``.
    """

    key_ids: np.ndarray
    membership: scipy.sparse.csr_matrix
    gold: np.ndarray
    stated: np.ndarray
    held: np.ndarray | None = None


class Round(NamedTuple):
    """A round's considered rules: its if-parts, their facts, and each story's questions.

    Attributes:
        keys: the distinct if-parts, each with its shape.
        facts: the distinct facts the if-parts are made of.
        slots: per key, the indices of its facts in ``facts`` plus one, zero where it has fewer than
            three.
        shape_index: per key, 0 for a pair of two concepts and 1 for a pair of one.
        blocks: per story, its questions by shape.
    """

    keys: list[Key]
    facts: list[RuleFact]
    slots: np.ndarray
    shape_index: np.ndarray
    blocks: list[dict[str, StoryBlock]]


def _stated(story: Story) -> dict[tuple[int, int], set[str]]:
    between: dict[tuple[int, int], set[str]] = {}
    for relation, concepts in story.facts:
        if len(concepts) == 2 and isinstance(concepts[0], int) and isinstance(concepts[1], int):
            between.setdefault((concepts[0], concepts[1]), set()).add(relation)
    return between


def prepare_round(
    stories: Sequence[Story],
    rules: Sequence[Rule],
    vocabulary: ThenParts,
) -> Round:
    """Close the stories under the rules, list every question's if-parts, and index them.

    Args:
        stories: the training stories.
        rules: the rules kept so far.
        vocabulary: the then-parts of each shape, from :func:`then_parts`.

    Returns:
        The round.
    """
    key_id: dict[Key, int] = {}
    fact_id: dict[RuleFact, int] = {}
    blocks: list[dict[str, StoryBlock]] = []
    column = {
        shape: {name: at for at, name in enumerate(names)} for shape, names in vocabulary.items()
    }
    listed = nora.questions.iter_questions(stories, rules)
    for story, questions in zip(stories, listed, strict=True):
        stated = _stated(story)
        by_shape: dict[str, list[tuple[np.ndarray, frozenset[str], set[str], frozenset[str]]]] = {}
        for question in questions:
            ids = np.fromiter(
                (key_id.setdefault(key, len(key_id)) for key in question.rule_keys()),
                dtype=np.int64,
                count=len(question.if_parts),
            )
            by_shape.setdefault(question.shape, []).append(
                (
                    ids,
                    question.gold,
                    stated.get((question.subject, question.target), set()),
                    question.held,
                )
            )
        story_blocks: dict[str, StoryBlock] = {}
        for shape, rows in by_shape.items():
            n_parts = len(vocabulary[shape])
            sizes = [len(ids) for ids, _, _, _ in rows]
            joined = (
                np.concatenate([ids for ids, _, _, _ in rows]) if rows else np.zeros(0, np.int64)
            )
            unique, inverse = np.unique(joined, return_inverse=True)
            membership = scipy.sparse.csr_matrix(
                (
                    np.ones(len(joined), dtype=np.float64),
                    (np.repeat(np.arange(len(rows)), sizes), inverse),
                ),
                shape=(len(rows), len(unique)),
            )
            gold = np.zeros((len(rows), n_parts), dtype=bool)
            told = np.zeros((len(rows), n_parts), dtype=bool)
            held = np.zeros((len(rows), n_parts), dtype=bool)
            for row, (_, answer, said, closed) in enumerate(rows):
                gold[row, [column[shape][name] for name in answer]] = True
                told[row, [column[shape][name] for name in said if name in column[shape]]] = True
                held[row, [column[shape][name] for name in closed if name in column[shape]]] = True
            story_blocks[shape] = StoryBlock(
                unique.astype(np.int64), membership, gold, told, held | told
            )
        blocks.append(story_blocks)
    keys = list(key_id)
    for if_part, _ in keys:
        for fact in if_part:
            fact_id.setdefault(fact, len(fact_id))
    slots = np.zeros((len(keys), len(FACT_POWERS)), dtype=np.int32)
    for row, (if_part, _) in enumerate(keys):
        for position, fact in enumerate(if_part):
            slots[row, position] = fact_id[fact] + 1
    shape_index = np.fromiter(
        (SHAPES.index(shape) for _, shape in keys), dtype=np.int32, count=len(keys)
    )
    return Round(keys, list(fact_id), slots, shape_index, blocks)


def support_counts(round_: Round, vocabulary: ThenParts) -> dict[str, np.ndarray]:
    """For every rule of the round, how many questions match its if-part and name its then-part.

    A question counts for each if-part listed for its pair with every relation its
    answer names, whether or not the story states the relation.

    Returns:
        Per shape, then-parts by the round's if-parts (zero where an if-part has
        the other shape).
    """
    counts = {
        shape: np.zeros((len(vocabulary[shape]), len(round_.keys)), dtype=np.int32)
        for shape in SHAPES
    }
    for blocks in round_.blocks:
        for shape, block in blocks.items():
            filed = np.asarray(block.membership.T @ block.gold.astype(np.float64))
            counts[shape][:, block.key_ids] += filed.astype(np.int32).T
    return counts


def own_fact_rules(round_: Round, vocabulary: ThenParts) -> dict[str, np.ndarray]:
    """The rules whose then-part repeats a fact of their own if-part.

    Such a rule derives nothing and is not considered (Appendix C.1). Once a round
    lists stories with the kept rules applied, an
    if-part can hold a derived fact, and the rule that repeats it would explain
    that fact's own answer in the loss.

    Returns:
        Per shape, then-parts by the round's if-parts, True where the then-part is
        one of the if-part's facts.
    """
    column = {
        shape: {
            then_part_of(relation, shape): part for part, relation in enumerate(vocabulary[shape])
        }
        for shape in SHAPES
    }
    own = {
        shape: np.zeros((len(vocabulary[shape]), len(round_.keys)), dtype=bool) for shape in SHAPES
    }
    for at, (if_part, shape) in enumerate(round_.keys):
        for fact in if_part:
            part = column[shape].get(fact)
            if part is not None:
                own[shape][part, at] = True
    return own


def considered_rules(round_: Round, vocabulary: ThenParts, threshold: int) -> dict[str, np.ndarray]:
    """The round's considered rules (Appendix C.1).

    A rule is considered when at least ``threshold`` of the round's questions support it
    (:func:`support_counts`) and its then-part is not a fact of its own if-part
    (:func:`own_fact_rules`). At a threshold of 0 every other listed rule is considered.

    Returns:
        Per shape, then-parts by the round's if-parts.
    """
    counts = support_counts(round_, vocabulary)
    own = own_fact_rules(round_, vocabulary)
    return {
        shape: (counts[shape] >= threshold) & ~own[shape] & (round_.shape_index == index)[None, :]
        for index, shape in enumerate(SHAPES)
    }


class KeyTables(NamedTuple):
    """The codes a round's keys are bound from.

    Attributes:
        powers: for each of the three places of a fact in an if-part, every fact's code
            raised to that place's power, with an all-ones first row for a missing fact.
        shapes: the code of each then-part kind.
    """

    powers: tuple[Array, ...]
    shapes: Array


def key_tables(
    facts: Sequence[RuleFact], bins: int = KEY_BINS, seed: int = 0, kinds: Sequence[str] = SHAPES
) -> KeyTables:
    """Draw the facts' codes from the codebook and raise them to the key's powers.

    The codebook draws each code by name, so a fact has the same code in every round.
    ``kinds`` names the kind codes a key may be bound with, in the order a key's
    ``shape_index`` counts them: the rule's then-part kinds unless a caller gives others.
    """
    codes = nora.codes.Codes(n_bins=bins, seed=seed, backend="numpy")
    ones = np.ones((1, bins), dtype=np.complex64)
    drawn = np.asarray(codes.fact_codes(list(facts))) if facts else ones[:0]
    table = np.concatenate([ones, drawn], axis=0).astype(np.complex64)
    return KeyTables(
        powers=tuple(fhm.device_array(table**power) for power in FACT_POWERS),
        shapes=fhm.device_array(
            np.asarray(codes.named_rows(nora.codes.THEN_PART_KIND, list(kinds))).astype(
                np.complex64
            )
        ),
    )


def key_signatures(tables: KeyTables, slots: Array, shape_index: Array) -> Array:
    """Equation 6 with the facts at powers 1, 4, 16: each key's code, ``[n_keys, bins]``."""
    code = tables.shapes[shape_index]
    for position, table in enumerate(tables.powers):
        code = code * table[slots[:, position]]
    return code


def _zeros(shape: tuple[int, ...]) -> Array:
    """Single-precision zeros on the device."""
    return fhm.device_array(np.zeros(shape, dtype=np.float32))


def _zero_gradient(controllers: Controllers) -> Controllers:
    """A gradient of zeros for every controller."""
    return {
        shape: fhm.ControllerParams(_zeros(p.weight.shape), _zeros(p.bias.shape))
        for shape, p in controllers.items()
    }


def init_controllers(vocabulary: ThenParts, bins: int = KEY_BINS, seed: int = 0) -> Controllers:
    """One two-option controller per then-part, each at its own seed (Section 2.3)."""
    controllers: Controllers = {}
    for index, shape in enumerate(SHAPES):
        drawn = [
            fhm.init_controller(n_options=2, n_bins=bins, seed=seed + 1000 * (index + 1) + part)
            for part in range(len(vocabulary[shape]))
        ]
        controllers[shape] = fhm.ControllerParams(
            weight=jnp.stack([p.weight for p in drawn]) if drawn else _zeros((0, 2, 2 * bins)),
            bias=jnp.stack([p.bias for p in drawn]) if drawn else _zeros((0, 2)),
        )
    return controllers


def _log_probabilities(
    stacked: fhm.ControllerParams, tables: KeyTables, slots: Array, shape_index: Array
) -> Array:
    """Each then-part's log-probabilities of keep and leave for a chunk of keys."""
    signatures = key_signatures(tables, slots, shape_index)

    def one(weight: Array, bias: Array) -> Array:
        return fhm.option_log_probabilities(fhm.ControllerParams(weight, bias), signatures)

    return jax.vmap(one)(stacked.weight, stacked.bias)


# A compiled function from the controllers, the key tables, and a chunk of keys to their scores.
type _Scorer = Callable[[fhm.ControllerParams, KeyTables, Array, Array], Array]

_chunk_log_probabilities: _Scorer = jax.jit(_log_probabilities)  # pyright: ignore[reportUnknownMemberType]


def _pullback(
    stacked: fhm.ControllerParams,
    tables: KeyTables,
    slots: Array,
    shape_index: Array,
    cotangent: Array,
) -> fhm.ControllerParams:
    """The controllers' gradient of a chunk, from the loss's gradient in each logit difference.

    The difference is the keep logit minus the leave logit, read as the difference of the
    two log-probabilities. Its slope in the logits is one and minus one, so the pullback
    is exact in single precision at any keep probability. Through the leave log-probability
    alone the leave row needs one minus the leave probability, which single precision loses
    once the keep probability is small.
    """

    def difference(params: fhm.ControllerParams) -> Array:
        scores = _log_probabilities(params, tables, slots, shape_index)
        return scores[..., KEEP] - scores[..., LEAVE]

    pull = cast(
        "Callable[[Array], tuple[fhm.ControllerParams]]",
        jax.vjp(difference, stacked)[1],  # pyright: ignore[reportUnknownMemberType]
    )
    return pull(cotangent)[0]


_chunk_pullback: Callable[
    [fhm.ControllerParams, KeyTables, Array, Array, Array], fhm.ControllerParams
] = jax.jit(_pullback)  # pyright: ignore[reportUnknownMemberType]


def _padded(values: np.ndarray, start: int) -> np.ndarray:
    chunk = values[start : start + KEY_CHUNK]
    if len(chunk) == KEY_CHUNK:
        return chunk
    pad = np.zeros((KEY_CHUNK - len(chunk), *values.shape[1:]), dtype=values.dtype)
    return np.concatenate([chunk, pad], axis=0)


def log_probabilities(
    stacked: fhm.ControllerParams, tables: KeyTables, round_: Round, key_ids: np.ndarray
) -> np.ndarray:
    """Each then-part's log-probabilities of keep and leave for the keys, ``[parts, keys, 2]``."""
    slots = round_.slots[key_ids]
    shape_index = round_.shape_index[key_ids]
    found = [
        np.asarray(
            _chunk_log_probabilities(
                stacked,
                tables,
                fhm.device_array(_padded(slots, start)),
                fhm.device_array(_padded(shape_index, start)),
            )
        )
        for start in range(0, len(key_ids), KEY_CHUNK)
    ]
    n_parts = stacked.weight.shape[0]
    if not found:
        return np.zeros((n_parts, 0, 2), dtype=np.float32)
    return np.concatenate(found, axis=1)[:, : len(key_ids)]


def answer_loss(
    log_leave: np.ndarray,
    block: StoryBlock,
    against_weight: float = 1.0,
    allowed: np.ndarray | None = None,
    kept_before: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """The cross-entropy of one story's answers, and its gradient in the leave log-probabilities.

    A relation's log-probability of being absent between a question's pair is the sum
    of the leave log-probabilities of the if-parts listed for the pair, so its
    presence is their noisy-or. A relation the answer names costs minus the log of
    its presence (floored at ``EPS``); any other costs minus the log of its absence.
    A relation the story states between the pair is present whatever is kept and
    costs nothing.

    Args:
        log_leave: then-parts by if-parts, each rule's log-probability of being left.
        block: the story's questions.
        against_weight: what multiplies the cost of a relation the answer does not
            name. At 1 the loss is the plain cross-entropy.
        allowed: then-parts by if-parts, which rules are considered. A rule that is
            not one explains no answer and is charged for none; every rule is a
            considered rule when this is None.
        kept_before: then-parts by if-parts, the considered rules kept in the round before.
            When given, each rule kept before answers for itself: it costs minus the log
            of its keep probability once for every question that lists its if-part and
            whose answer names its then-part where the closed story holds it
            (``block.held``). The other considered rules are pulled only by the named
            relations the closed story does not hold. Every considered rule is still
            charged for a relation the answer does not name.

    Returns:
        The loss, and its gradient with the shape of ``log_leave``.
    """
    if allowed is not None:
        log_leave = np.where(allowed, log_leave, 0.0)
    log_absent = np.asarray(block.membership @ log_leave.T.astype(np.float64))
    free = ~block.stated
    other = ~block.gold & free
    derived = (
        block.held & free
        if kept_before is not None and block.held is not None
        else np.zeros(block.gold.shape, dtype=bool)
    )
    named = block.gold & free & ~derived
    present = -np.expm1(log_absent)
    floored = np.maximum(present, EPS)
    loss = -float(np.log(floored)[named].sum()) - against_weight * float(log_absent[other].sum())
    slope = (
        np.where(named & (present > EPS), np.exp(log_absent) / floored, 0.0)
        - against_weight * other
    )
    gradient = np.asarray(block.membership.T @ slope).T
    if kept_before is not None and derived.any():
        support = np.where(
            kept_before,
            np.asarray(block.membership.T @ (block.gold & derived).astype(np.float64)).T,
            0.0,
        )
        held_up = support > 0
        leave = np.where(held_up, log_leave, -1.0)
        keep = -np.expm1(leave)
        loss -= float((support * np.log(keep))[held_up].sum())
        gradient += np.where(held_up, support * np.exp(leave) / keep, 0.0)
    if allowed is not None:
        gradient = np.where(allowed, gradient, 0.0)
    return loss, gradient


def story_gradient(
    controllers: Controllers,
    tables: KeyTables,
    round_: Round,
    blocks: dict[str, StoryBlock],
    against_weight: float = 1.0,
    allowed: dict[str, np.ndarray] | None = None,
    kept_before: dict[str, np.ndarray] | None = None,
) -> tuple[float, Controllers]:
    """One story's loss and its gradient in every controller.

    The if-parts are scored in chunks, the loss and its gradient in each rule's logit
    difference are computed from the scores in double precision, and the gradient is
    pulled back through each chunk. The result is the gradient of the whole story's loss.
    `allowed` gives, per shape, which rules are considered (then-parts by the
    round's if-parts); every rule is one when it is None.
    """
    loss = 0.0
    gradient = _zero_gradient(controllers)
    for shape, block in blocks.items():
        stacked = controllers[shape]
        scores = log_probabilities(stacked, tables, round_, block.key_ids).astype(np.float64)
        difference = scores[..., KEEP] - scores[..., LEAVE]
        # A rule's leave log-probability is minus the softplus of its logit difference, and
        # its slope in the difference is minus the keep probability; both in double precision.
        log_leave = -np.logaddexp(0.0, difference)
        value, slope = answer_loss(
            log_leave,
            block,
            against_weight,
            None if allowed is None else allowed[shape][:, block.key_ids],
            None if kept_before is None else kept_before[shape][:, block.key_ids],
        )
        loss += value
        slope = slope * -np.exp(-np.logaddexp(0.0, -difference))
        slots = round_.slots[block.key_ids]
        shape_index = round_.shape_index[block.key_ids]
        total = gradient[shape]
        for start in range(0, len(block.key_ids), KEY_CHUNK):
            pulled = _chunk_pullback(
                stacked,
                tables,
                fhm.device_array(_padded(slots, start)),
                fhm.device_array(_padded(shape_index, start)),
                fhm.device_array(_padded(slope.T.astype(np.float32), start).T),
            )
            total = fhm.ControllerParams(total.weight + pulled.weight, total.bias + pulled.bias)
        gradient[shape] = total
    return loss, gradient


def chosen_items(
    controllers: Controllers,
    tables: KeyTables,
    round_: Round,
    vocabulary: ThenParts,
    allowed: dict[str, np.ndarray] | None = None,
) -> list[tuple[Key, RuleFact]]:
    """The rules whose keep option is the controllers' more probable one.

    A rule whose then-part is a fact of its own if-part is left out
    (`nora.stories._trivial`), and with `allowed` so is every rule that is not a
    considered rule. Nothing else is filtered: this is the controllers' choice.
    """
    chosen: list[tuple[Key, RuleFact]] = []
    for index, shape in enumerate(SHAPES):
        key_ids = np.nonzero(round_.shape_index == index)[0]
        if allowed is not None:
            key_ids = key_ids[allowed[shape][:, key_ids].any(axis=0)]
        if not len(key_ids) or not len(vocabulary[shape]):
            continue
        then_parts = [then_part_of(relation, shape) for relation in vocabulary[shape]]
        for start in range(0, len(key_ids), KEY_CHUNK):
            ids = key_ids[start : start + KEY_CHUNK]
            scores = log_probabilities(controllers[shape], tables, round_, ids)
            keep = scores[..., KEEP] > scores[..., LEAVE]
            if allowed is not None:
                keep &= allowed[shape][:, ids]
            parts, rows = np.nonzero(keep)
            for part, row in zip(parts.tolist(), rows.tolist(), strict=True):
                key = round_.keys[int(ids[row])]
                if then_parts[part] not in key[0]:
                    chosen.append((key, then_parts[part]))
    return chosen


def newly_dropped(
    items: Sequence[tuple[Key, RuleFact]],
    chosen: Sequence[tuple[Key, RuleFact]],
    round_: Round,
    vocabulary: ThenParts,
    kept_before: dict[str, np.ndarray],
) -> set[tuple[Key, RuleFact]]:
    """The rules kept in the round before that the controllers do not choose in this one.

    Only a rule that is considered in this round counts (``kept_before`` marks those):
    one that is no longer listed, or no longer at the threshold, was not decided. A rule
    the controllers still choose but the read drops as redundant is not dropped.
    """
    place = {key: at for at, key in enumerate(round_.keys)}
    column = {
        shape: {relation: part for part, relation in enumerate(vocabulary[shape])}
        for shape in SHAPES
    }
    still = set(chosen)
    dropped: set[tuple[Key, RuleFact]] = set()
    for key, then_part in items:
        at = place.get(key)
        part = column[key[1]].get(then_part.relation)
        if at is None or part is None or not kept_before[key[1]][part, at]:
            continue
        if (key, then_part) not in still:
            dropped.add((key, then_part))
    return dropped


def without_dropped(
    allowed: dict[str, np.ndarray],
    round_: Round,
    vocabulary: ThenParts,
    dropped: Iterable[tuple[Key, RuleFact]],
) -> dict[str, np.ndarray]:
    """The considered rules less the dropped rules: a dropped rule is not considered again."""
    place = {key: at for at, key in enumerate(round_.keys)}
    column = {
        shape: {relation: part for part, relation in enumerate(vocabulary[shape])}
        for shape in SHAPES
    }
    left = {shape: mask.copy() for shape, mask in allowed.items()}
    for key, then_part in dropped:
        at = place.get(key)
        part = column[key[1]].get(then_part.relation)
        if at is not None and part is not None:
            left[key[1]][part, at] = False
    return left


def without_redundant(chosen: Sequence[tuple[Key, RuleFact]]) -> list[tuple[Key, RuleFact]]:
    """The rules taken shortest first, each unless a rule taken before it makes it redundant.

    A rule is redundant when a taken rule with the same then-part has an if-part
    made of some, not all, of its facts. Such a rule derives nothing the taken
    rule does not.
    """
    kept: list[tuple[Key, RuleFact]] = []
    taken: set[tuple[frozenset[RuleFact], str, RuleFact]] = set()
    for (if_part, shape), then_part in sorted(
        chosen, key=lambda item: (len(item[0][0]), repr(item))
    ):
        facts = list(if_part)
        parts = {
            frozenset(facts[at] for at in range(len(facts)) if mask >> at & 1)
            for mask in range(1, (1 << len(facts)) - 1)
        }
        if any((part, shape, then_part) in taken for part in parts):
            continue
        kept.append(((if_part, shape), then_part))
        taken.add((frozenset(if_part), shape, then_part))
    return kept


def whole_round(
    round_: Round, allowed: dict[str, np.ndarray] | None = None
) -> dict[str, StoryBlock]:
    """The round's questions as one block per shape, for a step that sees every story.

    The block holds the if-parts with at least one considered rule, or every listed
    if-part when ``allowed`` is None. A rule that is not considered has no part in
    the loss, so the block's loss and gradient are the sums of the stories'.
    """
    blocks: dict[str, StoryBlock] = {}
    for index, shape in enumerate(SHAPES):
        held = round_.shape_index == index
        if allowed is not None:
            held &= allowed[shape].any(axis=0)
        keys = np.flatnonzero(held)
        place = np.full(len(round_.keys), -1, dtype=np.int64)
        place[keys] = np.arange(len(keys))
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        golds: list[np.ndarray] = []
        stateds: list[np.ndarray] = []
        helds: list[np.ndarray] = []
        offset = 0
        for story in round_.blocks:
            block = story.get(shape)
            if block is None:
                continue
            listed = block.membership.tocoo()
            columns = place[block.key_ids][listed.col]
            rows.append(listed.row[columns >= 0] + offset)
            cols.append(columns[columns >= 0])
            golds.append(block.gold)
            stateds.append(block.stated)
            helds.append(block.stated if block.held is None else block.held)
            offset += block.membership.shape[0]
        if not offset:
            continue
        row, col = np.concatenate(rows), np.concatenate(cols)
        blocks[shape] = StoryBlock(
            keys.astype(np.int64),
            scipy.sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(offset, len(keys))),
            np.concatenate(golds, axis=0),
            np.concatenate(stateds, axis=0),
            np.concatenate(helds, axis=0),
        )
    return blocks


def rules_kept_before(
    round_: Round,
    vocabulary: ThenParts,
    items: Sequence[tuple[Key, RuleFact]],
    allowed: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """The rules kept in the round before, among this round's considered rules.

    Returns:
        Per shape, then-parts by the round's if-parts.
    """
    place = {key: at for at, key in enumerate(round_.keys)}
    column = {
        shape: {relation: part for part, relation in enumerate(vocabulary[shape])}
        for shape in SHAPES
    }
    mask = {shape: np.zeros(allowed[shape].shape, dtype=bool) for shape in SHAPES}
    for key, then_part in items:
        at = place.get(key)
        part = column[key[1]].get(then_part.relation)
        if at is not None and part is not None:
            mask[key[1]][part, at] = True
    return {shape: mask[shape] & allowed[shape] for shape in SHAPES}


def start_controllers(
    vocabulary: ThenParts, n_if_parts: int, bins: int = KEY_BINS, seed: int = 0
) -> Controllers:
    """One controller per then-part, every rule starting at keep probability 1/``n_if_parts``.

    The paper's controllers as drawn (:func:`init_controllers`), each with its keep
    bias moved by the log-odds of the start.
    """
    start = 1.0 / max(n_if_parts, 2)
    shift = np.zeros(2, dtype=np.float32)
    shift[KEEP] = np.log(start / (1.0 - start))
    return {
        shape: fhm.ControllerParams(drawn.weight, drawn.bias + fhm.device_array(shift))
        for shape, drawn in init_controllers(vocabulary, bins, seed).items()
    }


class DeviceBlock(NamedTuple):
    """A round's block of one shape, laid out on the accelerator.

    Attributes:
        n_keys: the block's if-parts.
        slots: per if-part, its facts' places (`Round.slots`), padded to whole chunks.
        shape_index: per if-part, its shape's index, padded likewise.
        rows: per listing, the question, in question order.
        cols: per listing, the if-part's place in the block.
        named: questions by then-parts, the relations any considered rule may explain
            (named, and not held by the closed story once rules are kept before).
        other: questions by then-parts, the relations the answer does not name.
        considered: then-parts by if-parts, the considered rules.
        support: then-parts by if-parts, for each rule kept in the round before, the
            questions that list its if-part and whose answer names its then-part
            where the closed story holds it; zero for every other rule.
    """

    n_keys: int
    slots: Array
    shape_index: Array
    rows: Array
    cols: Array
    named: Array
    other: Array
    considered: Array
    support: Array


def device_block(
    block: StoryBlock, round_: Round, considered: np.ndarray, kept_before: np.ndarray | None = None
) -> DeviceBlock:
    """Lay a block out for :func:`round_gradient`, as :func:`answer_loss` reads it."""
    listed = block.membership.tocoo()
    order = np.argsort(listed.row, kind="stable")
    free = ~block.stated
    derived = (
        block.held & free
        if kept_before is not None and block.held is not None
        else np.zeros(block.gold.shape, dtype=bool)
    )
    support = (
        np.zeros(considered.shape)
        if kept_before is None
        else np.where(
            kept_before & considered,
            np.asarray(block.membership.T @ (block.gold & derived).astype(np.float64)).T,
            0.0,
        )
    )
    padded = -len(block.key_ids) % KEY_CHUNK
    slots = np.pad(round_.slots[block.key_ids], ((0, padded), (0, 0)))
    shape_index = np.pad(round_.shape_index[block.key_ids], (0, padded))
    return DeviceBlock(
        n_keys=len(block.key_ids),
        slots=fhm.device_array(slots),
        shape_index=fhm.device_array(shape_index),
        rows=fhm.device_array(listed.row[order].astype(np.int32)),
        cols=fhm.device_array(listed.col[order].astype(np.int32)),
        named=fhm.device_array(block.gold & free & ~derived),
        other=fhm.device_array(~block.gold & free),
        considered=fhm.device_array(considered),
        support=fhm.device_array(support.astype(np.float32)),
    )


def _difference(
    stacked: fhm.ControllerParams, tables: KeyTables, slots: Array, shape_index: Array
) -> Array:
    """Every then-part's logit difference, keep minus leave, for a chunk of keys."""
    scores = _log_probabilities(stacked, tables, slots, shape_index)
    return scores[..., KEEP] - scores[..., LEAVE]


_chunk_difference: _Scorer = jax.jit(_difference)  # pyright: ignore[reportUnknownMemberType]


def _group_loss(
    difference: Array,
    considered: Array,
    support: Array,
    rows: Array,
    cols: Array,
    named: Array,
    other: Array,
    against_weight: Array,
) -> Array:
    """The answers' loss of a group of then-parts, from the rules' logit differences.

    :func:`answer_loss` on the accelerator. A rule's leave log-probability is minus
    the softplus of its logit difference, which single precision holds at any keep
    weight; a relation's log-probability of being absent between a question's pair
    is the sum over the if-parts listed for the pair.
    """
    leave = -jax.nn.softplus(difference)
    log_absent = jax.ops.segment_sum(
        jnp.where(considered, leave, 0.0).T[cols],
        rows,
        num_segments=named.shape[0],
        indices_are_sorted=True,
    )
    explained = jnp.where(named, jnp.log(jnp.maximum(-jnp.expm1(log_absent), EPS)), 0.0)
    held_up = support * jax.nn.softplus(
        -difference
    )  # minus the log of a keep probability, per supporting answer
    charged = jnp.where(other, log_absent, 0.0)
    return -jnp.sum(explained) + jnp.sum(held_up) - against_weight * jnp.sum(charged)


_group_loss_and_slope: Callable[
    [Array, Array, Array, Array, Array, Array, Array, Array], tuple[Array, Array]
] = jax.jit(jax.value_and_grad(_group_loss))  # pyright: ignore[reportUnknownMemberType]


def round_gradient(
    controllers: Controllers,
    tables: KeyTables,
    blocks: dict[str, DeviceBlock],
    against_weight: float = 1.0,
) -> tuple[float, Controllers]:
    """The whole round's loss and its gradient in every controller, on the accelerator.

    The loss and gradient of :func:`story_gradient` on the round's blocks
    (:func:`whole_round`), with the sums over the listings taken on the accelerator
    in place of the host. The if-parts are scored in chunks, the loss and its slope
    in each rule's logit difference are computed a group of then-parts at a time,
    and the slope is pulled back through each chunk.
    """
    loss = _zeros(())
    gradient = _zero_gradient(controllers)
    weight = fhm.device_array(np.asarray(against_weight, dtype=np.float32))
    for shape, block in blocks.items():
        stacked = controllers[shape]
        starts = range(0, block.slots.shape[0], KEY_CHUNK)
        difference = jnp.concatenate(
            [
                _chunk_difference(
                    stacked,
                    tables,
                    block.slots[at : at + KEY_CHUNK],
                    block.shape_index[at : at + KEY_CHUNK],
                )
                for at in starts
            ],
            axis=1,
        )[:, : block.n_keys]
        slopes: list[Array] = []
        for first in range(0, stacked.weight.shape[0], PART_GROUP):
            group = slice(first, first + PART_GROUP)
            value, slope = _group_loss_and_slope(
                difference[group],
                block.considered[group],
                block.support[group],
                block.rows,
                block.cols,
                block.named[:, group],
                block.other[:, group],
                weight,
            )
            loss += value
            slopes.append(slope)
        padding = _zeros((stacked.weight.shape[0], block.slots.shape[0] - block.n_keys))
        slope = jnp.concatenate([jnp.concatenate(slopes, axis=0), padding], axis=1)
        total = gradient[shape]
        for at in starts:
            pulled = _chunk_pullback(
                stacked,
                tables,
                block.slots[at : at + KEY_CHUNK],
                block.shape_index[at : at + KEY_CHUNK],
                slope[:, at : at + KEY_CHUNK],
            )
            total = fhm.ControllerParams(total.weight + pulled.weight, total.bias + pulled.bias)
        gradient[shape] = total
    return float(loss), gradient


class RoundReport(NamedTuple):
    """What one round did."""

    number: int
    if_parts: int
    considered: int
    kept: int
    added: int
    dropped: int
    positives: int
    violations: int
    loss_first: float
    loss_last: float
    dropped_so_far: int = 0


class RoundState(NamedTuple):
    """A finished round's list and controllers, for a caller that reports on it."""

    round_: Round
    tables: KeyTables
    allowed: dict[str, np.ndarray]
    controllers: Controllers
    vocabulary: ThenParts
    kept_before: dict[str, np.ndarray]


def learn_rules(
    stories: Sequence[Story],
    seed: int = 0,
    bins: int = KEY_BINS,
    steps: int = STEPS_PER_ROUND,
    max_rounds: int = MAX_ROUNDS,
    on_round: Callable[[RoundReport, tuple[Rule, ...], RoundState], None] | None = None,
    on_progress: Callable[[int, int, float], None] | None = None,
    progress_every: int = 500,
    against_weight: float | None = None,
    threshold: int = QUESTION_THRESHOLD,
    on_device: bool = True,
) -> tuple[tuple[Rule, ...], list[RoundReport], Controllers]:
    """Train the rule controllers round by round and return the rules they keep.

    Each round closes the stories under the rules kept so far, lists the if-parts,
    takes as considered rules the rules at the question threshold whose then-part is not a fact
    of their own if-part (:func:`considered_rules`), trains the controllers with
    every story in each step, and keeps the rules whose keep option is the more
    probable. The controllers start the first round at keep probability 1/K and are
    carried into each later round. From the second round on, a rule kept before
    answers for itself and stays unless an answer contradicts it, a newly considered rule
    is pulled only by an answer the closure does not hold, and every considered rule is
    charged where the answer does not name its then-part (:func:`answer_loss`). A
    rule kept in one round and not chosen in the next is dropped, and a dropped rule
    is not considered in any later round. The rounds stop when one keeps what the
    round before kept.

    Args:
        stories: the training stories.
        seed: the seed for the controllers and the key codes.
        bins: the key's width.
        steps: optimizer steps per round, each over every story.
        max_rounds: the round limit.
        on_round: called with each round's report, the rules it keeps, and its state.
        on_progress: called every ``progress_every`` steps with the round, the step,
            and the loss.
        progress_every: steps between progress calls.
        against_weight: the loss's weight on a relation an answer does not name
            (see :func:`answer_loss`); the number of training questions when None.
        threshold: the question threshold. A rule is considered in a round when at least
            this many of the round's questions support it (:func:`considered_rules`).
        on_device: whether the round's loss is summed on the accelerator
            (:func:`round_gradient`) or on the host (:func:`story_gradient`).

    Returns:
        The kept rules, the rounds' reports, and the last round's controllers.
    """
    vocabulary = then_parts(stories)
    weight = (
        float(sum(len(story.pairs) for story in stories))
        if against_weight is None
        else against_weight
    )
    optimizer = optax.adam(LEARNING_RATE)
    controllers: Controllers = {}
    state = None
    items: list[tuple[Key, RuleFact]] = []
    rules: tuple[Rule, ...] = ()
    reports: list[RoundReport] = []
    dropped: set[tuple[Key, RuleFact]] = set()
    for number in range(max_rounds):
        round_ = prepare_round(stories, rules, vocabulary)
        tables = key_tables(round_.facts, bins, seed)
        allowed = without_dropped(
            considered_rules(round_, vocabulary, threshold), round_, vocabulary, dropped
        )
        kept_before = rules_kept_before(round_, vocabulary, items, allowed)
        blocks = whole_round(round_, allowed)
        if not controllers:
            controllers = start_controllers(vocabulary, len(round_.keys), bins, seed)
        if state is None:
            state = optimizer.init(controllers)
        placed = (
            {
                shape: device_block(
                    block,
                    round_,
                    allowed[shape][:, block.key_ids],
                    kept_before[shape][:, block.key_ids],
                )
                for shape, block in blocks.items()
            }
            if on_device
            else None
        )
        losses: list[float] = []
        for step in range(1, steps + 1):
            if placed is not None:
                loss, gradient = round_gradient(controllers, tables, placed, weight)
            else:
                loss, gradient = story_gradient(
                    controllers, tables, round_, blocks, weight, allowed, kept_before
                )
            updates, state = optimizer.update(gradient, state, controllers)
            controllers = optax.apply_updates(controllers, updates)  # pyright: ignore[reportAssignmentType]
            losses.append(loss)
            if on_progress is not None and step % progress_every == 0:
                on_progress(number, step, loss)
        del placed
        chosen = chosen_items(controllers, tables, round_, vocabulary, allowed)
        dropped |= newly_dropped(items, chosen, round_, vocabulary, kept_before)
        found = without_redundant(chosen)
        before, after = set(items), set(found)
        new_rules = tuple(
            nora.if_parts.to_rule(then_part, if_part) for (if_part, _), then_part in found
        )
        fit = nora.stories.fit(stories, new_rules)
        report = RoundReport(
            number=number,
            if_parts=len(round_.keys),
            considered=sum(int(mask.sum()) for mask in allowed.values()),
            kept=len(found),
            added=len(after - before),
            dropped=len(before - after),
            positives=fit.positives,
            violations=fit.violations,
            loss_first=losses[0] if losses else 0.0,
            loss_last=losses[-1] if losses else 0.0,
            dropped_so_far=len(dropped),
        )
        reports.append(report)
        if on_round is not None:
            on_round(
                report,
                new_rules,
                RoundState(round_, tables, allowed, controllers, vocabulary, kept_before),
            )
        if after == before:
            break
        items, rules = found, new_rules
    return rules, reports, controllers
