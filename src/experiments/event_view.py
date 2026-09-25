"""The event-array view rendered for sequence baselines, one token per slot.

The byte-view transformer model reads the text view, so it must also learn
to split words, tell verbs apart, and match names. This module renders
each story's events as tokens, one each for the person, the verb, and the
item, so the event-view model trains on already-parsed input: the same
information FHM reads. The example type, batcher, and metrics are
id-level analogs of the byte-level ones in :mod:`baselines.common` and
:mod:`experiments.evaluation`, with the same span semantics.

People and items are not tokens of their own. Each story maps its people
and its items to slot tokens drawn at random, without repeats, from two
fixed pools, and the draw is fresh for every story, in training and at
evaluation. Every slot is therefore trained, and a story with held-out
names reads exactly like one with training names: the model meets no name
it cannot represent. The draws come from a stream separate from the
stories', so this view and the text view train on identical stories.

The sequence carries the story's events, people, query, and answer. One
[person][verb][item] triple per event in story order, each closed by
the event separator (as ``" . "`` closes a text event); a marker and
the tokens of the story's four people in ``story.people`` order;
the query marker and the queried item's token (as ``" ? "`` marks the
text query); then the answer person token as the supervised
single-token span, with the terminator appended by the batcher exactly
as the byte batcher appends its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import tasks.possession
from baselines import common
from experiments import evaluation

if TYPE_CHECKING:
    import random

# The id-token vocabulary. Zero is the pad the batcher writes, mirroring
# the byte batcher's zero padding. The terminator is this vocabulary's
# analog of common.TERMINATOR and ends every supervised span.
ANSWER_TERMINATOR = 1
EVENT_SEPARATOR = 2
STORY_PEOPLE_MARKER = 3
QUERY_MARKER = 4
_N_SPECIAL_TOKENS = 5

# The full verb inventory in declaration order, so token ids are stable:
# the eight write verbs, then the four observe verbs.
VERBS = tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
_VERB_TOKEN_OF = {verb: _N_SPECIAL_TOKENS + index for index, verb in enumerate(VERBS)}

# The slot pools. A story has its four people and at most 101
# items (the 100-item cells), so both pools leave room to spare.
N_PERSON_SLOTS = 8
N_ITEM_SLOTS = 128

VERB_BASE = _N_SPECIAL_TOKENS
PERSON_BASE = VERB_BASE + len(VERBS)
ITEM_BASE = PERSON_BASE + N_PERSON_SLOTS
EVENT_VOCAB = ITEM_BASE + N_ITEM_SLOTS

# The offset from a stream's seed to the seed of the stream its slot draws
# come from. Far above every story and cell seed, and apart from the
# inserted decoys' offset in tasks.possession.
SLOT_SEED_OFFSET = 2_000_000

# One event costs its triple plus the separator that closes it.
TOKENS_PER_EVENT = 4

# The generation budget: the one-token answer plus the terminator.
ANSWER_BUDGET = 2


def person_token(slot: int) -> int:
    """The token of one person slot."""
    return PERSON_BASE + slot


def item_token(slot: int) -> int:
    """The token of one item slot."""
    return ITEM_BASE + slot


class Slots(NamedTuple):
    """One story's draw of slots: each of its people and items mapped to a slot."""

    person: dict[int, int]
    item: dict[int, int]


def draw_slots(story: tasks.possession.PossessionStory, rng: random.Random) -> Slots:
    """Map a story's people and items to slots drawn at random without repeats.

    Args:
        story: the story whose people and items are mapped.
        rng: the stream the slots are drawn from.

    Returns:
        The story's slots.

    Raises:
        ValueError: if the story has more people or items than its pool has slots.
    """
    people = sorted({*story.people, *(event.person for event in story.events)})
    items = sorted({event.item for event in story.events})
    if len(people) > N_PERSON_SLOTS or len(items) > N_ITEM_SLOTS:
        message = f"a story of {len(people)} people and {len(items)} items exceeds the pools"
        raise ValueError(message)
    person_slots = rng.sample(range(N_PERSON_SLOTS), len(people))
    item_slots = rng.sample(range(N_ITEM_SLOTS), len(items))
    return Slots(
        dict(zip(people, person_slots, strict=True)), dict(zip(items, item_slots, strict=True))
    )


class IdExample(NamedTuple):
    """The event view as an id sequence with its supervised span.

    The id-level mirror of :class:`tasks.TextExample`. ``ids`` holds the
    prefix followed by the single answer token, ``answer_start`` indexes
    that token, and ``answer`` repeats it for exact-match scoring.
    """

    ids: tuple[int, ...]
    answer_start: int
    answer: int


def id_view(story: tasks.possession.PossessionStory, slots: Slots) -> IdExample:
    """Render a possession story as the token-per-slot event sequence.

    Args:
        story: the story to render.
        slots: the story's draw of slots, from :func:`draw_slots`.

    Returns:
        The rendered example with its answer span.
    """
    ids: list[int] = []
    for event in story.events:
        ids.append(person_token(slots.person[event.person]))
        ids.append(_VERB_TOKEN_OF[event.verb])
        ids.append(item_token(slots.item[event.item]))
        ids.append(EVENT_SEPARATOR)
    ids.append(STORY_PEOPLE_MARKER)
    ids.extend(person_token(slots.person[person]) for person in story.people)
    ids.append(QUERY_MARKER)
    ids.append(item_token(slots.item[story.query_item]))
    answer_start = len(ids)
    answer = person_token(slots.person[story.answer_person])
    ids.append(answer)
    return IdExample(tuple(ids), answer_start, answer)


def tokens_for(depth: int, n_distract: int) -> int:
    """The id budget a story of this shape can never exceed.

    The id-level mirror of :func:`tasks.possession.max_events_for`. Every event's
    four tokens, the block of the story's people, the query block, and the answer.

    Args:
        depth: the story's transfer rounds.
        n_distract: the story's non-focal item count.

    Returns:
        The token budget, terminator excluded.
    """
    events = tasks.possession.max_events_for(depth, n_distract)
    story_people_block = 1 + tasks.possession.STORY_PEOPLE
    query_block = 2
    answer = 1
    return events * TOKENS_PER_EVENT + story_people_block + query_block + answer


def batch_id_examples(examples: list[IdExample], pad_to: int) -> common.TextBatch:
    """Batch id examples with next-token targets and answer-span weights.

    The id-level mirror of :func:`baselines.common.batch_examples`, with
    identical span semantics. Each example becomes its ids plus the
    terminator, zero-padded; targets are the one-token shift; weights
    are one exactly at the positions predicting the answer token and
    the terminator.

    Args:
        examples: the rendered examples.
        pad_to: the static padded length. Must fit ids plus terminator.

    Returns:
        The batch.

    Raises:
        ValueError: if an example exceeds the padded length.
    """
    ids = np.zeros((len(examples), pad_to), dtype=np.int32)
    targets = np.zeros((len(examples), pad_to), dtype=np.int32)
    weights = np.zeros((len(examples), pad_to), dtype=np.float32)
    for row, example in enumerate(examples):
        raw = np.asarray([*example.ids, ANSWER_TERMINATOR], dtype=np.int32)
        if len(raw) > pad_to:
            message = f"example of {len(raw)} tokens exceeds pad_to {pad_to}"
            raise ValueError(message)
        ids[row, : len(raw)] = raw
        targets[row, : len(raw) - 1] = raw[1:]
        weights[row, example.answer_start - 1 : len(raw) - 1] = 1.0
    return common.TextBatch(
        common.device_array(ids), common.device_array(targets), common.device_array(weights)
    )


def rank_and_generate_batched(
    apply: common.ApplyFn,
    params: common.ModelParams,
    prefixes: list[list[int]],
    candidates: list[list[int]],
    batch_size: int,
) -> tuple[list[int], list[list[int]]]:
    """Both id-level metrics at once: the best candidate token and the greedy answer.

    The id-level mirror of :func:`experiments.evaluation.rank_and_generate_batched`,
    span for span: each candidate token is appended to its prefix with the
    terminator and its continuation positions are scored; the decode is
    token-by-token argmax to the terminator or :data:`ANSWER_BUDGET`.

    Args:
        apply: the model's apply function.
        params: the model's parameters.
        prefixes: one id prefix per example.
        candidates: the candidate answer tokens per example.
        batch_size: rows per pass at the call's widest row.

    Returns:
        The best candidate's index and the generated tokens (terminator excluded),
        per example.
    """
    best, answers = evaluation.rank_and_decode(
        apply,
        params,
        [np.asarray(prefix, dtype=np.int32) for prefix in prefixes],
        [[np.asarray([option], dtype=np.int32) for option in options] for options in candidates],
        ANSWER_TERMINATOR,
        ANSWER_BUDGET,
        batch_size,
    )
    return best, [[int(token) for token in answer] for answer in answers]
