"""The possession task: stories, both views, oracles, and the evaluation grids.

Every task is generated as an abstract story, the ground truth.
Each story is rendered into two views. The event view is the padded
integer arrays FHM reads from, while the text view is the byte-level
text the sequence baselines read. A test-suite oracle parses the text
view back and must recover the answer, so the test suite pins the two
views to identical ground truth.

A possession story introduces every item by a possession verb. Transfer
events reassign one focal item repeatedly and, at most once, one other
item. Decoy events name items with observation verbs spoken by
non-holders, so the last person to mention an item need not be its
holder. The evaluation grids use held-out people and
items, and a twin grid reuses the training ones. Every evaluation
question asks about the focal item, after a decoy inserted past its last
transfer, so each question needs both the chain's depth and the rule
that observations don't change the holder.

This module is numpy and stdlib only. It imports neither jax nor the
model, so the same generators feed every architecture under comparison.
All randomness flows through explicit seeds.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

from tasks import TextExample

if TYPE_CHECKING:
    from collections.abc import Iterator

# The verb vocabulary. Write verbs reassign possession. Introduction
# verbs, a subset of the write verbs, open every item's history, so an
# item's first mention always carries its holder. Transfer verbs move
# the focal item and, at most once, one other item. Observation verbs
# are the decoy channel and do not change state.
INTRO_VERBS = ("has", "holds", "owns", "keeps")
TRANSFER_VERBS = ("gives", "hands", "passes", "lends")
WRITE_VERBS = INTRO_VERBS + TRANSFER_VERBS
OBSERVE_VERBS = ("sees", "wants", "eyes", "likes")


# Every story draws four candidate holders. Each depth round emits a
# decoy with this probability, and one extra distractor transfer lands
# with this probability.
STORY_PEOPLE = 4

# The offset from a cell's seed to the seed of the stream its inserted
# decoys draw from (ask_about_focal_item). Far above every cell seed, so the
# two streams never share a seed.
DECOY_SEED_OFFSET = 1_000_000
DECOY_PROBABILITY = 0.6
EXTRA_TRANSFER_PROBABILITY = 0.5

# A round's decoy follows the round's transfer with this probability, and is
# then about the item that just moved. Without such decoys nothing would
# mention the focal item after its last transfer, and "the last person
# mentioned with the item" would always be right for it in training: a
# shortcut a model could fit on, which the evaluation grid then defeats at
# every depth. With trailing decoys in training, the only rule consistent
# with the data is the last transfer's holder.
DECOY_AFTER_PROBABILITY = 0.5

# Concept universes and their train/held split sizes.
N_PEOPLE, N_TRAIN_PEOPLE = 12, 8
N_ITEMS, N_TRAIN_ITEMS = 340, 200

# Concept names are random lowercase words in this length range. Every
# word in the task (names and verbs) fits the padded span.
NAME_MIN_LEN, NAME_MAX_LEN = 3, 6
WORD_SPAN = 8

# The training regime draws chain depths and distractor counts from these
# ranges and names the focal item outright with this probability,
# otherwise a uniform story item.
TRAIN_DEPTH_RANGE = (1, 2)
TRAIN_DISTRACT_RANGE = (2, 5)
TRAIN_FOCUS_QUERY_PROB = 0.5


class ConceptPools(NamedTuple):
    """The name universes, and the index pools of their train/held splits.

    The people and the items form two disjoint universes.
    """

    people: tuple[str, ...]
    items: tuple[str, ...]
    train_people: tuple[int, ...]
    held_people: tuple[int, ...]
    train_items: tuple[int, ...]
    held_items: tuple[int, ...]


class PossessionEvent(NamedTuple):
    """A verb spoken about a person and an item."""

    verb: str
    person: int
    item: int


class PossessionStory(NamedTuple):
    """The ground truth of one story: its events, its four people, its query, and its answer."""

    events: tuple[PossessionEvent, ...]
    people: tuple[int, ...]
    query_item: int
    answer_person: int


class EventArrays(NamedTuple):
    """A story's event view, the padded arrays FHM reads from."""

    verbs: npt.NDArray[np.int32]
    persons: npt.NDArray[np.int32]
    items: npt.NDArray[np.int32]
    mask: npt.NDArray[np.float32]
    people: npt.NDArray[np.int32]
    query_item: npt.NDArray[np.int32]
    answer_index: npt.NDArray[np.int32]


class EvalCell(NamedTuple):
    """One cell of an evaluation grid, naming its story shape, size, and private seed."""

    name: str
    depth: int
    n_distract: int
    n_stories: int
    seed: int


# The possession evaluation grid of Figure 2. It crosses every depth with
# every story size, and each cell takes a private seed.
POSSESSION_GRID_CELLS = tuple(
    EvalCell(
        name=f"d{depth}-i{items}",
        depth=depth,
        n_distract=items - 1,
        n_stories=300,
        seed=1400 + index,
    )
    for index, (depth, items) in enumerate(
        (d, i) for d in (2, 5, 10, 20, 40) for i in (5, 20, 60, 100)
    )
)

# The train-concept twin of the grid above. It keeps the same geometry,
# draws fresh private seeds, and draws its stories from the training
# pools. The twin separates depth generalization from concept binding.
POSSESSION_GRID_CELLS_TRAIN_CONCEPTS = tuple(
    EvalCell(
        name=f"{cell.name}-train",
        depth=cell.depth,
        n_distract=cell.n_distract,
        n_stories=cell.n_stories,
        seed=1500 + index,
    )
    for index, cell in enumerate(POSSESSION_GRID_CELLS)
)


def build_concept_pools(seed: int) -> ConceptPools:
    """Build the deterministic concept universe and its train/held split.

    Names are unique random lowercase words, disjoint from the verb
    vocabulary so every word in a rendered story is unambiguous. The
    split is by index. The first blocks of people and items train, and
    the rest are held out for evaluation.

    Args:
        seed: the universe's seed. The pools are a pure function of it.

    Returns:
        The pools, with people and items indexed globally.
    """
    rng = random.Random(seed)
    taken: set[str] = set(WRITE_VERBS + OBSERVE_VERBS)
    names: list[str] = []
    while len(names) < N_PEOPLE + N_ITEMS:
        length = rng.randint(NAME_MIN_LEN, NAME_MAX_LEN)
        name = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length))
        if name not in taken:
            taken.add(name)
            names.append(name)
    return ConceptPools(
        people=tuple(names[:N_PEOPLE]),
        items=tuple(names[N_PEOPLE:]),
        train_people=tuple(range(N_TRAIN_PEOPLE)),
        held_people=tuple(range(N_TRAIN_PEOPLE, N_PEOPLE)),
        train_items=tuple(range(N_TRAIN_ITEMS)),
        held_items=tuple(range(N_TRAIN_ITEMS, N_ITEMS)),
    )


def possession_story(
    rng: random.Random,
    people: tuple[int, ...],
    items: tuple[int, ...],
    depth: int,
    n_distract: int,
    focus_query_prob: float = 0.0,
) -> PossessionStory:
    """Generate one possession story.

    The story's four people, its candidate holders, and its items are sampled.
    Every item is introduced by a possession verb. Each depth round
    transfers the focal item to a new holder and, with probability
    :data:`DECOY_PROBABILITY`, emits a decoy: an observation verb spoken by
    a non-holder. With probability :data:`DECOY_AFTER_PROBABILITY` the decoy
    follows the transfer and is about the item that just moved; otherwise
    it precedes the transfer and is about a uniform story item. One extra
    distractor transfer may follow. The query names the focal item with
    probability ``focus_query_prob``, otherwise a uniform story item. The
    answer is that item's final holder.

    Args:
        rng: the story's random stream.
        people: the person index pool to draw the story's people from.
        items: the item index pool to draw story items from.
        depth: the number of transfer rounds. At least one runs.
        n_distract: the number of non-focal story items.
        focus_query_prob: the probability the query names the focal item
            outright, otherwise a uniform story item.

    Returns:
        The story's ground truth.
    """
    story_people = tuple(rng.sample(list(people), STORY_PEOPLE))
    story_items = rng.sample(list(items), n_distract + 1)
    focus = story_items[0]
    events: list[PossessionEvent] = []
    truth: dict[int, int] = {}
    for item in story_items:
        holder = rng.choice(story_people)
        events.append(PossessionEvent(rng.choice(INTRO_VERBS), holder, item))
        truth[item] = holder
    for _ in range(max(depth, 1)):
        decoy = rng.random() < DECOY_PROBABILITY
        after = decoy and rng.random() < DECOY_AFTER_PROBABILITY
        if decoy and not after:
            item = rng.choice(story_items)
            observers = [p for p in story_people if p != truth[item]] or list(story_people)
            events.append(PossessionEvent(rng.choice(OBSERVE_VERBS), rng.choice(observers), item))
        new_holder = rng.choice([p for p in story_people if p != truth[focus]])
        events.append(PossessionEvent(rng.choice(TRANSFER_VERBS), new_holder, focus))
        truth[focus] = new_holder
        if after:
            observers = [p for p in story_people if p != new_holder]
            events.append(PossessionEvent(rng.choice(OBSERVE_VERBS), rng.choice(observers), focus))
    if n_distract and rng.random() < EXTRA_TRANSFER_PROBABILITY:
        item = rng.choice(story_items[1:])
        new_holder = rng.choice([p for p in story_people if p != truth[item]])
        events.append(PossessionEvent(rng.choice(TRANSFER_VERBS), new_holder, item))
        truth[item] = new_holder
    query = focus if rng.random() < focus_query_prob else rng.choice(story_items)
    return PossessionStory(tuple(events), story_people, query, truth[query])


def max_events_for(depth: int, n_distract: int) -> int:
    """The padded event budget a story of this shape can never exceed.

    Introductions, one decoy and one transfer per round, the one optional
    distractor transfer, and the decoy an evaluation story gains after the
    focal item's last transfer (:func:`ask_about_focal_item`).

    Args:
        depth: the story's transfer rounds.
        n_distract: the story's non-focal item count.

    Returns:
        The event budget.
    """
    return (n_distract + 1) + 2 * max(depth, 1) + 1 + 1


def encode_word(word: str, span: int) -> npt.NDArray[np.int32]:
    """Encode a word as zero-padded ascii bytes.

    The event view encodes verbs with it, and the content store encodes
    concept names with it. The bytes are the word's ascii characters, so a
    verb reaching FHM and the same verb in the text view start from
    identical bytes.

    Args:
        word: the ascii word to encode.
        span: the padded length. The word must fit within it.

    Returns:
        The word's bytes, zero-padded to ``span``.
    """
    encoded = np.zeros(span, dtype=np.int32)
    raw = word.encode("ascii")
    encoded[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return encoded


def event_view(story: PossessionStory, max_events: int, span: int = WORD_SPAN) -> EventArrays:
    """Render a story as the padded event arrays FHM reads from.

    Verbs stay byte-level words (the model builds its own signatures from
    them). Persons and items are global codebook indices. The answer is
    the answer's index among the story's people, which the restricted readout is scored against.

    Args:
        story: the story to render.
        max_events: the static event budget to pad to.
        span: the padded word length.

    Returns:
        The event arrays.

    Raises:
        ValueError: if the story exceeds the event budget.
    """
    n_events = len(story.events)
    if n_events > max_events:
        message = f"story has {n_events} events but the budget is {max_events}"
        raise ValueError(message)
    verbs = np.zeros((max_events, span), dtype=np.int32)
    persons = np.zeros(max_events, dtype=np.int32)
    items = np.zeros(max_events, dtype=np.int32)
    mask = np.zeros(max_events, dtype=np.float32)
    for index, event in enumerate(story.events):
        verbs[index] = encode_word(event.verb, span)
        persons[index] = event.person
        items[index] = event.item
        mask[index] = 1.0
    return EventArrays(
        verbs=verbs,
        persons=persons,
        items=items,
        mask=mask,
        people=np.asarray(story.people, dtype=np.int32),
        query_item=np.asarray(story.query_item, dtype=np.int32),
        answer_index=np.asarray(story.people.index(story.answer_person), dtype=np.int32),
    )


def text_view(story: PossessionStory, pools: ConceptPools) -> TextExample:
    """Render a story as byte-level text, the sequence baselines' view.

    Events use a fixed person-verb-item template joined by period
    separators. The query names the queried item before a question mark,
    and the answer, the holder's name, follows it as the supervised
    span.

    Args:
        story: the story to render.
        pools: the concept universe naming the indices.

    Returns:
        The rendered example with its answer span.
    """
    parts = [
        f"{pools.people[event.person]} {event.verb} {pools.items[event.item]}"
        for event in story.events
    ]
    prefix = " . ".join(parts) + f" . {pools.items[story.query_item]} ? "
    answer = pools.people[story.answer_person]
    return TextExample(text=prefix + answer, answer_start=len(prefix), answer=answer)


def focal_item(story: PossessionStory) -> int:
    """The item the transfer rounds move, which every story introduces first.

    Args:
        story: the story.

    Returns:
        The focal item's index.
    """
    return story.events[0].item


def guess_by_recency(story: PossessionStory) -> int:
    """The guess by recency: the last person named with the queried item (Section 3.1).

    An observation of the queried item after its last transfer makes the guess wrong.

    Args:
        story: the story to answer.

    Returns:
        The guessed person's index.
    """
    for event in reversed(story.events):
        if event.item == story.query_item:
            return event.person
    message = "a story always mentions its query item"
    raise AssertionError(message)


def ask_about_focal_item(story: PossessionStory, rng: random.Random) -> PossessionStory:
    """Rewrite an evaluation story's question to ask about the focal item, past one decoy.

    Every evaluation question asks about the focal item, is answered by the
    holder in its last transfer, and has exactly one observation of the focal
    item after that transfer. So a last-mention guess is wrong on every
    question, and the pattern is one the training generator produces (a
    round's decoy follows its transfer with probability
    :data:`DECOY_AFTER_PROBABILITY`). When the generator's own story already
    ends the focal item's history with such an observation, nothing is
    inserted. Otherwise one decoy is inserted right after the focal item's
    last transfer: an observation verb spoken about the focal item by one of the
    story's people who does not hold it. A decoy inserted into a story that already
    ends with one would give it two trailing observations, a pattern 1 in 1,000
    training stories has.

    Args:
        story: an evaluation story from :func:`possession_story`.
        rng: the stream the inserted decoy draws from, separate from the story's
            own so the story's events are unchanged.

    Returns:
        The story asking the focal question, with the decoy inserted when needed.
    """
    focus = focal_item(story)
    last_transfer = max(
        index
        for index, event in enumerate(story.events)
        if event.item == focus and event.verb in WRITE_VERBS
    )
    holder = story.events[last_transfer].person
    if any(
        event.item == focus and event.verb in OBSERVE_VERBS
        for event in story.events[last_transfer + 1 :]
    ):
        return story._replace(query_item=focus, answer_person=holder)
    observers = [person for person in story.people if person != holder]
    decoy = PossessionEvent(rng.choice(OBSERVE_VERBS), rng.choice(observers), focus)
    events = (*story.events[: last_transfer + 1], decoy, *story.events[last_transfer + 1 :])
    return story._replace(events=events, query_item=focus, answer_person=holder)


def train_story_stream(pools: ConceptPools, seed: int) -> Iterator[PossessionStory]:
    """Yield training stories forever, drawn from the training ranges and pools.

    Depth and distractor counts are drawn uniformly from the training
    ranges, and the query names the focal item outright half the time,
    otherwise a uniform story item.

    Args:
        pools: the concept universe.
        seed: the stream's seed.

    Yields:
        Training stories.
    """
    rng = random.Random(seed)
    while True:
        yield possession_story(
            rng,
            pools.train_people,
            pools.train_items,
            depth=rng.randint(*TRAIN_DEPTH_RANGE),
            n_distract=rng.randint(*TRAIN_DISTRACT_RANGE),
            focus_query_prob=TRAIN_FOCUS_QUERY_PROB,
        )


def eval_stories_train_concepts(cell: EvalCell, pools: ConceptPools) -> list[PossessionStory]:
    """Generate one twin cell's stories over the training concepts.

    The counterpart of :func:`eval_stories` for the train-concept twin
    grid. The geometry is the same, the stories are deterministic in the
    cell's seed, and the people and items are drawn from the training
    pools only. Each question asks about the focal item past an inserted
    decoy, as in :func:`eval_stories`.
    """
    rng = random.Random(cell.seed)
    decoy_rng = random.Random(cell.seed + DECOY_SEED_OFFSET)
    return [
        ask_about_focal_item(
            possession_story(
                rng, pools.train_people, pools.train_items, cell.depth, cell.n_distract
            ),
            decoy_rng,
        )
        for _ in range(cell.n_stories)
    ]


def eval_stories(cell: EvalCell, pools: ConceptPools) -> list[PossessionStory]:
    """Generate one evaluation cell's stories from held-out concepts and its private seed.

    Each story is drawn exactly as the generator draws it, from the cell's
    seed. Its question is then rewritten to ask about the focal item, past a
    decoy inserted after the focal item's last transfer
    (:func:`ask_about_focal_item`), drawn from a second stream so the
    story's own events are unchanged.

    Args:
        cell: the grid cell to generate.
        pools: the concept universe.

    Returns:
        The cell's stories, deterministic in the cell's seed.
    """
    rng = random.Random(cell.seed)
    decoy_rng = random.Random(cell.seed + DECOY_SEED_OFFSET)
    return [
        ask_about_focal_item(
            possession_story(rng, pools.held_people, pools.held_items, cell.depth, cell.n_distract),
            decoy_rng,
        )
        for _ in range(cell.n_stories)
    ]
