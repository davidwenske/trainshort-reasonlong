"""Tests for the event view the token-reading baselines train on.

The tests check that a story's token sequence decodes back to the story through its slots,
that every slot of both pools is trained, that the largest evaluation stories fit the pools,
and that drawing slots leaves the story stream untouched, so the event view and the text
view train on identical stories.
"""

import random

import tasks.possession
from experiments import event_view


def _decode(
    example: event_view.IdExample, slots: event_view.Slots
) -> tuple[list[tuple[str, int, int]], list[int], int, int]:
    """Read a token sequence back into events, people, query, and answer, through the slots."""
    person_of = {event_view.person_token(slot): person for person, slot in slots.person.items()}
    item_of = {event_view.item_token(slot): item for item, slot in slots.item.items()}
    verb_of = {event_view.VERB_BASE + index: verb for index, verb in enumerate(event_view.VERBS)}
    ids = list(example.ids)
    events: list[tuple[str, int, int]] = []
    at = 0
    while ids[at] != event_view.STORY_PEOPLE_MARKER:
        person, verb, item, separator = ids[at : at + event_view.TOKENS_PER_EVENT]
        assert separator == event_view.EVENT_SEPARATOR
        events.append((verb_of[verb], person_of[person], item_of[item]))
        at += event_view.TOKENS_PER_EVENT
    story_people = [
        person_of[token] for token in ids[at + 1 : at + 1 + tasks.possession.STORY_PEOPLE]
    ]
    at += 1 + tasks.possession.STORY_PEOPLE
    assert ids[at] == event_view.QUERY_MARKER
    query = item_of[ids[at + 1]]
    assert example.answer_start == at + 2
    return events, story_people, query, person_of[example.answer]


def test_a_story_decodes_back_through_its_slots() -> None:
    """Every event, the story's people, the query, and the answer survive the slot rendering.

    Slots are distinct within a story and inside their pools, and a fixed seed draws the
    same slots again.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    rng, slot_rng = random.Random(3), random.Random(4)
    for _ in range(200):
        story = tasks.possession.possession_story(
            rng, pools.train_people, pools.train_items, depth=2, n_distract=5
        )
        slots = event_view.draw_slots(story, slot_rng)
        assert len(set(slots.person.values())) == len(slots.person)
        assert len(set(slots.item.values())) == len(slots.item)
        assert all(0 <= slot < event_view.N_PERSON_SLOTS for slot in slots.person.values())
        assert all(0 <= slot < event_view.N_ITEM_SLOTS for slot in slots.item.values())

        events, story_people, query, answer = _decode(event_view.id_view(story, slots), slots)
        assert events == [(event.verb, event.person, event.item) for event in story.events]
        assert story_people == list(story.people)
        assert query == story.query_item
        assert answer == story.answer_person
    first = tasks.possession.possession_story(
        random.Random(9), pools.train_people, pools.train_items, depth=2, n_distract=5
    )
    assert event_view.draw_slots(first, random.Random(5)) == event_view.draw_slots(
        first, random.Random(5)
    )


def test_training_draws_reach_every_slot() -> None:
    """Over 2,000 training stories, every person slot and every item slot is drawn.

    So no slot reaches evaluation untrained, however many items a test story holds.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    stream = tasks.possession.train_story_stream(pools, seed=0)
    slot_rng = random.Random(1)
    person_slots: set[int] = set()
    item_slots: set[int] = set()
    for _ in range(2_000):
        slots = event_view.draw_slots(next(stream), slot_rng)
        person_slots.update(slots.person.values())
        item_slots.update(slots.item.values())
    assert person_slots == set(range(event_view.N_PERSON_SLOTS))
    assert item_slots == set(range(event_view.N_ITEM_SLOTS))


def test_the_largest_evaluation_stories_fit_the_pools() -> None:
    """A 100-item evaluation story renders with distinct slots and fits its token budget."""
    pools = tasks.possession.build_concept_pools(seed=0)
    cell = tasks.possession.POSSESSION_GRID_CELLS[-1]
    assert cell.n_distract + 1 == 100
    slot_rng = random.Random(cell.seed + event_view.SLOT_SEED_OFFSET)
    for story in tasks.possession.eval_stories(cell, pools)[:20]:
        slots = event_view.draw_slots(story, slot_rng)
        example = event_view.id_view(story, slots)
        assert len(slots.item) == 100
        assert len(example.ids) <= event_view.tokens_for(cell.depth, cell.n_distract)


def test_drawing_slots_leaves_the_story_stream_unchanged() -> None:
    """Stories drawn with slot draws in between equal stories drawn without them."""
    pools = tasks.possession.build_concept_pools(seed=0)
    plain = tasks.possession.train_story_stream(pools, seed=7)
    with_slots = tasks.possession.train_story_stream(pools, seed=7)
    slot_rng = random.Random(7 + event_view.SLOT_SEED_OFFSET)
    for _ in range(100):
        story = next(with_slots)
        event_view.draw_slots(story, slot_rng)
        assert story == next(plain)
