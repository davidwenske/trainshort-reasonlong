"""Tests for the possession story generator.

The tests check that both views of a story agree, that a verb-aware oracle answers every
story, that the decoys defeat a last-mention guess, that training and evaluation share no
concepts, and the evaluation grids.
"""

import random

import numpy as np

import tasks
from tasks import possession


def _replay_text(example: tasks.TextExample, pools: possession.ConceptPools) -> str:
    """An oracle parser that recovers the answer from the text view alone.

    Splits the rendered text back into events, replays possession
    semantics (a write verb reassigns the item, anything else is inert),
    and returns the queried item's final holder name. It does not use the
    generator's own bookkeeping.
    """
    prefix, answer = example.text[: example.answer_start], example.text[example.answer_start :]
    assert prefix.endswith(" ? ")
    segments = prefix[: -len(" ? ")].split(" . ")
    query_item = segments[-1]
    truth: dict[str, str] = {}
    for segment in segments[:-1]:
        person, verb, item = segment.split(" ")
        if verb in possession.WRITE_VERBS:
            truth[item] = person
    assert truth[query_item] == answer
    return answer


def test_pools_and_stories_are_deterministic_and_well_formed() -> None:
    """Pools and stories are pure functions of their seeds, and stories cohere.

    Rebuilding from the same seed reproduces identical pools. Every
    story has four distinct people, a query naming a story item, an
    introduction before any other mention of each item, and an answer
    equal to the last set event's person.
    """
    pools = possession.build_concept_pools(seed=0)
    assert pools == possession.build_concept_pools(seed=0)

    rng_a, rng_b = random.Random(7), random.Random(7)
    for _ in range(50):
        story = possession.possession_story(
            rng_a, pools.train_people, pools.train_items, depth=2, n_distract=4
        )
        again = possession.possession_story(
            rng_b, pools.train_people, pools.train_items, depth=2, n_distract=4
        )
        assert story == again

        assert len(set(story.people)) == possession.STORY_PEOPLE
        story_items = {event.item for event in story.events}
        assert story.query_item in story_items
        seen: set[int] = set()
        truth: dict[int, int] = {}
        for event in story.events:
            if event.item not in seen:
                assert event.verb in possession.INTRO_VERBS
            seen.add(event.item)
            if event.verb in possession.WRITE_VERBS:
                truth[event.item] = event.person
        assert story.answer_person == truth[story.query_item]


def test_the_focal_item_is_introduced_first_and_carries_the_transfer_rounds() -> None:
    """The first item introduced is the focal item.

    Every round transfers it, and at most one other transfer lands.
    """
    pools = possession.build_concept_pools(seed=0)
    rng = random.Random(3)
    for _ in range(100):
        depth = rng.randint(1, 6)
        story = possession.possession_story(
            rng, pools.train_people, pools.train_items, depth, n_distract=4
        )
        focal = possession.focal_item(story)
        assert story.events[0].verb in possession.INTRO_VERBS
        transfers = [event for event in story.events if event.verb in possession.TRANSFER_VERBS]
        assert sum(event.item == focal for event in transfers) == depth
        assert sum(event.item != focal for event in transfers) <= 1


def test_text_and_event_views_agree_with_the_story() -> None:
    """Both views carry exactly the story's ground truth.

    The text view parses back to the story's answer through an
    independent oracle parser, and the event view's arrays decode to the
    story's verbs, persons, items, and the answer's index among its people.
    """
    pools = possession.build_concept_pools(seed=0)
    rng = random.Random(11)
    for _ in range(200):
        story = possession.possession_story(
            rng, pools.held_people, pools.held_items, depth=10, n_distract=4
        )

        example = possession.text_view(story, pools)
        assert _replay_text(example, pools) == pools.people[story.answer_person]

        max_events = possession.max_events_for(depth=10, n_distract=4)
        arrays = possession.event_view(story, max_events)
        n_events = len(story.events)
        assert arrays.mask[:n_events].all()
        assert not arrays.mask[n_events:].any()
        for index, event in enumerate(story.events):
            row = arrays.verbs[index]
            word = bytes(row[row > 0].astype(np.uint8)).decode("ascii")
            assert word == event.verb
            assert int(arrays.persons[index]) == event.person
            assert int(arrays.items[index]) == event.item
        assert tuple(int(p) for p in arrays.people) == story.people
        assert story.people[int(arrays.answer_index)] == story.answer_person
        assert int(arrays.query_item) == story.query_item


def test_decoys_break_the_guess_by_recency_but_not_the_last_write() -> None:
    """Check that the guess by recency misses every evaluation question; the last write is exact.

    On 300 held-out stories at depth 25, every question asks about the focal item past a decoy
    inserted after its last transfer, so the last person to mention it never holds it, and the
    person in its last write always does.
    """
    pools = possession.build_concept_pools(seed=0)
    cell = possession.EvalCell(name="floor-check", depth=25, n_distract=4, n_stories=300, seed=1300)
    stories = possession.eval_stories(cell, pools)

    last_mention_hits = sum(
        possession.guess_by_recency(story) == story.answer_person for story in stories
    )
    last_set_hits = sum(
        next(
            event.person
            for event in reversed(story.events)
            if event.item == story.query_item and event.verb in possession.WRITE_VERBS
        )
        == story.answer_person
        for story in stories
    )

    assert last_set_hits == len(stories)
    assert last_mention_hits == 0


def test_evaluation_questions_ask_the_focal_item_past_exactly_one_trailing_decoy() -> None:
    """An evaluation story is the generator's story with exactly one trailing focal decoy.

    When the generator's own story already ends the focal item's history with an
    observation, the events are unchanged. Otherwise one decoy is inserted right after the
    focal item's last transfer: an observation of the focal item, spoken by one of the story's
    people who does not hold it, and removing it gives back the generator's story event for event.
    Either way the question names the focal item, its answer is the holder after that
    transfer, exactly one observation of the focal item follows it, and the story fits its
    budget. Both cases occur in a cell (about 30% of stories carry their own trailing decoy).
    """
    pools = possession.build_concept_pools(seed=0)
    cell = possession.EvalCell(name="decoy-check", depth=10, n_distract=19, n_stories=100, seed=77)
    rng = random.Random(cell.seed)
    originals = [
        possession.possession_story(
            rng, pools.held_people, pools.held_items, cell.depth, cell.n_distract
        )
        for _ in range(cell.n_stories)
    ]
    inserted = 0
    for original, story in zip(originals, possession.eval_stories(cell, pools), strict=True):
        focal = possession.focal_item(original)
        last_transfer = max(
            index
            for index, event in enumerate(original.events)
            if event.item == focal and event.verb in possession.WRITE_VERBS
        )

        def observes_focal(event: possession.PossessionEvent, focal: int = focal) -> bool:
            return event.item == focal and event.verb in possession.OBSERVE_VERBS

        if any(observes_focal(event) for event in original.events[last_transfer + 1 :]):
            assert story.events == original.events
        else:
            inserted += 1
            decoy = story.events[last_transfer + 1]
            assert story.events[: last_transfer + 1] == original.events[: last_transfer + 1]
            assert story.events[last_transfer + 2 :] == original.events[last_transfer + 1 :]
            assert decoy.verb in possession.OBSERVE_VERBS
            assert decoy.item == focal
            assert decoy.person in story.people
            assert decoy.person != story.answer_person
        assert sum(observes_focal(event) for event in story.events[last_transfer + 1 :]) == 1
        assert story.query_item == focal
        assert story.answer_person == original.events[last_transfer].person
        assert len(story.events) <= possession.max_events_for(cell.depth, cell.n_distract)
    assert 0.5 * cell.n_stories < inserted < 0.9 * cell.n_stories
    assert possession.eval_stories(cell, pools) == possession.eval_stories(cell, pools)


def test_train_and_eval_splits_share_no_concepts() -> None:
    """Names are unique, verb-free, and pool-disjoint.

    The name universe contains no duplicates and no verb words. Training
    stories touch only training concepts and evaluation cells only
    held-out concepts.
    """
    pools = possession.build_concept_pools(seed=0)
    names = list(pools.people) + list(pools.items)
    assert len(names) == len(set(names))
    assert not set(names) & set(possession.WRITE_VERBS + possession.OBSERVE_VERBS)
    assert not set(pools.train_people) & set(pools.held_people)
    assert not set(pools.train_items) & set(pools.held_items)

    stream = possession.train_story_stream(pools, seed=5)
    for _ in range(100):
        story = next(stream)
        for event in story.events:
            assert event.person in pools.train_people
            assert event.item in pools.train_items

    cell = possession.POSSESSION_GRID_CELLS[0]
    for story in possession.eval_stories(cell, pools)[:50]:
        for event in story.events:
            assert event.person in pools.held_people
            assert event.item in pools.held_items


def test_possession_grid_cells_cover_the_figure_axes() -> None:
    """Check that the evaluation grid covers every combination of depth and item count.

    Depths 2, 5, 10, 20, and 40 cross item counts 5, 20, 60, and 100. Each cell is named for
    its depth and item count and has at least 300 stories, and no seed repeats across the
    grid.
    """
    depths = (2, 5, 10, 20, 40)
    items = (5, 20, 60, 100)
    assert len(possession.POSSESSION_GRID_CELLS) == len(depths) * len(items)
    seen = {(cell.depth, cell.n_distract) for cell in possession.POSSESSION_GRID_CELLS}
    assert seen == {(d, i - 1) for d in depths for i in items}
    names = [cell.name for cell in possession.POSSESSION_GRID_CELLS]
    assert len(names) == len(set(names))
    assert all(
        cell.name == f"d{cell.depth}-i{cell.n_distract + 1}"
        for cell in possession.POSSESSION_GRID_CELLS
    )
    seeds = [cell.seed for cell in possession.POSSESSION_GRID_CELLS]
    assert len(seeds) == len(set(seeds))
    assert all(cell.n_stories >= 300 for cell in possession.POSSESSION_GRID_CELLS)


def test_train_concept_twin_grids_mirror_the_held_out_grids() -> None:
    """The twin grids repeat the held-out grid over training concepts.

    Cell for cell the twins match depth, scale, and story count, with the
    name suffixed ``-train`` and a seed not used by the held-out grid. The
    first twin's stories draw their people from the training pool and are
    reproducible.
    """
    pools = possession.build_concept_pools(seed=0)

    held = possession.POSSESSION_GRID_CELLS
    twins = possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS
    assert len(twins) == len(held)
    held_seeds = {cell.seed for cell in held}
    for held_cell, twin in zip(held, twins, strict=True):
        assert twin.name == f"{held_cell.name}-train"
        assert (twin.depth, twin.n_distract, twin.n_stories) == (
            held_cell.depth,
            held_cell.n_distract,
            held_cell.n_stories,
        )
        assert twin.seed not in held_seeds
    stories = possession.eval_stories_train_concepts(twins[0], pools)
    train_people = set(pools.train_people)
    for story in stories[:50]:
        assert set(story.people) <= train_people
    again = possession.eval_stories_train_concepts(twins[0], pools)
    assert again[:5] == stories[:5]


def test_training_rounds_place_decoys_after_transfers_often_enough_to_break_last_mention() -> None:
    """About 30% of focal-item questions end with an observation of the focal item.

    There the last-mention guess is wrong by construction, since an after-placed decoy is
    spoken by a non-holder; everywhere else the guess coincides with the answer.
    """
    pools = possession.build_concept_pools(seed=0)
    rng = random.Random(11)
    n, trailing = 2_000, 0
    for _ in range(n):
        story = possession.possession_story(
            rng,
            pools.train_people,
            pools.train_items,
            depth=rng.randint(*possession.TRAIN_DEPTH_RANGE),
            n_distract=3,
            focus_query_prob=1.0,
        )
        last = [event for event in story.events if event.item == story.query_item][-1]
        guess = possession.guess_by_recency(story)
        if last.verb in possession.OBSERVE_VERBS:
            trailing += 1
            assert last.person != story.answer_person
            assert guess != story.answer_person
        else:
            assert guess == story.answer_person
    assert 0.25 < trailing / n < 0.35
