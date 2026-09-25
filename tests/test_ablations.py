"""Tests for the four ablations.

Each ablation differs from the intact memory in one way, and each test checks that
difference: the additive store never erases, the non-unit ablation's item keys leave the
unit circle, the mismatched store packs bundles past the presence capacity, and the soft
controller scores soft at evaluation. A last test checks that all four run at five seeds.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Complex

import fhm
import tasks.possession
import train_eval.possession
from experiments import ablation_runners, matrix

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def test_additive_write_never_erases() -> None:
    """Check that the additive store keeps a value the intact store replaces.

    After two writes of different values to one item, the intact store reads the second
    value and reads the first below the presence floor. The additive store reads both
    above the floor.
    """
    model = train_eval.possession.build_possession_model(seed=0)
    n_concepts, n_bins = model.item_subject_codes.shape
    first = jnp.asarray(3)
    second = jnp.asarray(7)
    item = jnp.asarray(0)

    def scores_after(
        write_fn: Callable[..., Complex[Array, "n_bundles nb"]],
    ) -> np.ndarray:
        state = fhm.empty_state(n_concepts, model.capacity, n_bins)
        for value in (first, second):
            state = write_fn(
                state,
                item,
                value,
                model.item_subject_codes,
                model.relation,
                model.person_codes,
                model.capacity,
                train_eval.PRESENCE_FLOOR,
            )
        return np.asarray(
            fhm.value_scores(
                state,
                item,
                model.item_subject_codes,
                model.relation,
                model.person_codes,
                model.capacity,
            )
        )

    intact = scores_after(fhm.write_value)
    additive = scores_after(ablation_runners.additive_write_value)

    assert intact.argmax() == int(second)
    assert intact[int(first)] < train_eval.PRESENCE_FLOOR
    assert additive[int(first)] > train_eval.PRESENCE_FLOOR
    assert additive[int(second)] > train_eval.PRESENCE_FLOOR


def test_nonunit_codes_violate_the_unit_key_invariant() -> None:
    """Check that the non-unit ablation's item keys leave the unit circle and intact ones do not.

    The person codebook stays at unit magnitude, and the capacity is unchanged.
    """
    intact = train_eval.possession.build_possession_model(seed=0)
    ablated = ablation_runners.build_nonunit_model(seed=0)

    intact_magnitudes = np.abs(np.asarray(intact.item_subject_codes))
    ablated_magnitudes = np.abs(np.asarray(ablated.item_subject_codes))
    assert np.allclose(intact_magnitudes, 1.0, atol=1e-5)
    assert ablated_magnitudes.std() > 0.1

    assert np.allclose(np.abs(np.asarray(ablated.person_codes)), 1.0, atol=1e-5)
    assert intact.capacity == ablated.capacity


def test_mismatched_capacity_exceeds_the_presence_criterion() -> None:
    """Check that the mismatched store packs bundles past the presence capacity.

    The intact store's bundle capacity is the presence capacity for its floor. The ablated
    store takes the larger argmax capacity, at which a present read can fall below the
    floor. The item keys are the same in both.
    """
    intact = train_eval.possession.build_possession_model(seed=0)
    ablated = ablation_runners.build_mismatched_model(seed=0)

    assert ablated.capacity > intact.capacity
    assert ablated.capacity == fhm.argmax_capacity(
        n_bins=intact.item_subject_codes.shape[-1], n_codes=tasks.possession.N_PEOPLE
    )
    assert np.allclose(
        np.asarray(ablated.item_subject_codes), np.asarray(intact.item_subject_codes)
    )


def test_the_soft_controller_scores_soft_at_evaluation() -> None:
    """Check that the soft controller scores with soft selection at evaluation.

    The intact controller selects soft in training and hard at evaluation. Asked for hard
    selection, the soft ablation's scores still match the intact scores under soft
    selection.
    """
    model = train_eval.possession.build_possession_model(seed=0)
    params = fhm.init_controller(n_options=2, n_bins=model.item_subject_codes.shape[-1], seed=0)
    pools = tasks.possession.build_concept_pools(seed=0)
    story = tasks.possession.possession_story(
        random.Random(5), pools.train_people, pools.train_items, 2, 3
    )
    tensors = train_eval.possession.story_tensors(
        tasks.possession.event_view(story, tasks.possession.max_events_for(2, 3))
    )
    soft = ablation_runners.soft_story_people_scores(params, model, tensors, True)
    soft = train_eval.possession.story_people_scores(params, model, tensors, hard=False)
    assert np.allclose(np.asarray(soft), np.asarray(soft))


def test_execution_dispatches_every_ablation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The matrix runs all four ablations at five seeds each."""
    calls: list[tuple[str, int]] = []

    def record(spec: object, seed: int, store: object) -> None:
        calls.append((getattr(spec, "name", ""), seed))
        del store

    monkeypatch.setattr(ablation_runners, "run_ablation", record)
    matrix.execute(matrix.select_experiments(["ablations/*"]), seeds=5, results=str(tmp_path))
    assert len(calls) == 20
    assert {name for name, _ in calls} == {
        "ablations/additive-store",
        "ablations/soft-controller",
        "ablations/non-unit-keys",
        "ablations/capacity-mismatch",
    }
    assert {seed for _, seed in calls} == {0, 1, 2, 3, 4}


def test_every_ablations_person_scores_at_the_story_people_are_its_story_people_scores() -> None:
    """Each ablation's every-person path is its restricted path with nobody ruled out.

    For all four variants, on ten training-regime stories, under an untrained controller,
    soft and hard: the training and evaluation paths' scores at the story's people equal
    the restricted paths' scores exactly, and each scores all twelve people.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    stream = tasks.possession.train_story_stream(pools, 3)
    stories = [
        train_eval.possession.story_tensors(
            tasks.possession.event_view(next(stream), train_eval.possession.TRAIN_EVENT_BUDGET)
        )
        for _ in range(10)
    ]
    assert len(ablation_runners.VARIANTS) == 4
    for (
        builder,
        train_person,
        eval_person,
        train_story_people,
        eval_story_people,
    ) in ablation_runners.VARIANTS.values():
        model = builder(0)
        params = fhm.init_controller(n_options=2, n_bins=model.person_codes.shape[-1], seed=5)
        for person_path, story_people_path in (
            (train_person, train_story_people),
            (eval_person, eval_story_people),
        ):
            person_fn = person_path or train_eval.possession.person_scores
            story_people_fn = story_people_path or train_eval.possession.story_people_scores
            for story in stories:
                for hard in (False, True):
                    everyone = person_fn(params, model, story, hard)
                    assert everyone.shape == (tasks.possession.N_PEOPLE,)
                    assert bool(
                        jnp.array_equal(
                            everyone[story.people], story_people_fn(params, model, story, hard)
                        )
                    )
