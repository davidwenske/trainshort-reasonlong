"""The ablation table's runners, one mechanism removed per variant.

Each variant is the intact possession pipeline with exactly one mechanism
removed. Each removal is written here as a replacement for the one library
function it alters, and ``tests/test_ablations.py`` checks each difference.

The four variants, in table order:

- **additive store** — the write superimposes instead of replacing. The
  erase term of the exact edit is dropped, so repeated writes to an item
  accumulate and crosstalk grows with chain depth.
- **soft controller** — evaluation keeps the training-time soft option
  mixture instead of the hard one-hot selection, so every event writes
  with a fractional gate rather than all or nothing.
- **non-unit keys** — the bound keys (item subject codes and the relation
  code) are drawn with random magnitudes instead of unit magnitude,
  violating the invariant that makes unbinding exact. The value codebooks
  stay unit so the cleanup comparison is unchanged.
- **capacity mismatch** — the store is chunked at the argmax capacity
  instead of the presence capacity for its presence floor, so loaded
  bundles' present reads can fall below the floor and the
  create-versus-replace decision misfires.

Each variant trains its own controller through its ablated pipeline and
evaluates the twenty-cell possession grid at five seeds, recorded to the
results store like every other experiment, under the restricted readout.
"""

from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int

import fhm
import tasks.possession
import train_eval.possession
from experiments import budget, registry, results_io

if TYPE_CHECKING:
    from collections.abc import Callable

# The ablation table's seed count, FHM's own.
ABLATION_SEEDS = 5

# In-regime validation, mirroring the FHM runners: the same stream, at the
# 1,000 stories every model is judged on.
_VALIDATION_STORIES = 1_000
_VALIDATION_SEED_BASE = 9000

# The single padded budget every possession grid cell shares.
_POSSESSION_BUDGET = tasks.possession.max_events_for(40, 99)


def additive_write_value(
    state: Complex[Array, "n_bundles nb"],
    item: Int[Array, ""],
    value: Int[Array, ""],
    subject_codes: Complex[Array, "n_concepts nb"],
    relation: Complex[Array, "nb"],
    value_codes: Complex[Array, "n_values nb"],
    capacity: int,
    threshold: float,
    gate: Float[Array, ""] | float = 1.0,
) -> Complex[Array, "n_bundles nb"]:
    """The write with its erase term dropped, superposition instead of replacement.

    Identical to :func:`fhm.write_value` except that the subtraction of the
    best-scoring code's binding, made when the read clears the floor, is
    removed, so every write adds its binding on top
    of whatever the item already holds. The ``threshold`` argument is kept
    so the signature matches, and nothing reads it.
    """
    del threshold
    key = fhm.bind(subject_codes[item], relation)
    delta = fhm.bind(key, value_codes[value])
    return state.at[item // capacity].add(gate * delta)


def _person_scores_through(
    write_fn: Callable[..., Complex[Array, "n_bundles nb"]],
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "n_people"]:
    """The intact possession readout run through a replacement edit, at every person.

    Mirrors :func:`train_eval.possession.person_scores`, keeping the same signatures,
    controller gating, and scan order, with the store's edit swapped for
    ``write_fn``.
    """
    signatures = fhm.word_signature(model.char_codes, model.position_codes, story.verbs)
    gates = (
        fhm.select_option(params, signatures, hard)[..., train_eval.possession.WRITE_OPTION]
        * story.mask
    )
    n_concepts, n_bins = model.item_subject_codes.shape

    def apply_event(
        state: Complex[Array, "n_bundles nb"],
        event: tuple[Int[Array, ""], Int[Array, ""], Float[Array, ""]],
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        item, value, gate = event
        written = write_fn(
            state,
            item,
            value,
            model.item_subject_codes,
            model.relation,
            model.person_codes,
            model.capacity,
            train_eval.PRESENCE_FLOOR,
            gate,
        )
        return written, None

    state, _ = jax.lax.scan(
        apply_event,
        fhm.empty_state(n_concepts, model.capacity, n_bins),
        (story.items, story.persons, gates),
    )
    return fhm.value_scores(
        state,
        story.query_item,
        model.item_subject_codes,
        model.relation,
        model.person_codes,
        model.capacity,
    )


def _story_people_scores_through(
    write_fn: Callable[..., Complex[Array, "n_bundles nb"]],
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "story_people"]:
    """:func:`_person_scores_through` at the story's people, the restricted readout."""
    return _person_scores_through(write_fn, params, model, story, hard)[story.people]


def additive_person_scores(
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "n_people"]:
    """The every-person readout run through the additive store."""
    return _person_scores_through(additive_write_value, params, model, story, hard)


def soft_person_scores(
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "n_people"]:
    """The every-person readout with hard selection ignored at evaluation."""
    del hard
    return train_eval.possession.person_scores(params, model, story, hard=False)


def additive_story_people_scores(
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "story_people"]:
    """The intact possession readout run through the additive store."""
    return _story_people_scores_through(additive_write_value, params, model, story, hard)


def soft_story_people_scores(
    params: fhm.ControllerParams,
    model: train_eval.possession.PossessionModel,
    story: train_eval.possession.StoryTensors,
    hard: bool,
) -> Float[Array, "story_people"]:
    """The intact possession readout with hard selection ignored at evaluation.

    The evaluator's ``hard`` flag is ignored, and scoring always runs the
    training-time soft mixture, so the answer is produced by a blend of
    options rather than by the selected one.
    """
    del hard
    return train_eval.possession.story_people_scores(params, model, story, hard=False)


def build_nonunit_model(seed: int) -> train_eval.possession.PossessionModel:
    """The intact model with its bound keys pushed off the unit circle.

    Item subject codes and the relation code are redrawn as complex Gaussians,
    with unit power in expectation and random magnitude per bin. Every other
    codebook keeps the intact model's draw, so the keys' unit magnitude is
    the only difference.
    """
    intact = train_eval.possession.build_possession_model(seed=seed)
    n_concepts, n_bins = intact.item_subject_codes.shape
    key_subjects, key_relation = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 101))

    def gaussian(key: Array, shape: tuple[int, ...]) -> Complex[Array, "..."]:
        real_key, imag_key = jax.random.split(key)
        return (
            jax.random.normal(real_key, shape) + 1j * jax.random.normal(imag_key, shape)
        ) / jnp.sqrt(2.0)

    return intact._replace(
        item_subject_codes=gaussian(key_subjects, (n_concepts, n_bins)),
        relation=gaussian(key_relation, (n_bins,)),
    )


def build_mismatched_model(seed: int) -> train_eval.possession.PossessionModel:
    """The intact model with a store capacity its presence floor cannot support.

    The state store takes the argmax capacity instead of the presence
    capacity, so a loaded bundle's present reads can fall below the
    presence floor. Every codebook keeps the intact model's draw.
    """
    intact = train_eval.possession.build_possession_model(seed=seed)
    return intact._replace(
        capacity=fhm.argmax_capacity(
            n_bins=intact.item_subject_codes.shape[-1], n_codes=tasks.possession.N_PEOPLE
        )
    )


# Each variant holds the model builder and four scoring paths (None selects the
# intact readout): the every-person paths the controller trains through and the
# fit check reads, then the paths over the story's people, of which the last
# scores the test grid's restricted readout.
VARIANTS: dict[
    str,
    tuple[
        Callable[[int], train_eval.possession.PossessionModel],
        train_eval.possession.PossessionScores | None,
        train_eval.possession.PossessionScores | None,
        train_eval.possession.PossessionScores | None,
        train_eval.possession.PossessionScores | None,
    ],
] = {
    "ablations/additive-store": (
        train_eval.possession.build_possession_model,
        additive_person_scores,
        additive_person_scores,
        additive_story_people_scores,
        additive_story_people_scores,
    ),
    "ablations/soft-controller": (
        train_eval.possession.build_possession_model,
        None,
        soft_person_scores,
        None,
        soft_story_people_scores,
    ),
    "ablations/non-unit-keys": (build_nonunit_model, None, None, None, None),
    "ablations/capacity-mismatch": (build_mismatched_model, None, None, None, None),
}


def run_ablation(spec: registry.ExperimentSpec, seed: int, store: results_io.ResultsStore) -> None:
    """Run one ablation seed and record it, skipping if already recorded.

    Trains the variant's controller through its own ablated pipeline,
    measures in-regime validation through the same ablated path (the
    fit_passed field records whether the variant can fit its training
    regime), both read against every person in the codebook, and evaluates
    the possession grid under the restricted metric.

    Args:
        spec: the experiment, of kind ``ablation``.
        seed: the seed for the model's codes and for training.
        store: the results store.

    Raises:
        NotImplementedError: for a spec this module does not run.
    """
    if spec.name not in VARIANTS:
        message = f"no ablation runner for {spec.name}"
        raise NotImplementedError(message)
    key = results_io.RunKey(spec.name, "final", seed, train_eval.possession.LEARNING_RATE)
    if store.completed(key):
        print(f"[skip] {spec.name} seed {seed} (already recorded)")
        return

    builder, train_person, eval_person, _train_story_people, eval_scores = VARIANTS[spec.name]
    started = time.time()
    pools = tasks.possession.build_concept_pools(seed=0)
    model = builder(seed)
    rng = random.Random(_VALIDATION_SEED_BASE + seed)
    validation_stories = [
        tasks.possession.possession_story(
            rng,
            pools.train_people,
            pools.train_items,
            rng.randint(*tasks.possession.TRAIN_DEPTH_RANGE),
            rng.randint(*tasks.possession.TRAIN_DISTRACT_RANGE),
        )
        for _ in range(_VALIDATION_STORIES)
    ]
    rule = budget.BudgetRule(
        train_eval.possession.TRAIN_STEPS,
        lambda p: train_eval.possession.evaluate_possession_stories(
            p,
            model,
            validation_stories,
            _POSSESSION_BUDGET,
            scores_fn=eval_person,
            every_person=True,
        ),
        keep_best=False,
        n_validation=len(validation_stories),
    )
    params, _losses = train_eval.possession.train_possession_controller(
        pools,
        model,
        seed=seed,
        n_steps=rule.cap,
        scores_fn=train_person,
        on_check=rule,
        every_person=True,
    )
    validation = rule.validation

    cells = [
        results_io.CellResult(
            cell.name,
            "restricted",
            train_eval.possession.evaluate_possession_stories(
                params,
                model,
                tasks.possession.eval_stories(cell, pools),
                _POSSESSION_BUDGET,
                scores_fn=eval_scores,
            ),
            cell.n_stories,
        )
        for cell in tasks.possession.POSSESSION_GRID_CELLS
    ]
    n_parameters = int(params.weight.size) + int(params.bias.size)
    store.record_training(
        key,
        rule.record(n_parameters),
    )
    store.record_cells(key, cells)
    print(
        f"[done] {spec.name} seed {seed} val {validation * 100:.1f}% ({time.time() - started:.0f}s)"
    )
