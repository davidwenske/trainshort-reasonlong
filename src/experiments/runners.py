"""Experiment runners for the memory-model models.

Each runner trains its model at its fixed learning rate and step count,
measures in-regime validation accuracy (training-range stories for the
synthetic tasks, with the training pools, depths, and distractor counts
and the query uniform over the story's items; the validation split for the
experiment tasks), evaluates the task's full grid, and records
everything to the results store. The fit_passed field records whether
validation cleared 95%, so a run that cannot fit its own training regime
is flagged.

Grids evaluate at one shared padded shape per task so the whole grid
compiles once. Metric names differ per task. Possession reports ``restricted``
(the story's four people) and ``unrestricted`` (exact string from every
concept name), and both CLUTRR views report ``restricted`` (closed answer
vocabularies of five and twenty).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import cast

import fhm
import tasks.clutrr
import tasks.possession
import train_eval.clutrr
import train_eval.possession
from experiments import budget, registry, results_io

# One runner's full output holds cell results, validation accuracy, trained
# parameter count, training steps, and the fixed learning rate.
_RunOutput = tuple[list[results_io.CellResult], results_io.TrainingRecord, float]

# The single padded budget every possession grid cell shares.
_POSSESSION_BUDGET = tasks.possession.max_events_for(40, 99)

# In-regime validation on possession: 1,000 stories (``_COMPARISON_VALIDATION``),
# the size every model is judged on.
_VALIDATION_SEED_BASE = 9000

# The validation floor the fit_passed field records.
_FIT_FLOOR = 0.95


def _possession(seed: int) -> _RunOutput:
    """FHM on possession (Sections 3.1 and 4.1).

    The training loss and the fit check read the answer among every person in the
    codebook, not the story's four people. The test grid is scored under the
    restricted and the unrestricted readout, and by a dictionary executing the
    trained controller's decisions (Section 3.4).
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = train_eval.possession.build_possession_model(seed=seed)
    validation_stories = _comparison_validation(pools, seed)
    rule = budget.BudgetRule(
        train_eval.possession.TRAIN_STEPS,
        lambda p: train_eval.possession.evaluate_possession_stories(
            p, model, validation_stories, _POSSESSION_BUDGET, every_person=True
        ),
        keep_best=False,
        n_validation=len(validation_stories),
    )
    params, _losses = train_eval.possession.train_possession_controller(
        pools, model, seed=seed, n_steps=rule.cap, on_check=rule, every_person=True
    )

    cells: list[results_io.CellResult] = []
    grids = [
        (tasks.possession.POSSESSION_GRID_CELLS, tasks.possession.eval_stories),
        (
            tasks.possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS,
            tasks.possession.eval_stories_train_concepts,
        ),
    ]
    for cell_tuple, stories_of in grids:
        for cell in cell_tuple:
            stories = stories_of(cell, pools)
            restricted = train_eval.possession.evaluate_possession_stories(
                params, model, stories, _POSSESSION_BUDGET
            )
            unrestricted = train_eval.possession.evaluate_cell_unrestricted(
                params, model, cell, pools, budget=_POSSESSION_BUDGET, stories=stories
            )
            dictionary = train_eval.possession.evaluate_dictionary(
                params, model, stories, _POSSESSION_BUDGET
            )
            cells.append(results_io.CellResult(cell.name, "restricted", restricted, cell.n_stories))
            cells.append(
                results_io.CellResult(cell.name, "unrestricted", unrestricted, cell.n_stories)
            )
            cells.append(results_io.CellResult(cell.name, "dictionary", dictionary, cell.n_stories))
    n_parameters = int(params.weight.size) + int(params.bias.size)
    return cells, rule.record(n_parameters), train_eval.possession.LEARNING_RATE


def _clutrr_data() -> tasks.clutrr.ClutrrData:
    directory = tasks.clutrr.clutrr_data_dir()
    if directory is None:
        message = "CLUTRR data directory not present; see tasks.clutrr.clutrr_data_dir"
        raise RuntimeError(message)
    return tasks.clutrr.load_clutrr(directory)


def _length_weighted_mean(
    report: dict[int, float], stories: tuple[tasks.clutrr.ClutrrStory, ...]
) -> float:
    counts: dict[int, int] = {}
    for story in stories:
        counts[story.length] = counts.get(story.length, 0) + 1
    total = sum(counts.values())
    return sum(report[h] * counts[h] for h in report) / total


def _clutrr_count(seed: int) -> _RunOutput:
    """CLUTRR's count, trained through the count scan (Sections 2.4 and 3.5).

    Offsets -9 to +9, totals -90 to +90, the answer read against every total,
    no path given in training, and a 5,000-step budget at a constant rate. The
    budget rule validates every 250 steps on the whole validation split.
    """
    data = _clutrr_data()
    model = train_eval.clutrr.build_count_scan_model(seed=seed, n_relations=len(data.relations))
    validation_stories = list(data.validation)
    rule = budget.BudgetRule(
        train_eval.clutrr.CLUTRR_SCAN_STEPS,
        lambda p: _length_weighted_mean(
            train_eval.clutrr.evaluate_count_scan_by_length(p, model, validation_stories),
            data.validation,
        ),
        keep_best=False,
        n_validation=len(validation_stories),
    )
    params, _losses = train_eval.clutrr.train_count_scan_controller(
        data,
        model,
        seed=seed,
        n_steps=rule.cap,
        on_check=rule,
    )
    offsets = train_eval.clutrr.count_scan_offsets(params, model)
    learned = ", ".join(
        f"{name} {int(offset):+d}" for name, offset in zip(data.relations, offsets, strict=True)
    )
    print(f"  learned offsets: {learned}", flush=True)
    report = train_eval.clutrr.evaluate_count_scan_by_length(params, model, list(data.test))
    dictionary = train_eval.clutrr.evaluate_count_scan_dictionary_by_length(
        params, model, list(data.test)
    )
    counts: dict[int, int] = {}
    for story in data.test:
        counts[story.length] = counts.get(story.length, 0) + 1
    cells = [
        results_io.CellResult(f"length{h}", "restricted", accuracy, counts[h])
        for h, accuracy in report.items()
    ]
    cells += [
        results_io.CellResult(f"length{h}", "dictionary", accuracy, counts[h])
        for h, accuracy in dictionary.items()
    ]
    n_parameters = int(params.weight.size) + int(params.bias.size)
    return cells, rule.record(n_parameters), train_eval.clutrr.CLUTRR_LEARNING_RATE


def _clutrr_label(seed: int) -> _RunOutput:
    """CLUTRR's label, trained through the relation scan (Sections 2.4 and 3.5).

    The controller picks each (label, relation) pair's product from the twenty
    labels, trained through the scan by the answer label alone, no path
    given, at a constant rate in 5,000-step chunks.
    The budget rule validates every 250 steps on the whole validation split. Each story
    length's cell
    records the scan's accuracy (``restricted``) and the dictionary's (Section 3.4),
    and the test split is also reported by group (``group-ambiguous``,
    ``group-unseen-pair``, ``group-rest``; Section 4.2).
    """
    data = _clutrr_data()
    n_relations = len(data.relations)
    model = train_eval.clutrr.build_relation_scan_model(seed=seed, relations=data.relations)
    validation_stories = list(data.validation)
    rule = budget.BudgetRule(
        train_eval.clutrr.CLUTRR_SCAN_STEPS,
        lambda p: _length_weighted_mean(
            train_eval.clutrr.evaluate_relation_scan_by_length(p, model, validation_stories),
            data.validation,
        ),
        keep_best=False,
        n_validation=len(validation_stories),
    )
    params, _losses = train_eval.clutrr.train_relation_scan_controller(
        data, model, seed=seed, n_steps=rule.cap, on_check=rule
    )
    test_stories = list(data.test)
    predicted = train_eval.clutrr.relation_scan_predictions(params, model, test_stories)
    correct = [int(p) == s.answer_label for p, s in zip(predicted, test_stories, strict=True)]
    report = train_eval.clutrr.evaluate_relation_scan_by_length(params, model, test_stories)
    dictionary = train_eval.clutrr.evaluate_label_dictionary_by_length(
        params, model, test_stories, n_relations
    )
    counts: dict[int, int] = {}
    for story in test_stories:
        counts[story.length] = counts.get(story.length, 0) + 1
    cells = [
        results_io.CellResult(f"length{h}", "restricted", accuracy, counts[h])
        for h, accuracy in report.items()
    ]
    cells += [
        results_io.CellResult(f"length{h}", "dictionary", accuracy, counts[h])
        for h, accuracy in dictionary.items()
    ]
    groups = train_eval.clutrr.label_test_groups(data)
    for group in ("ambiguous", "unseen-pair", "rest"):
        members = [hit for hit, g in zip(correct, groups, strict=True) if g == group]
        if members:
            cells.append(
                results_io.CellResult(
                    f"group-{group}", "restricted", sum(members) / len(members), len(members)
                )
            )
            print(
                f"  test group {group}: {sum(members)} of {len(members)} correct",
                flush=True,
            )
    n_parameters = int(params.weight.size) + int(params.bias.size)
    return cells, rule.record(n_parameters), train_eval.clutrr.CLUTRR_LEARNING_RATE


def run_fhm(spec: registry.ExperimentSpec, seed: int, store: results_io.ResultsStore) -> None:
    """Run one FHM experiment seed and record it, skipping if complete.

    Args:
        spec: the experiment, of kind ``fhm``.
        seed: the seed for the model's codes and for training.
        store: the results store.

    Raises:
        NotImplementedError: for a spec this module does not run.
        RuntimeError: when a CLUTRR spec runs and the CLUTRR data is absent.
    """
    dispatch: dict[str, tuple[float, Callable[[int], _RunOutput]]] = {
        "possession/fhm": (train_eval.possession.LEARNING_RATE, _possession),
        "clutrr-count/fhm": (train_eval.clutrr.CLUTRR_LEARNING_RATE, _clutrr_count),
        "clutrr-label/fhm": (train_eval.clutrr.CLUTRR_LEARNING_RATE, _clutrr_label),
    }
    if spec.name not in dispatch:
        message = f"no runner for {spec.name}"
        raise NotImplementedError(message)
    recipe_rate, runner = dispatch[spec.name]
    key = results_io.RunKey(spec.name, "final", seed, recipe_rate)
    if store.completed(key):
        print(f"[skip] {spec.name} seed {seed} (already recorded)")
        return

    started = time.time()
    cells, record, learning_rate = runner(seed)
    assert learning_rate == recipe_rate
    store.record_training(key, record)
    store.record_cells(key, cells)
    print(
        f"[done] {spec.name} seed {seed} val {record.best_validation * 100:.1f}% "
        f"steps {record.steps_trained} ({time.time() - started:.0f}s)"
    )


# --- REINFORCE through a dictionary (Section 3.4) ---

# Possession's validation stories: 1,000 stories with the training names, depths,
# and sizes (Appendix C).
_COMPARISON_VALIDATION = 1_000

# The step at which REINFORCE's validation is also recorded: FHM's own training steps.
_REINFORCE_EARLY_CHECK = train_eval.possession.TRAIN_STEPS


def _comparison_validation(
    pools: tasks.possession.ConceptPools, seed: int
) -> list[tasks.possession.PossessionStory]:
    rng = random.Random(_VALIDATION_SEED_BASE + seed)
    return [
        tasks.possession.possession_story(
            rng,
            pools.train_people,
            pools.train_items,
            rng.randint(*tasks.possession.TRAIN_DEPTH_RANGE),
            rng.randint(*tasks.possession.TRAIN_DISTRACT_RANGE),
        )
        for _ in range(_COMPARISON_VALIDATION)
    ]


# A comparison's two steps: train one seed at one rate, returning the parameters,
# the training record, and the cells recorded during training; and score one
# seed's trained parameters on the task's evaluation stories.
_ComparisonTrain = Callable[
    [int, float],
    tuple[fhm.ControllerParams, results_io.TrainingRecord, list[results_io.CellResult]],
]
_ComparisonEvaluate = Callable[[int, fhm.ControllerParams], list[results_io.CellResult]]


def _possession_comparison(
    spec: registry.ExperimentSpec,
) -> tuple[_ComparisonTrain, _ComparisonEvaluate]:
    """REINFORCE on possession's gate, with a dictionary in the store's place.

    Validation is the dictionary's accuracy on the validation stories, checked every
    250 steps, with the best parameters kept. It is also recorded at FHM's own training
    steps and at the run's last step. Evaluation is the same dictionary's accuracy on
    every grid cell and its twin.
    """
    pools = tasks.possession.build_concept_pools(seed=0)

    def train(
        seed: int, rate: float
    ) -> tuple[fhm.ControllerParams, results_io.TrainingRecord, list[results_io.CellResult]]:
        model = train_eval.possession.build_possession_model(seed=seed)
        validation_stories = _comparison_validation(pools, seed)
        rule = budget.BudgetRule(
            spec.envelope_steps,
            lambda p: train_eval.possession.evaluate_dictionary(
                p, model, validation_stories, _POSSESSION_BUDGET
            ),
            keep_best=True,
            n_validation=len(validation_stories),
            record_at=(_REINFORCE_EARLY_CHECK, spec.envelope_steps),
        )
        train_eval.possession.train_reinforce_controller(
            pools, model, seed, rule.cap, rate, on_check=rule
        )
        params = cast("fhm.ControllerParams", rule.best_params)
        extra = [
            *rule.cells,
            results_io.CellResult("best", "validation", rule.best, len(validation_stories)),
        ]
        n_parameters = int(params.weight.size) + int(params.bias.size)
        return params, rule.record(n_parameters), extra

    def evaluate(seed: int, params: fhm.ControllerParams) -> list[results_io.CellResult]:
        model = train_eval.possession.build_possession_model(seed=seed)
        cells: list[results_io.CellResult] = []
        grids = [
            (tasks.possession.POSSESSION_GRID_CELLS, tasks.possession.eval_stories),
            (
                tasks.possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS,
                tasks.possession.eval_stories_train_concepts,
            ),
        ]
        for cell_tuple, stories_of in grids:
            for cell in cell_tuple:
                accuracy = train_eval.possession.evaluate_dictionary(
                    params, model, stories_of(cell, pools), _POSSESSION_BUDGET
                )
                cells.append(
                    results_io.CellResult(cell.name, "restricted", accuracy, cell.n_stories)
                )
        return cells

    return train, evaluate


def _clutrr_comparison(
    spec: registry.ExperimentSpec,
) -> tuple[_ComparisonTrain, _ComparisonEvaluate]:
    """REINFORCE on CLUTRR's offset controller, with a dictionary in the store's place.

    The conditions are FHM's on the count: offsets -9 to +9 and no path given, every
    filed fact sampling its own offset
    (:func:`train_eval.clutrr.train_reinforce_count_scan`). Validation is the
    length-weighted accuracy of the dictionary executing the controller's hard offsets
    on the validation split, checked every 250 steps, with the best parameters
    kept; it is also recorded at step 5,000 (FHM's budget) and at the last step.
    The test grid is the same dictionary's accuracy per length.
    """
    data = _clutrr_data()

    def validation_of(params: fhm.ControllerParams, model: train_eval.clutrr.ClutrrModel) -> float:
        return _length_weighted_mean(
            train_eval.clutrr.evaluate_count_scan_dictionary_by_length(
                params, model, list(data.validation)
            ),
            data.validation,
        )

    def train(
        seed: int, rate: float
    ) -> tuple[fhm.ControllerParams, results_io.TrainingRecord, list[results_io.CellResult]]:
        model = train_eval.clutrr.build_count_scan_model(seed=seed, n_relations=len(data.relations))
        rule = budget.BudgetRule(
            spec.envelope_steps,
            lambda p: validation_of(p, model),
            keep_best=True,
            n_validation=len(data.validation),
            record_at=(train_eval.clutrr.CLUTRR_SCAN_STEPS, spec.envelope_steps),
        )
        train_eval.clutrr.train_reinforce_count_scan(
            data, model, seed, rule.cap, rate, on_check=rule
        )
        params = cast("fhm.ControllerParams", rule.best_params)
        extra = [
            *rule.cells,
            results_io.CellResult("best", "validation", rule.best, len(data.validation)),
        ]
        n_parameters = int(params.weight.size) + int(params.bias.size)
        return params, rule.record(n_parameters), extra

    def evaluate(seed: int, params: fhm.ControllerParams) -> list[results_io.CellResult]:
        model = train_eval.clutrr.build_count_scan_model(seed=seed, n_relations=len(data.relations))
        report = train_eval.clutrr.evaluate_count_scan_dictionary_by_length(
            params, model, list(data.test)
        )
        counts: dict[int, int] = {}
        for story in data.test:
            counts[story.length] = counts.get(story.length, 0) + 1
        return [
            results_io.CellResult(f"length{h}", "restricted", accuracy, counts[h])
            for h, accuracy in report.items()
        ]

    return train, evaluate


def run_comparison(
    spec: registry.ExperimentSpec, store: results_io.ResultsStore, seeds: int
) -> None:
    """Run REINFORCE on one task: its learning rates on seed 0, then its final seeds.

    Each rate in ``spec.rates`` trains seed 0, and the rate with the best validation
    is kept. When rates tie there, every tied rate trains the final seeds, and
    :func:`experiments.results_io.reported_rate` reports the one with the best mean
    validation over them. The final seeds
    are scored on the task's test grid. Recorded runs are skipped, so an
    interrupted sweep resumes.

    Args:
        spec: the experiment, of kind ``comparison``.
        store: the results store.
        seeds: final-stage seeds.
    """
    tasks = {"possession": _possession_comparison, "clutrr-count": _clutrr_comparison}
    train, evaluate = tasks[spec.task](spec)
    for rate in spec.rates:
        key = results_io.RunKey(spec.name, "select", 0, rate)
        if store.completed(key):
            continue
        started = time.time()
        _params, record, extra = train(0, rate)
        store.record_training(key, record)
        store.record_cells(key, extra)
        print(
            f"[select] {spec.name} lr {rate:g} val {record.best_validation * 100:.1f}% "
            f"({time.time() - started:.0f}s)"
        )
    for chosen in results_io.tied_selection(store, spec.name):
        rate = chosen.key.learning_rate
        for seed in range(seeds):
            key = results_io.RunKey(spec.name, "final", seed, rate)
            if store.completed(key):
                print(f"[skip] {spec.name} seed {seed} lr {rate:g} (already recorded)")
                continue
            started = time.time()
            params, record, extra = train(seed, rate)
            store.record_training(key, record)
            store.record_cells(key, [*extra, *evaluate(seed, params)])
            print(
                f"[done] {spec.name} seed {seed} lr {rate:g} "
                f"val {record.best_validation * 100:.1f}% ({time.time() - started:.0f}s)"
            )
    print(f"[reported] {spec.name} lr {results_io.reported_rate(store, spec.name):g}")
