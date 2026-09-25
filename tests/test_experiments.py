"""Tests for the experiment registry, results store, runners, and batched evaluation.

The tests check the experiment names and their selection, planning and status, the results
store's round trip and resume, the baseline adapters and trainers, and that the batched
evaluators agree with the one-at-a-time metrics.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import baseline_support
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import optax  # pyright: ignore[reportMissingTypeStubs]
import pytest

import fhm
import tasks.clutrr
import tasks.possession
import train_eval.clutrr
import train_eval.possession
from baselines import common, transformer
from experiments import (
    baseline_runners,
    budget,
    evaluation,
    matrix,
    registry,
    results_io,
    runners,
)

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def test_registry_names_are_exactly_the_paper_vocabulary() -> None:
    """Check that the registry holds exactly these experiment names, with no duplicates."""
    names = {spec.name for spec in registry.EXPERIMENTS}
    expected = {
        "possession/fhm",
        "possession/reinforce",
        "possession/text-transformer",
        "possession/event-transformer",
        "possession/event-transformer-randomized-positions",
        "possession/deltanet",
        "possession/lstm",
        "clutrr-count/fhm",
        "clutrr-count/reinforce",
        "clutrr-count/transformer",
        "clutrr-label/fhm",
        "clutrr-label/transformer",
        "ablations/additive-store",
        "ablations/soft-controller",
        "ablations/non-unit-keys",
        "ablations/capacity-mismatch",
    }
    assert names == expected
    assert len(registry.EXPERIMENTS) == len(names)  # no duplicates


def test_selection_resolves_names_globs_and_rejects_unknowns() -> None:
    """Check that selection resolves names and globs and rejects unknown patterns.

    An exact name selects one experiment, a glob selects a task or one model across
    tasks, two names select two experiments, and an unknown pattern raises.
    """
    one = matrix.select_experiments(["possession/text-transformer"])
    assert [spec.name for spec in one] == ["possession/text-transformer"]

    task = matrix.select_experiments(["possession/*"])
    assert {spec.name for spec in task} == {
        spec.name for spec in registry.EXPERIMENTS if spec.task == "possession"
    }

    across = matrix.select_experiments(["*/fhm"])
    assert {spec.task for spec in across} == {
        "possession",
        "clutrr-count",
        "clutrr-label",
    }

    both = matrix.select_experiments(["possession/text-transformer", "clutrr-count/transformer"])
    assert len(both) == 2

    with pytest.raises(ValueError, match="no experiment matches"):
        matrix.select_experiments(["possession/gpt"])


def test_dry_run_plans_without_executing() -> None:
    """Check that a dry-run plan lists the selected work with projected durations.

    One experiment plans a selection and a final stage with positive estimates, and the
    full matrix projects between 5 and 100 hours.
    """
    plan = matrix.build_plan(matrix.select_experiments(["possession/text-transformer"]), seeds=5)
    assert all(entry.experiment == "possession/text-transformer" for entry in plan)
    stages = {entry.stage for entry in plan}
    assert stages == {"select", "final"}
    assert sum(entry.estimated_seconds for entry in plan) > 0

    everything = matrix.build_plan(matrix.select_experiments(["--all"]), seeds=5)
    total_hours = sum(entry.estimated_seconds for entry in everything) / 3600
    assert 5 < total_hours < 100


def test_results_store_round_trips_and_resumes(tmp_path: pathlib.Path) -> None:
    """The results store appends, reads back, and skips completed work.

    A training record marks its (experiment, stage, seed, lr) key as
    complete. Evaluation rows round-trip with their values intact, and
    re-appending an already-complete key is rejected so a resumed matrix
    cannot duplicate rows.
    """
    store = results_io.ResultsStore(tmp_path)
    key = results_io.RunKey(
        experiment="possession/text-transformer", stage="final", seed=3, learning_rate=1e-3
    )
    assert not store.completed(key)

    store.record_training(
        key,
        results_io.TrainingRecord(
            steps_trained=1200,
            best_validation=0.98,
            stop_step=900,
            n_parameters=4_300_000,
            tokens_seen=1_200 * 128 * 272,
            fit_passed=True,
        ),
    )
    assert store.completed(key)

    store.record_cells(
        key,
        [
            results_io.CellResult(cell="deep40-scale100", metric="restricted", value=0.31, n=300),
            results_io.CellResult(cell="deep40-scale100", metric="unrestricted", value=0.22, n=300),
        ],
    )
    rows = store.read_cells()
    assert len(rows) == 2
    assert rows[0].experiment == "possession/text-transformer"
    assert rows[0].value == 0.31
    assert rows[1].metric == "unrestricted"

    training = store.read_training()
    assert len(training) == 1
    assert training[0].key == key
    assert training[0].record.best_validation == 0.98
    assert training[0].record.fit_passed is True

    with pytest.raises(ValueError, match="already recorded"):
        store.record_training(
            key,
            results_io.TrainingRecord(
                steps_trained=1,
                best_validation=0.0,
                stop_step=1,
                n_parameters=1,
                tokens_seen=1,
                fit_passed=False,
            ),
        )


def _tiny_transformer() -> tuple[common.ApplyFn, transformer.TransformerParams]:
    """A one-layer decoder on the fp32 reference attention path, small enough for CPU tests."""
    config = transformer.TransformerConfig(
        vocab=common.VOCAB, n_layers=1, d_model=64, n_heads=2, attention="reference"
    )
    return transformer.bind_config(config), transformer.init_transformer(config, seed=0)


def _tiny_model_and_examples() -> tuple[
    common.ApplyFn, transformer.TransformerParams, list[tasks.TextExample], list[list[str]]
]:
    pools = tasks.possession.build_concept_pools(seed=0)
    rng = random.Random(21)
    examples = [
        tasks.possession.text_view(
            tasks.possession.possession_story(rng, pools.train_people, pools.train_items, 2, 3),
            pools,
        )
        for _ in range(12)
    ]
    apply, params = _tiny_transformer()
    candidates = [
        [
            example.answer,
            *[pools.people[p] for p in pools.train_people if pools.people[p] != example.answer][:3],
        ]
        for example in examples
    ]
    return apply, params, examples, candidates


def test_shared_pass_scoring_and_generation_agree_with_the_slow_metrics() -> None:
    """Check that scoring and decoding in one shared pass match the one-at-a-time metrics.

    The model is trained first, so most greedy answers are proved by the scoring pass and
    the rest are decoded step by step; a budget shorter than some names checks the
    truncated case too.
    """
    apply, params, examples, candidates = _tiny_model_and_examples()
    pad_to = max(len(example.text) for example in examples) + 1
    batch = common.batch_examples(examples, pad_to)
    params, _losses = baseline_support.train_lm(
        apply, params, iter(lambda: batch, None), n_steps=600, learning_rate=3e-3
    )
    prefixes = [example.text[: example.answer_start] for example in examples]
    for max_len in (8, 3):
        picks, answers = evaluation.rank_and_generate_batched(
            apply, params, prefixes, candidates, max_len, batch_size=8
        )
        assert picks == [
            baseline_support.score_candidates(apply, params, prefix, options)
            for prefix, options in zip(prefixes, candidates, strict=True)
        ]
        assert answers == [
            baseline_support.generate_answer(apply, params, prefix, max_len=max_len)
            for prefix in prefixes
        ]


def test_passes_keep_every_question_whole_within_the_memory_budget() -> None:
    """Check the pass plan: each question once and whole, widths covering it, cost bounded.

    A pass's rows times its width stays within the budget (``batch_size`` rows at the
    widest width), unless a single question alone needs more.
    """
    rng = np.random.default_rng(0)
    lengths = [int(n) for n in rng.integers(5, 3_000, size=300)]
    sizes = [int(n) for n in rng.integers(1, 6, size=300)]
    batch_size = 32
    budget = batch_size * evaluation.round_up_width(max(lengths))
    plan = evaluation.plan_passes(lengths, sizes, batch_size)
    seen = sorted(index for groups, _width, _rows in plan for index in groups)
    assert seen == list(range(300))
    for groups, width, rows in plan:
        assert width % evaluation.WIDTH_STEP == 0
        assert all(lengths[index] <= width for index in groups)
        assert sum(sizes[index] for index in groups) <= rows
        assert rows & (rows - 1) == 0
        assert rows * width <= budget or len(groups) == 1


@pytest.mark.slow
def test_matrix_runs_a_memory_experiment_end_to_end(tmp_path: pathlib.Path) -> None:
    """Check that one seed of the memory's net-generation experiment trains and is recorded.

    The store marks the run complete and holds, per story length from two to ten, one
    restricted row and one dictionary row, the two equal in every cell. The run trains
    in whole budgets of 5,000 steps. Running it again adds no rows. Accuracy is not
    asserted: its outcome is the experiment's.
    """
    specs = matrix.select_experiments(["clutrr-count/fhm"])
    matrix.execute(specs, seeds=1, results=str(tmp_path))

    store = results_io.ResultsStore(tmp_path)
    cells = store.read_cells()
    lengths = {f"length{h}" for h in range(2, 11)}
    by_metric: dict[str, dict[str, float]] = {}
    for row in cells:
        by_metric.setdefault(row.metric, {})[row.cell] = row.value
    assert set(by_metric["restricted"]) == lengths
    assert by_metric["dictionary"] == by_metric["restricted"]
    assert set(by_metric) == {"restricted", "dictionary"}

    key = results_io.RunKey("clutrr-count/fhm", "final", 0, 3e-3)
    assert store.completed(key)
    record = next(row.record for row in store.read_training() if row.key == key)
    assert record.steps_trained % train_eval.clutrr.CLUTRR_SCAN_STEPS == 0

    matrix.execute(specs, seeds=1, results=str(tmp_path))
    assert len(store.read_cells()) == len(cells)  # nothing duplicated


def test_task_adapters_are_well_formed() -> None:
    """Check that every baseline adapter produces well-formed batches and grid cells.

    The training pad is a multiple of eight and sets the training batch width, the training
    and validation batches have supervised positions, and the grid has at least six cells.
    In the first cell, prefixes, candidate lists, and gold answers align, and each sampled
    gold is among its candidates. CLUTRR adapters are skipped when the corpus is absent.
    """
    corpus = tasks.clutrr.clutrr_data_dir() is not None
    for spec in registry.EXPERIMENTS:
        if spec.kind != "baseline" or (spec.task != "possession" and not corpus):
            continue
        task = spec.name
        adapter = baseline_runners.adapter_for(spec)
        assert adapter.pad_to % 8 == 0, task
        batch = next(adapter.train_batches(0))
        assert batch.ids.shape[1] == adapter.pad_to
        assert float(batch.weights.sum()) > 0

        validation = adapter.validation_batch()
        assert float(validation.weights.sum()) > 0

        cells = adapter.grid()
        assert len(cells) >= 6, task
        first = cells[0]
        assert len(first.prefixes) == len(first.candidates) == len(first.golds)
        for prefix, options, gold in zip(
            first.prefixes[:5], first.candidates[:5], first.golds[:5], strict=True
        ):
            assert prefix
            assert gold
            assert gold in options, task


def test_the_trainer_trains_its_whole_budget_and_keeps_the_best_model() -> None:
    """The trainer runs every step of its budget and returns the best-validation parameters.

    On the tiny memorization set validation saturates; the trainer reports the
    check at which it last improved and returns parameters that score it.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    rng = random.Random(31)
    examples = [
        tasks.possession.text_view(
            tasks.possession.possession_story(rng, pools.train_people, pools.train_items, 2, 4),
            pools,
        )
        for _ in range(16)
    ]
    pad_to = max(len(example.text) for example in examples) + 1
    batch = common.batch_examples(examples, pad_to)
    apply, params = _tiny_transformer()

    best, info = baseline_runners.train_model(
        apply,
        params,
        iter(lambda: batch, None),
        envelope_steps=800,
        learning_rate=3e-3,
        validation_batch=batch,
        check_every=100,
    )
    assert info.steps_trained == 800
    assert info.best_validation == 1.0
    assert info.stop_step <= info.steps_trained
    final_accuracy = baseline_runners.teacher_forced_accuracy(apply, best, batch)
    assert final_accuracy == 1.0


def test_baseline_orchestration_selects_the_best_rate_and_resumes(
    tmp_path: pathlib.Path,
) -> None:
    """CLUTRR's transformer under the protocol: selection, finals, and resumability.

    With an injected trainer whose validation depends only on the rate, the
    orchestrator must record one selection row per rate, each trained for the
    whole selection budget with no early stopping; choose the best rate; run every
    final seed at it for the final-budget rule's steps with cells recorded; and on a
    second invocation skip everything without duplicating a row.
    """
    spec = next(s for s in registry.EXPERIMENTS if s.name == "clutrr-count/transformer")
    assert spec.select_steps == spec.envelope_steps
    assert baseline_runners.VALIDATION_STORIES[spec.task] == 2_020
    store = results_io.ResultsStore(tmp_path)
    quality = {1e-4: 0.30, 3e-4: 0.60, 1e-3: 0.99, 3e-3: 0.75}
    trained: list[tuple[str, int, float, int]] = []

    def fake_train(
        seed: int, learning_rate: float, budget: int, chunk: int
    ) -> tuple[object, results_io.TrainingRecord]:
        trained.append((spec.name, seed, learning_rate, budget))
        fits = quality[learning_rate] >= baseline_runners.FIT_FLOOR
        return None, results_io.TrainingRecord(
            steps_trained=budget,
            best_validation=quality[learning_rate],
            stop_step=budget,
            n_parameters=7,
            tokens_seen=budget,
            fit_passed=fits,
            first_fit_step=400 if fits else 0,
        )

    def fake_evaluate(model: object) -> list[results_io.CellResult]:
        del model
        return [results_io.CellResult("cellA", "restricted", 0.5, 10)]

    baseline_runners.run_baseline(
        spec, store, seeds=2, train_fn=fake_train, evaluate_fn=fake_evaluate
    )
    training = store.read_training()
    select_rows = [t for t in training if t.key.stage == "select"]
    final_rows = [t for t in training if t.key.stage == "final"]
    assert {t.key.learning_rate for t in select_rows} == set(registry.LEARNING_RATES)
    assert all(t.key.learning_rate == 1e-3 for t in final_rows)  # the best rate
    assert len(final_rows) == 2
    budgets = {(stage_seed, rate): budget for _, stage_seed, rate, budget in trained}
    assert budgets[(0, 3e-3)] == spec.select_steps
    assert budgets[(1, 1e-3)] == max(registry.FINAL_MIN_STEPS, 2 * 400)
    cells = store.read_cells()
    assert len(cells) == 2  # one evaluated cell per final seed
    assert all(row.stage == "final" for row in cells)

    before = len(trained)
    baseline_runners.run_baseline(
        spec, store, seeds=2, train_fn=fake_train, evaluate_fn=fake_evaluate
    )
    assert len(trained) == before  # nothing re-trained
    assert len(store.read_training()) == len(training)


def test_status_reports_progress_against_the_full_plan(tmp_path: pathlib.Path) -> None:
    """The status view shows per-experiment stage counts and the overall tally.

    Progress is derived by crossing the registry's full plan with the
    training manifest. Partially complete stages show their fraction,
    finished experiments show full counts, and the footer tallies runs
    complete against the whole matrix.
    """
    store = results_io.ResultsStore(tmp_path)
    store.record_training(
        results_io.RunKey("possession/text-transformer", "select", 0, 1e-4),
        results_io.TrainingRecord(100, 0.9, 80, 10, 100, fit_passed=False),
    )
    for seed in range(2):
        store.record_training(
            results_io.RunKey("possession/text-transformer", "final", seed, 1e-4),
            results_io.TrainingRecord(100, 0.99, 80, 10, 100, fit_passed=True),
        )
    for seed in range(5):
        store.record_training(
            results_io.RunKey("clutrr-count/fhm", "final", seed, 3e-3),
            results_io.TrainingRecord(3000, 1.0, 3000, 1026, 3000, fit_passed=True),
        )

    text = matrix.format_status(store)
    assert "select 1/2" in text  # text tries two rates before its fallback
    assert "final 2/5" in text
    assert "final 5/5" in text
    expected = sum(
        entry.runs for entry in matrix.build_plan(list(registry.EXPERIMENTS), registry.FINAL_SEEDS)
    )
    assert f"runs complete: 8/{expected}" in text
    assert "projected remaining" in text


def test_adapters_carry_the_twin_grids() -> None:
    """Both possession views' grids hold the train-concept twins beside the held-out cells."""
    for model in ("text-transformer", "event-transformer"):
        spec = next(s for s in registry.EXPERIMENTS if s.name == f"possession/{model}")
        cells = baseline_runners.adapter_for(spec).grid()
        names = {cell.name for cell in cells}
        assert "d40-i100" in names, model
        assert "d40-i100-train" in names, model
        assert len(cells) == 2 * len(tasks.possession.POSSESSION_GRID_CELLS)


def test_the_protocol_selects_without_early_stopping_and_sizes_finals_by_the_rule(
    tmp_path: pathlib.Path,
) -> None:
    """The possession protocol: full selection budgets, the fallback rate, the final-budget rule.

    Text tries 1e-4 and 3e-4 for the whole selection budget; when neither reaches the fit
    floor, it tries 1e-3. The final seeds train at the fitted rate for twice the steps its
    selection run needed to first reach the floor, at least the least final budget. The
    randomized-position model trains only the rate its rotary counterpart selected. A model
    whose selected run never reaches the floor gets no final seeds.
    """
    store = results_io.ResultsStore(tmp_path)
    by_name = {s.name: s for s in registry.EXPERIMENTS}
    rope = by_name["possession/text-transformer"]
    events = by_name["possession/event-transformer"]
    randpos = by_name["possession/event-transformer-randomized-positions"]
    lstm = by_name["possession/lstm"]
    assert rope.rates == (1e-4, 3e-4)
    assert rope.fallback_rates == (1e-3,)
    first_fit = {1e-4: 0, 3e-4: 0, 1e-3: 7_250}
    trained: list[tuple[str, int, float, int]] = []

    def trainer(
        name: str, fits: bool
    ) -> Callable[[int, float, int, int], tuple[object, results_io.TrainingRecord]]:
        def fake_train(
            seed: int, learning_rate: float, budget: int, chunk: int
        ) -> tuple[object, results_io.TrainingRecord]:
            trained.append((name, seed, learning_rate, budget))
            step = first_fit[learning_rate] if fits else 0
            return None, results_io.TrainingRecord(
                steps_trained=budget,
                best_validation=0.97 if step else 0.6 + learning_rate,
                stop_step=budget,
                n_parameters=7,
                tokens_seen=budget,
                fit_passed=bool(step),
                first_fit_step=step,
            )

        return fake_train

    def fake_evaluate(model: object) -> list[results_io.CellResult]:
        del model
        return [results_io.CellResult("cellA", "restricted", 0.5, 10)]

    baseline_runners.run_baseline(
        rope, store, seeds=2, train_fn=trainer(rope.name, True), evaluate_fn=fake_evaluate
    )
    rope_runs = [(seed, rate, budget) for name, seed, rate, budget in trained if name == rope.name]
    assert rope_runs[:3] == [(0, 1e-4, 20_000), (0, 3e-4, 20_000), (0, 1e-3, 20_000)]
    assert rope_runs[3:] == [(0, 1e-3, 14_500), (1, 1e-3, 14_500)]

    baseline_runners.run_baseline(
        events, store, seeds=1, train_fn=trainer(events.name, True), evaluate_fn=fake_evaluate
    )
    baseline_runners.run_baseline(
        randpos, store, seeds=1, train_fn=trainer(randpos.name, True), evaluate_fn=fake_evaluate
    )
    randpos_runs = [(seed, rate) for name, seed, rate, _ in trained if name == randpos.name]
    assert randpos_runs == [(0, 1e-3), (0, 1e-3)]

    baseline_runners.run_baseline(
        lstm, store, seeds=2, train_fn=trainer(lstm.name, False), evaluate_fn=fake_evaluate
    )
    finals = [
        row
        for row in store.read_training()
        if row.key.experiment == lstm.name and row.key.stage == "final"
    ]
    assert finals == []


def _scripted_trainer(
    validation: Callable[[float, int], tuple[float, int]],
    trained: list[tuple[int, float, int, int]],
) -> Callable[[int, float, int, int], tuple[object, results_io.TrainingRecord]]:
    """A fake trainer whose best validation and first fit step are ``validation(rate, budget)``."""

    def fake_train(
        seed: int, learning_rate: float, budget: int, chunk: int
    ) -> tuple[object, results_io.TrainingRecord]:
        trained.append((seed, learning_rate, budget, chunk))
        best, first_fit = validation(learning_rate, budget)
        return None, results_io.TrainingRecord(
            steps_trained=budget,
            best_validation=best,
            stop_step=budget,
            n_parameters=7,
            tokens_seen=budget,
            fit_passed=best >= baseline_runners.FIT_FLOOR,
            first_fit_step=first_fit,
        )

    return fake_train


def _no_cells(model: object) -> list[results_io.CellResult]:
    del model
    return [results_io.CellResult("cellA", "restricted", 0.5, 10)]


def test_the_budget_rule_extends_an_unfit_cosine_run_until_it_fits(
    tmp_path: pathlib.Path,
) -> None:
    """A cosine-schedule model that hasn't fit reruns at 2, then 3 budgets; it fits at 3.

    The finals then train for the fitting run's schedule, three budgets, not twice its
    first-fit step.
    """
    spec = next(s for s in registry.EXPERIMENTS if s.name == "possession/deltanet")
    spec = spec._replace(rates=(1e-3,))
    budget = spec.select_steps
    curve = {budget: (0.90, 0), 2 * budget: (0.93, 0), 3 * budget: (0.96, 50_000)}
    final = (0.97, 50_000)  # any other budget is a final seed
    trained: list[tuple[int, float, int, int]] = []
    store = results_io.ResultsStore(tmp_path)
    baseline_runners.run_baseline(
        spec,
        store,
        seeds=2,
        train_fn=_scripted_trainer(lambda _rate, steps: curve.get(steps, final), trained),
        evaluate_fn=_no_cells,
    )
    assert trained == [
        (0, 1e-3, budget, 0),
        (0, 1e-3, 2 * budget, 0),
        (0, 1e-3, 3 * budget, 0),
        (0, 1e-3, 3 * budget, 0),
        (1, 1e-3, 3 * budget, 0),
    ]
    stages = [row.key.stage for row in store.read_training()]
    assert stages == ["select", "extend-x2", "extend-x3", "final", "final"]


def test_the_budget_rule_stops_a_flat_run_and_trains_no_finals(tmp_path: pathlib.Path) -> None:
    """A run whose next budget adds less than a point is flat: it stops, with no finals."""
    spec = next(s for s in registry.EXPERIMENTS if s.name == "possession/deltanet")
    spec = spec._replace(rates=(1e-3,))
    budget = spec.select_steps
    curve = {budget: (0.900, 0), 2 * budget: (0.909, 0)}
    trained: list[tuple[int, float, int, int]] = []
    store = results_io.ResultsStore(tmp_path)
    baseline_runners.run_baseline(
        spec,
        store,
        seeds=2,
        train_fn=_scripted_trainer(lambda _rate, steps: curve[steps], trained),
        evaluate_fn=_no_cells,
    )
    assert [steps for _seed, _rate, steps, _chunk in trained] == [budget, 2 * budget]


def test_the_budget_rule_continues_a_constant_rate_run_in_chunks(tmp_path: pathlib.Path) -> None:
    """Under a constant rate, one run to the cap with the chunk set, then finals at its steps."""
    spec = next(s for s in registry.EXPERIMENTS if s.name == "possession/event-transformer")
    spec = spec._replace(rates=(1e-4,), constant_rate=True)
    budget = spec.select_steps
    curve = {budget: (0.926, 0), registry.BUDGET_CAP * budget: (0.96, 34_750)}
    final = (0.97, 34_750)
    trained: list[tuple[int, float, int, int]] = []
    store = results_io.ResultsStore(tmp_path)
    baseline_runners.run_baseline(
        spec,
        store,
        seeds=1,
        train_fn=_scripted_trainer(lambda _rate, steps: curve.get(steps, final), trained),
        evaluate_fn=_no_cells,
    )
    assert trained == [
        (0, 1e-4, budget, 0),
        (0, 1e-4, registry.BUDGET_CAP * budget, budget),
        (0, 1e-4, registry.BUDGET_CAP * budget, 0),
    ]


def test_the_tie_rule_trains_every_tied_rate_and_reports_the_best_mean(
    tmp_path: pathlib.Path,
) -> None:
    """Rates tied on seed 0 all train the finals; the best mean final validation is reported.

    A further tie goes to the smaller rate.
    """
    spec = next(s for s in registry.EXPERIMENTS if s.name == "possession/deltanet")
    spec = spec._replace(rates=(1e-4, 3e-4, 1e-3))
    budget = spec.select_steps
    finals = {1e-4: 0.97, 3e-4: 0.99, 1e-3: 0.99}

    def validation(rate: float, steps: int) -> tuple[float, int]:
        if steps == budget:
            return (1.0, 4_000) if rate in (3e-4, 1e-3) else (0.98, 6_000)
        return finals[rate], 4_000

    trained: list[tuple[int, float, int, int]] = []
    store = results_io.ResultsStore(tmp_path)
    baseline_runners.run_baseline(
        spec, store, seeds=2, train_fn=_scripted_trainer(validation, trained), evaluate_fn=_no_cells
    )
    final_rates = [rate for _seed, rate, steps, _chunk in trained if steps != budget]
    assert final_rates == [3e-4, 3e-4, 1e-3, 1e-3]
    assert results_io.reported_rate(store, spec.name) == 3e-4
    finals[3e-4] = 0.98
    store_two = results_io.ResultsStore(tmp_path / "two")
    baseline_runners.run_baseline(
        spec,
        store_two,
        seeds=2,
        train_fn=_scripted_trainer(validation, []),
        evaluate_fn=_no_cells,
    )
    assert results_io.reported_rate(store_two, spec.name) == 1e-3


def test_the_trainer_stops_at_a_chunk_once_the_run_fits_or_goes_flat() -> None:
    """With a chunk set, training stops at the first chunk end where it has fit or gained < 1 point.

    A validation set no model can pass stays at 0: the first chunk counts as progress from
    nothing, the second adds nothing, so the run stops after two chunks. A validation set
    with nothing to score passes at the first check, so the run stops after one.
    """
    apply, params, examples, _ = _tiny_model_and_examples()
    pad_to = max(len(example.text) for example in examples) + 1
    batch = common.batch_examples(examples, pad_to)
    impossible = batch._replace(
        targets=jnp.where(batch.weights > 0, common.VOCAB, batch.targets).astype(jnp.int32)
    )
    trivial = batch._replace(weights=jnp.zeros_like(batch.weights))
    for validation, steps, first_fit in ((impossible, 100, 0), (trivial, 50, 10)):
        _params, info = baseline_runners.train_model(
            apply,
            params,
            iter(lambda: batch, None),
            1_000,
            1e-3,
            validation,
            check_every=10,
            constant_rate=True,
            chunk=50,
        )
        assert info.steps_trained == steps
        assert info.first_fit_step == first_fit


def test_a_comparison_model_sweeps_its_rates_then_trains_its_final_seeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dictionary-REINFORCE model, shortened: one selection row per rate, then final seeds.

    The final seed is recorded with its validation and the grid's restricted readout on
    every cell and its twin, and a second invocation trains nothing again. The budget
    rule's cap is pinned to one budget, so the shortened runs stay short.
    """
    monkeypatch.setattr(registry, "BUDGET_CAP", 1)
    spec = next(s for s in registry.EXPERIMENTS if s.name == "possession/reinforce")
    assert spec.kind == "comparison"
    assert spec.rates == registry.COMPARISON_RATES
    short = spec._replace(envelope_steps=500, select_steps=500, rates=(1e-3, 2e-2))
    store = results_io.ResultsStore(tmp_path)
    runners.run_comparison(short, store, seeds=1)
    training = store.read_training()
    assert {(t.key.stage, t.key.learning_rate) for t in training if t.key.stage == "select"} == {
        ("select", 1e-3),
        ("select", 2e-2),
    }
    finals = [t for t in training if t.key.stage == "final"]
    tied = results_io.tied_selection(store, short.name)
    assert [t.key.learning_rate for t in finals] == [row.key.learning_rate for row in tied]
    assert results_io.reported_rate(store, short.name) in {t.key.learning_rate for t in finals}
    cells = [c for c in store.read_cells() if c.stage == "final"]
    restricted = [c for c in cells if c.metric == "restricted"]
    assert len(restricted) == len(finals) * 2 * len(tasks.possession.POSSESSION_GRID_CELLS)
    assert any(c.metric == "validation" for c in cells)
    runners.run_comparison(short, store, seeds=1)
    assert len(store.read_training()) == len(training)


def test_a_results_file_written_under_an_older_header_is_migrated(tmp_path: pathlib.Path) -> None:
    """Appending to a file that predates the first-fit column rewrites it under the new header.

    The older row takes the column's default, the new row keeps its value, and both read back.
    """
    path = tmp_path / "training.csv"
    path.write_text(
        "experiment,stage,seed,learning_rate,steps_trained,best_validation,stop_step,"
        "n_parameters,tokens_seen,fit_passed\n"
        "possession/fhm,final,0,0.005,3000,1.0,3000,1026,3000,True\n"
    )
    store = results_io.ResultsStore(tmp_path)
    store.record_training(
        results_io.RunKey("possession/text-transformer", "select", 0, 1e-4),
        results_io.TrainingRecord(
            20_000, 0.99, 15_000, 7, 1, fit_passed=True, first_fit_step=11_000
        ),
    )
    rows = store.read_training()
    assert [row.record.first_fit_step for row in rows] == [0, 11_000]
    assert path.read_text().splitlines()[0].endswith(",first_fit_step")


def test_the_learning_rate_schedule_warms_up_then_decays_or_holds() -> None:
    """Both schedules warm up linearly over 100 steps; cosine ends near zero, constant holds."""
    cosine = baseline_runners.learning_rate_schedule(1e-4, 20_000)
    constant = baseline_runners.learning_rate_schedule(1e-4, 20_000, constant=True)

    def at(schedule: optax.Schedule, steps: list[int]) -> npt.NDArray[np.float64]:
        return np.asarray([np.asarray(schedule(step)) for step in steps], dtype=np.float64)

    for schedule in (cosine, constant):
        np.testing.assert_allclose(at(schedule, [0, 50, 100]), [0.0, 5e-5, 1e-4], rtol=1e-6)
    np.testing.assert_allclose(at(cosine, [10_050, 20_000]), [5e-5, 0.0], rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(at(constant, [10_050, 20_000]), [1e-4, 1e-4], rtol=1e-6)


def test_the_clutrr_comparison_model_records_its_sweep_and_its_length_grid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REINFORCE on CLUTRR, shortened: a selection row, a final seed, one test cell per length."""
    monkeypatch.setattr(registry, "BUDGET_CAP", 1)
    spec = next(s for s in registry.EXPERIMENTS if s.name == "clutrr-count/reinforce")
    assert spec.kind == "comparison"
    short = spec._replace(envelope_steps=500, select_steps=500, rates=(2e-2,))
    store = results_io.ResultsStore(tmp_path)
    runners.run_comparison(short, store, seeds=1)
    training = store.read_training()
    assert [(t.key.stage, t.key.learning_rate) for t in training] == [
        ("select", 2e-2),
        ("final", 2e-2),
    ]
    finals = [c for c in store.read_cells() if c.stage == "final" and c.metric == "restricted"]
    assert sorted(c.cell for c in finals) == sorted(f"length{h}" for h in range(2, 11))


def _scripted_rule(
    scores: list[float], *, keep_best: bool
) -> tuple[list[bool], budget.BudgetRule, dict[int, fhm.ControllerParams]]:
    """Feed scripted validation scores to a rule with a 1,000-step budget, a check every 250."""
    feed = iter(scores)
    rule = budget.BudgetRule(
        1_000, lambda _params: next(feed), keep_best=keep_best, n_validation=10, record_at=(1_000,)
    )
    stops: list[bool] = []
    params_at: dict[int, fhm.ControllerParams] = {}
    for step in range(250, 250 * len(scores) + 1, 250):
        params_at[step] = fhm.init_controller(n_options=2, n_bins=4, seed=step)
        stops.append(rule(step, params_at[step]))
        if stops[-1]:
            break
    return stops, rule, params_at


def test_the_fhm_side_budget_rule_stops_on_fit_or_flat_and_records_the_kept_parameters() -> None:
    """The rule as the FHM-side trainers see it.

    A model keeping its final parameters stops at a chunk end once those parameters are
    at the floor; one keeping its best stops once any check has been. A chunk that adds
    less than a point is flat. A chunk that adds exactly a point is not.
    """
    stops, rule, _ = _scripted_rule([0.5, 0.7, 0.9, 0.96], keep_best=False)
    assert stops == [False, False, False, True]
    record = rule.record(7)
    assert (record.steps_trained, record.stop_step, record.first_fit_step) == (1_000, 1_000, 1_000)
    assert record.fit_passed
    assert record.best_validation == 0.96
    assert rule.cells == [results_io.CellResult("step-1000", "validation", 0.96, 10)]

    rising = [0.5, 0.96, 0.90, 0.92, 0.93, 0.95, 0.94, 0.97]
    stops, rule, _ = _scripted_rule(rising, keep_best=False)
    assert stops == [False] * 7 + [True]  # at step 1,000 the kept parameters were below the floor
    assert (rule.record(7).steps_trained, rule.record(7).first_fit_step) == (2_000, 500)
    assert rule.validation == 0.97

    stops, rule, params_at = _scripted_rule(rising, keep_best=True)
    assert stops == [False, False, False, True]  # a check had reached the floor
    assert rule.validation == 0.96
    assert rule.record(7).stop_step == 500
    assert rule.best_params is params_at[500]

    creeping = [0.5, 0.6, 0.7, 0.80, 0.805, 0.807, 0.808, 0.809]
    stops, rule, _ = _scripted_rule(creeping, keep_best=False)
    assert stops == [False] * 7 + [True]  # flat: the second chunk added 0.009
    assert not rule.record(7).fit_passed
    assert rule.record(7).first_fit_step == 0

    stops, _rule, _ = _scripted_rule([0.5, 0.6, 0.7, 0.80, 0.81, 0.80, 0.80, 0.80], keep_best=False)
    assert stops == [False] * 8  # the second chunk added exactly a point: not flat


def test_the_possession_trainer_stops_when_its_callback_says_so() -> None:
    """A callback returning True ends training after that step; the losses stop there too."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = train_eval.possession.build_possession_model(seed=0)
    seen: list[int] = []

    def stop_at_500(step: int, _params: fhm.ControllerParams) -> bool:
        seen.append(step)
        return step >= 500

    _params, losses = train_eval.possession.train_possession_controller(
        pools, model, seed=0, n_steps=3_000, on_check=stop_at_500
    )
    assert len(losses) == 500
    assert seen == [250, 500]


@pytest.mark.skipif(
    tasks.clutrr.clutrr_data_dir() is None, reason="CLUTRR data directory not present"
)
def test_the_clutrr_trainer_stops_when_its_callback_says_so() -> None:
    """The CLUTRR offset trainer honours the same stop."""
    directory = tasks.clutrr.clutrr_data_dir()
    assert directory is not None
    data = tasks.clutrr.load_clutrr(directory)
    model = train_eval.clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    seen: list[int] = []

    def stop_at_250(step: int, _params: fhm.ControllerParams) -> bool:
        seen.append(step)
        return True

    _params, losses = train_eval.clutrr.train_count_scan_controller(
        data, model, seed=0, n_steps=3_000, on_check=stop_at_250
    )
    assert len(losses) == 250
    assert seen == [250]
