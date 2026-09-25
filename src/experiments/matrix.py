"""The matrix: select experiments by name or glob, plan them, report progress, and execute.

Selection accepts exact names, glob patterns over the registry, or
``--all``. An unmatched pattern is an error. A plan projects durations
from the measured per-step and per-run costs. Execution is resumable, so completed
runs (present in the results store's training manifest) are skipped.
The command surface in ``run.py`` parses arguments and calls in here.
"""

import fnmatch
from typing import NamedTuple

from experiments import ablation_runners, baseline_runners, registry, results_io, runners


class PlanEntry(NamedTuple):
    """One stage of one experiment in the execution plan."""

    experiment: str
    stage: str
    runs: int
    estimated_seconds: float


def select_experiments(patterns: list[str]) -> list[registry.ExperimentSpec]:
    """Resolve names and glob patterns against the registry.

    Args:
        patterns: exact names, glob patterns, or the literal ``--all``.

    Returns:
        The matched experiments, registry order, no duplicates.

    Raises:
        ValueError: if any pattern matches nothing.
    """
    if "--all" in patterns:
        return list(registry.EXPERIMENTS)
    chosen: dict[str, registry.ExperimentSpec] = {}
    for pattern in patterns:
        matched = [spec for spec in registry.EXPERIMENTS if fnmatch.fnmatch(spec.name, pattern)]
        if not matched:
            message = f"no experiment matches {pattern!r}; see --list"
            raise ValueError(message)
        for spec in matched:
            chosen[spec.name] = spec
    return [spec for spec in registry.EXPERIMENTS if spec.name in chosen]


def build_plan(specs: list[registry.ExperimentSpec], seeds: int) -> list[PlanEntry]:
    """Project the work each selected experiment implies.

    Baselines run a selection stage (the learning-rate grid at one seed)
    and a final stage (``seeds`` seeds at the selected rate), each costed
    at its own step budget, an upper bound since early stopping usually
    ends runs sooner. FHM experiments run ``seeds`` seeds and ablations run
    ``ablation_runners.ABLATION_SEEDS``,
    each costed at its measured run time.

    Args:
        specs: the selected experiments.
        seeds: final-stage seeds per configuration.

    Returns:
        One entry per stage per experiment.
    """
    plan: list[PlanEntry] = []
    for spec in specs:
        if spec.kind == "baseline":
            plan.append(
                PlanEntry(
                    experiment=spec.name,
                    stage="select",
                    runs=1 if spec.rates_from else len(spec.rates),
                    estimated_seconds=(1 if spec.rates_from else len(spec.rates))
                    * spec.select_steps
                    * spec.step_seconds,
                )
            )
            plan.append(
                PlanEntry(
                    experiment=spec.name,
                    stage="final",
                    runs=seeds,
                    estimated_seconds=seeds * spec.envelope_steps * spec.step_seconds,
                )
            )
        elif spec.kind == "comparison":
            plan.append(
                PlanEntry(
                    experiment=spec.name,
                    stage="select",
                    runs=len(spec.rates),
                    estimated_seconds=len(spec.rates) * spec.run_seconds,
                )
            )
            plan.append(
                PlanEntry(
                    experiment=spec.name,
                    stage="final",
                    runs=seeds,
                    estimated_seconds=seeds * spec.run_seconds,
                )
            )
        else:
            n = ablation_runners.ABLATION_SEEDS if spec.kind == "ablation" else seeds
            plan.append(
                PlanEntry(
                    experiment=spec.name,
                    stage="final",
                    runs=n,
                    estimated_seconds=n * spec.run_seconds,
                )
            )
    return plan


def format_status(store: results_io.ResultsStore) -> str:
    """Progress of the full matrix, derived from the training manifest.

    Every experiment's stages are compared against the registry's plan.
    Partially complete stages show their fraction, and the footer
    tallies runs and experiments against the whole matrix, with the
    remaining time projected from the plan's estimates.
    """
    plan = build_plan(list(registry.EXPERIMENTS), registry.FINAL_SEEDS)
    recorded: dict[tuple[str, str], int] = {}
    for row in store.read_training():
        experiment = row.key.experiment
        recorded[experiment, row.key.stage] = recorded.get((experiment, row.key.stage), 0) + 1

    by_experiment: dict[str, list[PlanEntry]] = {}
    for entry in plan:
        by_experiment.setdefault(entry.experiment, []).append(entry)

    lines: list[str] = []
    runs_done = runs_expected = experiments_done = 0
    remaining = 0.0
    for experiment, entries in by_experiment.items():
        parts: list[str] = []
        complete = True
        for entry in entries:
            done = min(recorded.get((experiment, entry.stage), 0), entry.runs)
            runs_done += done
            runs_expected += entry.runs
            missing = entry.runs - done
            if missing:
                complete = False
                remaining += missing * entry.estimated_seconds / entry.runs
            parts.append(f"{entry.stage} {done}/{entry.runs}")
        experiments_done += int(complete)
        lines.append(f"  {experiment:<34} {'  '.join(parts)}")

    lines.append(f"experiments complete: {experiments_done}/{len(by_experiment)}")
    lines.append(f"runs complete: {runs_done}/{runs_expected}")
    lines.append(f"projected remaining: ~{remaining / 3600:.1f} h (envelope estimates)")
    return "\n".join(lines)


def execute(specs: list[registry.ExperimentSpec], seeds: int, results: str) -> None:
    """Run every selected experiment into the results store, skipping recorded runs.

    Ablations always run ``ablation_runners.ABLATION_SEEDS`` seeds, whatever ``seeds`` is.
    """
    store = results_io.ResultsStore(results)
    for spec in specs:
        if spec.kind == "fhm":
            for seed in range(seeds):
                runners.run_fhm(spec, seed, store)
        elif spec.kind == "ablation":
            for seed in range(ablation_runners.ABLATION_SEEDS):
                ablation_runners.run_ablation(spec, seed, store)
        elif spec.kind == "comparison":
            runners.run_comparison(spec, store, seeds)
        else:
            baseline_runners.run_baseline(spec, store, seeds)
