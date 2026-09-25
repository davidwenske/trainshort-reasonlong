"""The registry of every named experiment, its budgets, and its costs.

Names take the form ``task/model``, and the test suite checks them
exactly, so a rename fails a test instead of leaving recorded results
under a name nothing reads.

Every sequence model follows one protocol (Appendix C.2), with no early
stopping:

- each learning rate trains seed 0 for the whole selection budget, keeping
  its best-validation parameters;
- the rate with the best validation is kept; if none reaches the fit floor,
  the fallback rates are tried the same way;
- the budget rule: if the best run still hasn't reached the fit floor, it
  trains on in chunks of the selection budget until it fits, goes flat (a
  chunk raises its best validation by less than :data:`FLAT_GAIN`), or reaches
  :data:`BUDGET_CAP` times the budget;
- the final seeds train for twice the steps the selected run needed to first
  reach the fit floor, and at least :data:`FINAL_MIN_STEPS`; a run that fit
  only under the budget rule passes its steps to the finals instead; when
  rates tie on seed 0, every tied rate trains the final seeds, and the one
  with the best mean validation is reported (the tie rule);
- a model whose run never reaches the floor has no final seeds.

Per-step costs are measured wall-clocks on the experiment hardware where
marked, estimates otherwise, used only for time projections.
"""

from typing import Literal, NamedTuple

# The learning rates tried on CLUTRR, four points spanning the usual AdamW range.
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3)

# Final-stage seeds per configuration.
FINAL_SEEDS = 5

# The least final budget.
FINAL_MIN_STEPS = 10_000

# The budget rule: a run that hasn't fit
# trains on in chunks of its budget, up to this many budgets in all ...
BUDGET_CAP = 5

# ... and stops early once a chunk raises its best validation by less than
# this, about one standard error at 1,000 validation stories.
FLAT_GAIN = 0.01

# The selection budget on possession.
POSSESSION_SELECT_STEPS = 20_000

# The learning rates REINFORCE tries on seed 0 (Appendix C.3), so it does not
# inherit the rate tuned for FHM.
COMPARISON_RATES = (1e-3, 5e-3, 2e-2)


class ExperimentSpec(NamedTuple):
    """One named experiment: its identity, its kind, its budgets, and its protocol.

    Attributes:
        rates: the candidate learning rates.
        fallback_rates: rates tried only when no candidate reaches the fit floor.
        rates_from: another experiment whose selected rate this one trains at, in
            place of its own candidates.
        architecture: the architecture ``baseline_runners.build_sequence_model`` builds.
        max_position: the maximum position of randomized positions, 0 for none.
        view: ``"text"`` or ``"events"``, the rendering the model reads.
        constant_rate: hold the learning rate at its peak after the warmup.
    """

    name: str
    task: str
    model: str
    kind: Literal["fhm", "baseline", "ablation", "comparison"]
    envelope_steps: int
    select_steps: int
    step_seconds: float
    run_seconds: float
    rates: tuple[float, ...] = LEARNING_RATES
    fallback_rates: tuple[float, ...] = ()
    rates_from: str = ""
    architecture: str = "transformer"
    max_position: int = 0
    view: str = "text"
    constant_rate: bool = False


def _baseline(
    task: str, model: str, envelope: int, select: int, step_seconds: float
) -> ExperimentSpec:
    return ExperimentSpec(
        name=f"{task}/{model}",
        task=task,
        model=model,
        kind="baseline",
        envelope_steps=envelope,
        select_steps=select,
        step_seconds=step_seconds,
        run_seconds=0.0,
    )


def _possession(
    model: str,
    *,
    view: str,
    step_seconds: float,
    architecture: str = "transformer",
    rates: tuple[float, ...] = (1e-4, 3e-4, 1e-3),
    fallback_rates: tuple[float, ...] = (),
    rates_from: str = "",
    max_position: int = 0,
    constant_rate: bool = False,
) -> ExperimentSpec:
    return ExperimentSpec(
        name=f"possession/{model}",
        task="possession",
        model=model,
        kind="baseline",
        envelope_steps=POSSESSION_SELECT_STEPS,
        select_steps=POSSESSION_SELECT_STEPS,
        step_seconds=step_seconds,
        run_seconds=0.0,
        rates=rates,
        fallback_rates=fallback_rates,
        rates_from=rates_from,
        architecture=architecture,
        max_position=max_position,
        view=view,
        constant_rate=constant_rate,
    )


def _fhm(task: str, model: str, run_seconds: float) -> ExperimentSpec:
    return ExperimentSpec(
        name=f"{task}/{model}",
        task=task,
        model=model,
        kind="fhm",
        envelope_steps=0,
        select_steps=0,
        step_seconds=0.0,
        run_seconds=run_seconds,
    )


def _comparison(task: str, model: str, steps: int, run_seconds: float) -> ExperimentSpec:
    """REINFORCE on one task: its own learning rates on seed 0, then final seeds."""
    return ExperimentSpec(
        name=f"{task}/{model}",
        task=task,
        model=model,
        kind="comparison",
        envelope_steps=steps,
        select_steps=steps,
        step_seconds=0.0,
        run_seconds=run_seconds,
        rates=COMPARISON_RATES,
    )


def _ablation(model: str, run_seconds: float) -> ExperimentSpec:
    return ExperimentSpec(
        name=f"ablations/{model}",
        task="ablations",
        model=model,
        kind="ablation",
        envelope_steps=0,
        select_steps=0,
        step_seconds=0.0,
        run_seconds=run_seconds,
    )


# Measured per-step training costs (seconds) at batch 128 on the experiment
# hardware, for the six-layer, 512-wide transformer.
_STEP = {
    ("clutrr-count", "transformer"): 0.041,
    ("clutrr-label", "transformer"): 0.045,
}

# Step budgets per CLUTRR projection as (envelope, selection): each selection run
# trains all 3,000 steps, and the finals follow the final-budget rule.
_BUDGETS = {
    "clutrr-count": (3_000, 3_000),
    "clutrr-label": (3_000, 3_000),
}


def _task_baselines(task: str, *models: str) -> list[ExperimentSpec]:
    envelope, select = _BUDGETS[task]
    return [_baseline(task, model, envelope, select, _STEP[(task, model)]) for model in models]


# The possession baselines. Text tries 1e-3 only if neither 1e-4 nor 3e-4
# fits. Randomized positions reuse the rate
# their rotary counterpart selects, with the maximum position about four times
# the longest test sequence (Ruoss et al., 2023). The step costs of the text
# and event transformers are measured; the others are estimates.
_POSSESSION_BASELINES = (
    _possession(
        "text-transformer",
        view="text",
        step_seconds=0.131,
        rates=(1e-4, 3e-4),
        fallback_rates=(1e-3,),
    ),
    # The event view trains at a constant rate: the cosine schedule ended its
    # best run while it was still rising. Its randomized-position twin
    # takes the recipe with the rate.
    _possession("event-transformer", view="events", step_seconds=0.029, constant_rate=True),
    _possession(
        "event-transformer-randomized-positions",
        view="events",
        step_seconds=0.029,
        rates_from="possession/event-transformer",
        max_position=4_096,
        constant_rate=True,
    ),
    _possession("deltanet", view="events", step_seconds=0.05, architecture="deltanet"),
    _possession("lstm", view="events", step_seconds=0.03, architecture="lstm"),
)

# Coarse measured single-run wall-clocks for the FHM models and the ablations
# (training plus full-grid evaluation), used only for projections.
EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    _fhm("possession", "fhm", 90.0),
    _comparison("possession", "reinforce", 30_000, 260.0),
    *_POSSESSION_BASELINES,
    _fhm("clutrr-count", "fhm", 90.0),
    _comparison("clutrr-count", "reinforce", 30_000, 300.0),
    *_task_baselines("clutrr-count", "transformer"),
    _fhm("clutrr-label", "fhm", 240.0),
    *_task_baselines("clutrr-label", "transformer"),
    _ablation("additive-store", 90.0),
    _ablation("soft-controller", 90.0),
    _ablation("non-unit-keys", 90.0),
    _ablation("capacity-mismatch", 90.0),
)
