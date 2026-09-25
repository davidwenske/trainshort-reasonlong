"""Experiment runners for the sequence models (Appendix C.2).

Every sequence model runs in two stages. Stage one selects the learning
rate: each rate trains seed 0 for the whole selection budget, and the best
validation wins. Stage two trains the final seeds at the selected rate,
flags each run against the fit floor, evaluates the task's full grid under
both readouts with the batched evaluators, and records everything. Both
stages resume, and recorded keys are skipped.

Training-time validation uses teacher-forced whole-answer accuracy, one
forward pass per check, as the selection signal. The recorded metrics are
always restricted and unrestricted accuracy. Each
task adapter renders its stories for the model it serves, the byte-level
text view or the id-level event view, and evaluates its own grid, so the
trainer and the orchestration never depend on the view.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]

import tasks.clutrr
import tasks.possession
from baselines import common, deltanet, lstm, transformer
from experiments import evaluation, event_view, registry, results_io

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from jaxtyping import Array, Float

# The training batch size, shared by every model.
BATCH_SIZE = 128

# Validation cadence during training.
CHECK_EVERY = 250

# The fit floor. A final run below this in-regime validation is
# flagged, and its numbers are still recorded and reported as such.
FIT_FLOOR = 0.95

# Validation set sizes per task. Fresh train-regime stories for possession,
# 1,000 of them, so the fit floor of 95% is judged to a standard error of
# about 0.7 points. For CLUTRR, the experiment's whole validation split: 2,020
# stories, 1,020 with two facts and 1,000 with three, the training regime's
# mix.
VALIDATION_STORIES = {"possession": 1_000, "clutrr-count": 2_020, "clutrr-label": 2_020}

# Evaluation batch sizes per task. Possession's batch of 32 is the largest
# measured to fit its longest sequences under fused attention.
EVAL_BATCH = {"possession": 32, "clutrr-count": 128, "clutrr-label": 128}

# Generation budgets per task, each at least the longest answer plus the terminator.
ANSWER_BUDGET = {"possession": 8, "clutrr-count": 4, "clutrr-label": 18}

# The stream seeds every possession adapter shares: training streams at
# the base plus the run seed, the fixed validation stream at its own.
TRAIN_STREAM_SEED_BASE = 10_000
VALIDATION_STREAM_SEED = 9_500


class GridCell(NamedTuple):
    """One evaluation cell rendered for sequence models reading bytes."""

    name: str
    prefixes: list[str]
    candidates: list[list[str]]
    golds: list[str]


class IdGridCell(NamedTuple):
    """One evaluation cell rendered for the event-view model reading ids."""

    name: str
    prefixes: list[list[int]]
    candidates: list[list[int]]
    golds: list[int]


class TaskAdapter(NamedTuple):
    """One task's batches, grid, and evaluator, rendered for one view."""

    task: str
    pad_to: int
    vocab: int
    train_batches: Callable[[int], Iterator[common.TextBatch]]
    validation_batch: Callable[[], common.TextBatch]
    grid: Callable[[], Sequence[GridCell] | Sequence[IdGridCell]]
    evaluate_grid: Callable[[common.ApplyFn, common.ModelParams], list[results_io.CellResult]]


class TrainInfo(NamedTuple):
    """The trainer's outcome.

    ``stop_step`` is the check at which the kept parameters scored best, and
    ``first_fit_step`` the first check at which validation reached the fit
    floor, or 0 if it never did.
    """

    steps_trained: int
    best_validation: float
    stop_step: int
    first_fit_step: int = 0


def _even_pad(length: int) -> int:
    """Round up to a multiple of eight (the fused-attention training rule)."""
    return -(-length // 8) * 8


def teacher_forced_accuracy(
    apply: common.ApplyFn, params: common.ModelParams, batch: common.TextBatch
) -> float:
    """Whole-answer teacher-forced accuracy, the training-time signal, from one compiled pass."""
    predictions = evaluation.argmax_tokens(apply, params, batch.ids)
    targets = np.asarray(batch.targets)
    weights = np.asarray(batch.weights)
    per_row = ((predictions == targets) * weights).sum(axis=1) == weights.sum(axis=1)
    return float(per_row.mean())


# --- Task adapters ---


def training_regime_story(
    pools: tasks.possession.ConceptPools, rng: random.Random
) -> tasks.possession.PossessionStory:
    """One training-regime possession story, the stream every possession adapter draws.

    The guess by recency is scored on the same stream
    (`experiments.reference.possession_rows`).
    """
    return tasks.possession.possession_story(
        rng,
        pools.train_people,
        pools.train_items,
        rng.randint(*tasks.possession.TRAIN_DEPTH_RANGE),
        rng.randint(*tasks.possession.TRAIN_DISTRACT_RANGE),
        tasks.possession.TRAIN_FOCUS_QUERY_PROB,
    )


def _possession_grids(
    pools: tasks.possession.ConceptPools,
) -> list[tuple[tasks.possession.EvalCell, list[tasks.possession.PossessionStory]]]:
    """Every held-out cell and its train-concept twin, with their stories."""
    grids = [
        (tasks.possession.POSSESSION_GRID_CELLS, tasks.possession.eval_stories),
        (
            tasks.possession.POSSESSION_GRID_CELLS_TRAIN_CONCEPTS,
            tasks.possession.eval_stories_train_concepts,
        ),
    ]
    return [
        (cell, stories_of(cell, pools)) for cell_tuple, stories_of in grids for cell in cell_tuple
    ]


def _possession_adapter() -> TaskAdapter:
    pools = tasks.possession.build_concept_pools(seed=0)
    verb = max(len(v) for v in tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS)
    events = tasks.possession.max_events_for(
        tasks.possession.TRAIN_DEPTH_RANGE[1], tasks.possession.TRAIN_DISTRACT_RANGE[1]
    )
    pad_to = _even_pad(
        events * (2 * tasks.possession.NAME_MAX_LEN + verb + 5)
        + tasks.possession.NAME_MAX_LEN
        + 3
        + tasks.possession.NAME_MAX_LEN
        + 1
    )

    def story(rng: random.Random) -> tasks.TextExample:
        return tasks.possession.text_view(training_regime_story(pools, rng), pools)

    def train_batches(seed: int) -> Iterator[common.TextBatch]:
        rng = random.Random(TRAIN_STREAM_SEED_BASE + seed)
        while True:
            yield common.batch_examples([story(rng) for _ in range(BATCH_SIZE)], pad_to)

    def validation_batch() -> common.TextBatch:
        rng = random.Random(VALIDATION_STREAM_SEED)
        return common.batch_examples(
            [story(rng) for _ in range(VALIDATION_STORIES["possession"])], pad_to
        )

    def grid() -> list[GridCell]:
        cells: list[GridCell] = []
        for cell, stories in _possession_grids(pools):
            examples = [tasks.possession.text_view(s, pools) for s in stories]
            cells.append(
                GridCell(
                    name=cell.name,
                    prefixes=[e.text[: e.answer_start] for e in examples],
                    candidates=[[pools.people[p] for p in s.people] for s in stories],
                    golds=[e.answer for e in examples],
                )
            )
        return cells

    def evaluate(apply: common.ApplyFn, params: common.ModelParams) -> list[results_io.CellResult]:
        return _evaluate_byte_grid(apply, params, grid(), "possession")

    return TaskAdapter(
        "possession", pad_to, common.VOCAB, train_batches, validation_batch, grid, evaluate
    )


def _event_view_adapter() -> TaskAdapter:
    """Possession rendered through the event view, one token per slot.

    The same story streams, seeds, and grids as the byte adapter; only
    the rendering differs. Each story's slots are drawn from a second
    stream, seeded apart from the story stream, so the stories stay
    identical to the byte adapter's.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    pad_to = _even_pad(
        event_view.tokens_for(
            tasks.possession.TRAIN_DEPTH_RANGE[1], tasks.possession.TRAIN_DISTRACT_RANGE[1]
        )
        + 1
    )

    def story(rng: random.Random, slot_rng: random.Random) -> event_view.IdExample:
        drawn = training_regime_story(pools, rng)
        return event_view.id_view(drawn, event_view.draw_slots(drawn, slot_rng))

    def train_batches(seed: int) -> Iterator[common.TextBatch]:
        rng = random.Random(TRAIN_STREAM_SEED_BASE + seed)
        slot_rng = random.Random(TRAIN_STREAM_SEED_BASE + seed + event_view.SLOT_SEED_OFFSET)
        while True:
            yield event_view.batch_id_examples(
                [story(rng, slot_rng) for _ in range(BATCH_SIZE)], pad_to
            )

    def validation_batch() -> common.TextBatch:
        rng = random.Random(VALIDATION_STREAM_SEED)
        slot_rng = random.Random(VALIDATION_STREAM_SEED + event_view.SLOT_SEED_OFFSET)
        return event_view.batch_id_examples(
            [story(rng, slot_rng) for _ in range(VALIDATION_STORIES["possession"])], pad_to
        )

    def grid() -> list[IdGridCell]:
        cells: list[IdGridCell] = []
        for cell, stories in _possession_grids(pools):
            slot_rng = random.Random(cell.seed + event_view.SLOT_SEED_OFFSET)
            drawn = [event_view.draw_slots(s, slot_rng) for s in stories]
            examples = [event_view.id_view(s, d) for s, d in zip(stories, drawn, strict=True)]
            cells.append(
                IdGridCell(
                    name=cell.name,
                    prefixes=[list(e.ids[: e.answer_start]) for e in examples],
                    candidates=[
                        [event_view.person_token(d.person[p]) for p in s.people]
                        for s, d in zip(stories, drawn, strict=True)
                    ],
                    golds=[e.answer for e in examples],
                )
            )
        return cells

    def evaluate(apply: common.ApplyFn, params: common.ModelParams) -> list[results_io.CellResult]:
        return _evaluate_id_grid(apply, params, grid())

    return TaskAdapter(
        "possession",
        pad_to,
        event_view.EVENT_VOCAB,
        train_batches,
        validation_batch,
        grid,
        evaluate,
    )


def _clutrr_adapter(task: str) -> TaskAdapter:
    directory = tasks.clutrr.clutrr_data_dir()
    if directory is None:
        message = "CLUTRR data directory not present"
        raise RuntimeError(message)
    data = tasks.clutrr.load_clutrr(directory)
    label_view = task == "clutrr-label"
    view = tasks.clutrr.clutrr_label_text_view if label_view else tasks.clutrr.clutrr_text_view
    answers = (
        list(tasks.clutrr.CLUTRR_LABELS) if label_view else list(tasks.clutrr.CLUTRR_COUNT_CHARS)
    )
    longest = max(len(view(s, data.relations).text) for s in data.train + data.test)
    pad_to = _even_pad(longest + 1)

    def train_batches(seed: int) -> Iterator[common.TextBatch]:
        order = random.Random(12_000 + seed)
        stories = list(data.train)
        while True:
            order.shuffle(stories)
            for start in range(0, len(stories) - BATCH_SIZE + 1, BATCH_SIZE):
                chunk = stories[start : start + BATCH_SIZE]
                yield common.batch_examples([view(s, data.relations) for s in chunk], pad_to)

    def validation_batch() -> common.TextBatch:
        return common.batch_examples(
            [view(s, data.relations) for s in data.validation[: VALIDATION_STORIES[task]]], pad_to
        )

    def grid() -> list[GridCell]:
        by_length: dict[int, list[tasks.clutrr.ClutrrStory]] = {}
        for s in data.test:
            by_length.setdefault(s.length, []).append(s)
        cells: list[GridCell] = []
        for length in sorted(by_length):
            examples = [view(s, data.relations) for s in by_length[length]]
            cells.append(
                GridCell(
                    name=f"length{length}",
                    prefixes=[e.text[: e.answer_start] for e in examples],
                    candidates=[list(answers) for _ in examples],
                    golds=[e.answer for e in examples],
                )
            )
        return cells

    def evaluate(apply: common.ApplyFn, params: common.ModelParams) -> list[results_io.CellResult]:
        return _evaluate_byte_grid(apply, params, grid(), task)

    return TaskAdapter(task, pad_to, common.VOCAB, train_batches, validation_batch, grid, evaluate)


def adapter_for(spec: registry.ExperimentSpec) -> TaskAdapter:
    """The data adapter for one experiment's task and view."""
    if spec.task == "possession" and spec.view == "events":
        return _event_view_adapter()
    if spec.task == "possession":
        return _possession_adapter()
    if spec.task in ("clutrr-count", "clutrr-label"):
        return _clutrr_adapter(spec.task)
    message = f"no adapter for task {spec.task!r}"
    raise ValueError(message)


# --- Architectures ---


class SequenceModel(NamedTuple):
    """One sequence model: init and apply, and its parameter counter."""

    init: Callable[[int], common.ModelParams]
    apply: common.ApplyFn
    n_parameters: Callable[[common.ModelParams], int]


def build_sequence_model(
    vocab: int, architecture: str = "transformer", max_position: int = 0
) -> SequenceModel:
    """One baseline architecture over the adapter's vocabulary, about 19M parameters each.

    - ``"transformer"``: a six-layer, 512-wide, eight-head rotary
      decoder, with randomized positions when ``max_position`` is positive.
    - ``"deltanet"``: 6 DeltaNet layers of width 512, 8 heads, with
      write strengths up to 2.
    - ``"lstm"``: Delétang et al.'s single-layer LSTM, hidden size 2,048.

    Args:
        vocab: the token inventory the model reads and writes, bytes for the
            text view and the slot inventory for the event view.
        architecture: which architecture.
        max_position: randomized positions' maximum position, transformer only.

    Returns:
        The model's functions.

    Raises:
        ValueError: for an unknown architecture.
    """
    if architecture == "transformer":
        config = transformer.TransformerConfig(
            vocab=vocab, n_layers=6, d_model=512, n_heads=8, max_position=max_position
        )
        return SequenceModel(
            init=lambda seed: transformer.init_transformer(config, seed),  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
            apply=transformer.bind_config(config),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            n_parameters=transformer.n_parameters,
        )
    if architecture == "deltanet":
        delta_config = deltanet.DeltaNetConfig(
            vocab=vocab, n_layers=6, d_model=512, n_heads=8, beta_scale=2.0
        )
        return SequenceModel(
            init=lambda seed: deltanet.init_deltanet(delta_config, seed),  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
            apply=deltanet.bind_config(delta_config),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            n_parameters=deltanet.n_parameters,
        )
    if architecture == "lstm":
        lstm_config = lstm.LstmConfig(vocab=vocab, hidden=2_048)
        return SequenceModel(
            init=lambda seed: lstm.init_lstm(lstm_config, seed),  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
            apply=lstm.bind_config(lstm_config),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            n_parameters=lstm.n_parameters,
        )
    message = f"no architecture named {architecture!r}"
    raise ValueError(message)


def learning_rate_schedule(
    peak: float, total_steps: int, *, constant: bool = False
) -> optax.Schedule:
    """The baselines' schedule: a linear warmup, then a cosine decay to zero over the budget.

    The warmup is a tenth of the budget, at most 100 steps. With ``constant``,
    the rate stays at its peak after the warmup, for a run still rising when
    the cosine decay would end it.
    """
    warmup = max(1, min(100, total_steps // 10))
    if constant:
        return optax.join_schedules(
            [optax.linear_schedule(0.0, peak, warmup), optax.constant_schedule(peak)], [warmup]
        )
    return optax.warmup_cosine_decay_schedule(0.0, peak, warmup, total_steps)


def train_model(
    apply: common.ApplyFn,
    params: common.ModelParams,
    batches: Iterator[common.TextBatch],
    envelope_steps: int,
    learning_rate: float,
    validation_batch: common.TextBatch,
    check_every: int = CHECK_EVERY,
    on_check: Callable[[int, common.ModelParams, float], None] | None = None,
    constant_rate: bool = False,
    chunk: int = 0,
) -> tuple[common.ModelParams, TrainInfo]:
    """Train under one schedule and keep the best-validation parameters.

    The schedule (:func:`learning_rate_schedule`) spans ``envelope_steps``, and validation runs
    every ``check_every`` steps. The best-validation parameters are kept and
    returned. When ``envelope_steps`` is below ``check_every``, no
    check runs and the initial parameters are returned.

    With a positive ``chunk``, the budget rule's stops apply (Appendix C.2):
    at every multiple of ``chunk`` steps, training stops if the run has
    reached the fit floor, or if that chunk raised its best validation by less than
    :data:`experiments.registry.FLAT_GAIN`. It is used with a constant rate, where a
    longer run is the same run continued.

    Args:
        apply: the model's apply function.
        params: the initial parameters.
        batches: the training stream.
        envelope_steps: the maximum step budget.
        learning_rate: the peak learning rate.
        validation_batch: the fixed validation batch.
        check_every: steps between validation checks.
        on_check: called after every validation check with the step, the
            current parameters, and their validation accuracy, for logging;
            it cannot change training.
        constant_rate: hold the rate at its peak after the warmup in place of
            the cosine decay.
        chunk: the budget rule's chunk in steps, or 0 for none.

    Returns:
        The best-validation parameters and the outcome summary.
    """
    schedule = learning_rate_schedule(learning_rate, envelope_steps, constant=constant_rate)

    def matrices(tree: common.ModelParams) -> common.ModelParams:
        return jax.tree.map(lambda leaf: jnp.ndim(leaf) >= 2, tree)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType, reportUnknownLambdaType]

    optimizer = optax.chain(
        optax.clip_by_global_norm(common.GRADIENT_CLIP),
        optax.adamw(
            schedule,
            b1=common.ADAM_BETA1,
            b2=common.ADAM_BETA2,
            weight_decay=common.WEIGHT_DECAY,
            mask=matrices,
        ),
    )
    opt_state: common.OptimizerState = optimizer.init(params)

    def loss_fn(p: common.ModelParams, batch: common.TextBatch) -> Float[Array, ""]:
        logits = apply(p, batch.ids)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        picked = jnp.take_along_axis(log_probs, batch.targets[..., None], axis=-1)[..., 0]
        return (batch.weights * -picked).sum() / batch.weights.sum().clip(min=1.0)

    def step(
        p: common.ModelParams, state: common.OptimizerState, batch: common.TextBatch
    ) -> tuple[common.ModelParams, common.OptimizerState, Float[Array, ""]]:
        loss, grads = jax.value_and_grad(loss_fn)(p, batch)  # pyright: ignore[reportUnknownMemberType]
        updates, new_state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), new_state, loss

    compiled = cast(
        "Callable[..., tuple[common.ModelParams, common.OptimizerState, Float[Array, '']]]",
        jax.jit(step),  # pyright: ignore[reportUnknownMemberType]
    )
    best_params, best_validation, last_improvement = params, -1.0, 0
    first_fit = 0
    step_index = 0
    chunk_best = -1.0
    while step_index < envelope_steps:
        params, opt_state, _loss = compiled(params, opt_state, next(batches))
        step_index += 1
        if step_index % check_every == 0:
            accuracy = teacher_forced_accuracy(apply, params, validation_batch)
            if on_check is not None:
                on_check(step_index, params, accuracy)
            if first_fit == 0 and accuracy >= FIT_FLOOR:
                first_fit = step_index
            if accuracy > best_validation + 1e-9:
                best_params, best_validation, last_improvement = params, accuracy, step_index
        if chunk and step_index % chunk == 0:
            if first_fit or best_validation - chunk_best < registry.FLAT_GAIN - 1e-9:
                break
            chunk_best = best_validation
    return best_params, TrainInfo(
        step_index, max(best_validation, 0.0), last_improvement, first_fit
    )


def _evaluate_byte_grid(
    apply: common.ApplyFn,
    params: common.ModelParams,
    cells: Sequence[GridCell],
    task: str,
) -> list[results_io.CellResult]:
    """Restricted and unrestricted accuracy over a byte-rendered grid, batched.

    The whole grid goes through one call, so stories of similar length share a pass
    across cells; each cell's metrics are then read from its own examples.
    """
    picks, generated = evaluation.rank_and_generate_batched(
        apply,
        params,
        [prefix for cell in cells for prefix in cell.prefixes],
        [options for cell in cells for options in cell.candidates],
        ANSWER_BUDGET[task],
        batch_size=EVAL_BATCH[task],
    )
    results: list[results_io.CellResult] = []
    start = 0
    for cell in cells:
        n = len(cell.prefixes)
        cell_picks, cell_generated = picks[start : start + n], generated[start : start + n]
        start += n
        restricted = float(
            np.mean(
                [cell.candidates[i][pick] == cell.golds[i] for i, pick in enumerate(cell_picks)]
            )
        )
        unrestricted = float(
            np.mean(
                [answer == gold for answer, gold in zip(cell_generated, cell.golds, strict=True)]
            )
        )
        results.append(results_io.CellResult(cell.name, "restricted", restricted, n))
        results.append(results_io.CellResult(cell.name, "unrestricted", unrestricted, n))
    return results


def _evaluate_id_grid(
    apply: common.ApplyFn, params: common.ModelParams, cells: Sequence[IdGridCell]
) -> list[results_io.CellResult]:
    """Restricted and unrestricted accuracy over an id-rendered grid, batched.

    One call over the whole grid, as :func:`_evaluate_byte_grid` makes.
    """
    picks, generated = event_view.rank_and_generate_batched(
        apply,
        params,
        [prefix for cell in cells for prefix in cell.prefixes],
        [options for cell in cells for options in cell.candidates],
        EVAL_BATCH["possession"],
    )
    results: list[results_io.CellResult] = []
    start = 0
    for cell in cells:
        n = len(cell.prefixes)
        cell_picks, cell_generated = picks[start : start + n], generated[start : start + n]
        start += n
        restricted = float(
            np.mean(
                [cell.candidates[i][pick] == cell.golds[i] for i, pick in enumerate(cell_picks)]
            )
        )
        unrestricted = float(
            np.mean(
                [answer == [gold] for answer, gold in zip(cell_generated, cell.golds, strict=True)]
            )
        )
        results.append(results_io.CellResult(cell.name, "restricted", restricted, n))
        results.append(results_io.CellResult(cell.name, "unrestricted", unrestricted, n))
    return results


TrainFn = Callable[[int, float, int, int], tuple[common.ModelParams, results_io.TrainingRecord]]


def _recorded(store: results_io.ResultsStore, key: results_io.RunKey) -> results_io.TrainingRow:
    return next(row for row in reversed(store.read_training()) if row.key == key)


def _extend(
    spec: registry.ExperimentSpec,
    store: results_io.ResultsStore,
    train: TrainFn,
    chosen: results_io.TrainingRow,
) -> results_io.TrainingRow:
    """The budget rule for a selection whose best run hasn't fit (Appendix C.2).

    Under a constant rate, one run trains from step 0 in chunks of the selection
    budget, stopping once it fits, once a chunk raises its best validation by less
    than ``registry.FLAT_GAIN``, or at ``registry.BUDGET_CAP`` budgets; it is the
    selection run continued. Under the cosine schedule, which decays to zero over its
    budget, each chunk is a new run at the longer budget (two budgets, then three, and
    so on), compared with the run before it, and stopping on the same terms.

    Returns:
        The last run's row.
    """
    rate = chosen.key.learning_rate
    if spec.constant_rate:
        key = results_io.RunKey(spec.name, "extend", 0, rate)
        if not store.completed(key):
            budget = registry.BUDGET_CAP * spec.select_steps
            _params, record = train(0, rate, budget, spec.select_steps)
            store.record_training(key, record)
            print(
                f"[extend] {spec.name} lr {rate:g} {record.steps_trained} steps "
                f"val {record.best_validation * 100:.1f}%"
            )
        return _recorded(store, key)
    previous = chosen
    for multiple in range(2, registry.BUDGET_CAP + 1):
        key = results_io.RunKey(spec.name, f"extend-x{multiple}", 0, rate)
        if not store.completed(key):
            _params, record = train(0, rate, multiple * spec.select_steps, 0)
            store.record_training(key, record)
            print(
                f"[extend] {spec.name} lr {rate:g} {multiple}x budget "
                f"val {record.best_validation * 100:.1f}%"
            )
        row = _recorded(store, key)
        gain = row.record.best_validation - previous.record.best_validation
        if row.record.fit_passed or gain < registry.FLAT_GAIN - 1e-9:
            return row
        previous = row
    return previous


def run_baseline(
    spec: registry.ExperimentSpec,
    store: results_io.ResultsStore,
    seeds: int,
    train_fn: TrainFn | None = None,
    evaluate_fn: Callable[[common.ModelParams], list[results_io.CellResult]] | None = None,
) -> None:
    """Run one sequence model's experiment through its protocol (:mod:`experiments.registry`).

    Each candidate rate trains seed 0 for the whole selection budget with no early
    stopping; ``spec.fallback_rates`` are tried if no candidate reaches the fit floor,
    or the model takes the rate ``spec.rates_from`` reports. If the best run still
    hasn't fit, the budget rule extends it (:func:`_extend`). The final seeds then
    train, again with no early stopping, for twice the steps the fitting run needed
    to first reach the floor and at least ``registry.FINAL_MIN_STEPS``; a run that
    fit only under the budget rule passes its extended schedule to them. When rates
    tie on seed 0, every tied rate trains the final seeds, and
    :func:`experiments.results_io.reported_rate` reports one (the tie rule). A model
    whose run never reaches the floor gets no final seeds, and the run says so.

    Args:
        spec: the experiment, of kind ``baseline``.
        store: the results store.
        seeds: final-stage seeds.
        train_fn: a replacement trainer for tests, taking the seed, the rate, the
            step budget, and the budget rule's chunk (0 for none); used only
            together with ``evaluate_fn``.
        evaluate_fn: a replacement evaluator for tests, used only together
            with ``train_fn``.

    Raises:
        RuntimeError: when ``spec.rates_from`` names an experiment not yet selected.
    """
    if train_fn is None or evaluate_fn is None:
        adapter = adapter_for(spec)
        model = build_sequence_model(adapter.vocab, spec.architecture, spec.max_position)
        validation = adapter.validation_batch()

        def real_train(
            seed: int, learning_rate: float, budget: int, chunk: int
        ) -> tuple[common.ModelParams, results_io.TrainingRecord]:
            params = model.init(seed)
            best, info = train_model(
                model.apply,
                params,
                adapter.train_batches(seed),
                budget,
                learning_rate,
                validation,
                constant_rate=spec.constant_rate,
                chunk=chunk,
            )
            record = results_io.TrainingRecord(
                steps_trained=info.steps_trained,
                best_validation=info.best_validation,
                stop_step=info.stop_step,
                n_parameters=model.n_parameters(best),
                tokens_seen=info.steps_trained * BATCH_SIZE * adapter.pad_to,
                fit_passed=info.best_validation >= FIT_FLOOR,
                first_fit_step=info.first_fit_step,
            )
            return best, record

        def real_evaluate(params: common.ModelParams) -> list[results_io.CellResult]:
            return adapter.evaluate_grid(model.apply, params)

        train = real_train
        evaluate = real_evaluate
    else:
        train = train_fn
        evaluate = evaluate_fn

    def select(rates: tuple[float, ...]) -> None:
        for rate in rates:
            key = results_io.RunKey(spec.name, "select", 0, rate)
            if store.completed(key):
                continue
            _params, record = train(0, rate, spec.select_steps, 0)
            store.record_training(key, record)
            print(f"[select] {spec.name} lr {rate:g} val {record.best_validation * 100:.1f}%")

    # --- Stage one, rate selection at one seed ---
    if spec.rates_from:
        source = results_io.reported_rate(store, spec.rates_from)
        if source is None:
            message = f"{spec.name} reuses the rate of {spec.rates_from}, which is not selected yet"
            raise RuntimeError(message)
        select((source,))
    else:
        select(spec.rates)
        tied = results_io.tied_selection(store, spec.name)
        if tied and not tied[0].record.fit_passed:
            select(spec.fallback_rates)
    tied = results_io.tied_selection(store, spec.name)
    if not tied:
        return

    # --- The budget rule, when the best run hasn't fit ---
    if not tied[0].record.fit_passed:
        extended = _extend(spec, store, train, tied[0])
        if not extended.record.fit_passed:
            print(
                f"[unfit] {spec.name}: no run reached the fit floor (best "
                f"{extended.record.best_validation * 100:.1f}% at lr "
                f"{extended.key.learning_rate:g} after {extended.record.steps_trained} steps); "
                "no final seeds"
            )
            return
        tied = [extended]

    # --- Stage two, final seeds at each tied rate (the tie rule) ---
    for chosen in tied:
        rate = chosen.key.learning_rate
        if chosen.key.stage.startswith("extend"):
            # A run that fit only under the budget rule passes its steps to the
            # finals: the text transformer's first 95% came at step 7,000 of a
            # 40,000-step run, and 14,000-step finals fit one seed in three.
            final_budget = chosen.record.steps_trained
        else:
            final_budget = max(registry.FINAL_MIN_STEPS, 2 * chosen.record.first_fit_step)
        for seed in range(seeds):
            key = results_io.RunKey(spec.name, "final", seed, rate)
            if store.completed(key):
                print(f"[skip] {spec.name} seed {seed} lr {rate:g} (already recorded)")
                continue
            params, record = train(seed, rate, final_budget, 0)
            store.record_training(key, record)
            store.record_cells(key, evaluate(params))
            flag = "" if record.fit_passed else "  [below the fit floor]"
            print(
                f"[done] {spec.name} seed {seed} lr {rate:g} steps {final_budget} "
                f"val {record.best_validation * 100:.1f}%{flag}"
            )
    if len(tied) > 1:
        print(f"[reported] {spec.name} lr {results_io.reported_rate(store, spec.name):g}")
