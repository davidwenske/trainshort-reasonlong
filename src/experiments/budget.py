"""The rule for a run that has not fit, as a training callback (Appendix C).

A run that hasn't reached the fit floor by the end of its budget trains on in chunks of
that budget until it fits, goes flat (a chunk raises its best validation by less than
:data:`experiments.registry.FLAT_GAIN`), or reaches
:data:`experiments.registry.BUDGET_CAP` budgets. FHM's controllers, its ablations, and
REINFORCE hold their learning rate constant, so a longer run is the same run continued:
the trainer is given the cap as its step count and this callback stops it early.

The callback validates at every check and keeps the best score, the best parameters,
and the first step at the floor. It serves two kinds of run:

- REINFORCE keeps its best parameters, since its validation is noisy. It stops at a
  chunk end once any check has reached the floor, and records its best score;
- FHM and its ablations keep their final parameters. They stop at a chunk end once
  those parameters are at the floor, and record their score.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from experiments import registry, results_io

if TYPE_CHECKING:
    from collections.abc import Callable

    import fhm

# The validation floor every model must reach, the same floor the baselines use.
FIT_FLOOR = 0.95


class BudgetRule:
    """The budget rule as a ``(step, params) -> stop`` callback for the FHM-side trainers.

    Args:
        budget: the model's own budget in steps; also the chunk.
        validate: the validation accuracy of a set of parameters.
        keep_best: whether the model keeps its best checkpoint (see the module note).
        n_validation: the validation set's size, for the recorded cells.
        record_at: steps whose validation is recorded as a ``step-N`` cell.
    """

    def __init__(
        self,
        budget: int,
        validate: Callable[[fhm.ControllerParams], float],
        *,
        keep_best: bool,
        n_validation: int,
        record_at: tuple[int, ...] = (),
    ) -> None:
        self.budget = budget
        self.cap = registry.BUDGET_CAP * budget
        self.validate = validate
        self.keep_best = keep_best
        self.n_validation = n_validation
        self.record_at = record_at
        self.best = -1.0
        self.best_params: fhm.ControllerParams | None = None
        self.best_step = 0
        self.first_fit = 0
        self.steps = 0
        self.last = -1.0
        self.cells: list[results_io.CellResult] = []
        self._chunk_best = -1.0

    def __call__(self, step: int, params: fhm.ControllerParams) -> bool:
        """Validate; at a chunk end, say whether training stops."""
        score = self.validate(params)
        self.steps, self.last = step, score
        if self.first_fit == 0 and score >= FIT_FLOOR:
            self.first_fit = step
        if score > self.best + 1e-9:
            self.best, self.best_params, self.best_step = score, params, step
        if step in self.record_at:
            self.cells.append(
                results_io.CellResult(f"step-{step}", "validation", score, self.n_validation)
            )
        if step % self.budget:
            return False
        fit = bool(self.first_fit) if self.keep_best else score >= FIT_FLOOR
        flat = self.best - self._chunk_best < registry.FLAT_GAIN - 1e-9
        self._chunk_best = self.best
        return fit or flat

    @property
    def validation(self) -> float:
        """The score of the parameters the model keeps."""
        return self.best if self.keep_best else self.last

    def record(self, n_parameters: int) -> results_io.TrainingRecord:
        """The run's training record: the steps it took and the kept parameters' fit."""
        return results_io.TrainingRecord(
            steps_trained=self.steps,
            best_validation=self.validation,
            stop_step=self.best_step if self.keep_best else self.steps,
            n_parameters=n_parameters,
            tokens_seen=self.steps,
            fit_passed=self.validation >= FIT_FLOOR,
            first_fit_step=self.first_fit,
        )
