"""The results store, two append-only CSVs.

Two files. ``training.csv`` holds one row per run, with its key, size, and
fit outcome, and doubles as the resume manifest. A key present there
is complete and is never re-run or re-recorded. ``runs.csv`` holds one row
per evaluated cell and metric. The matrix's figures and tables derive from
these files.
"""

import csv
from pathlib import Path
from typing import NamedTuple


class RunKey(NamedTuple):
    """The identity of one run."""

    experiment: str
    stage: str
    seed: int
    learning_rate: float


class TrainingRecord(NamedTuple):
    """One run's training outcome and cost.

    ``first_fit_step`` is the first validation check at which the run reached
    the fit floor, or 0 if it never did; the final-budget rule reads it.
    """

    steps_trained: int
    best_validation: float
    stop_step: int
    n_parameters: int
    tokens_seen: int
    fit_passed: bool
    first_fit_step: int = 0


class CellResult(NamedTuple):
    """One evaluated cell under one metric."""

    cell: str
    metric: str
    value: float
    n: int


class TrainingRow(NamedTuple):
    """A training record joined with its run key, as read back."""

    key: RunKey
    record: TrainingRecord


class CellRow(NamedTuple):
    """A cell result joined with its run key, as read back."""

    experiment: str
    stage: str
    seed: int
    learning_rate: float
    cell: str
    metric: str
    value: float
    n: int


_TRAINING_HEADER = [
    "experiment",
    "stage",
    "seed",
    "learning_rate",
    "steps_trained",
    "best_validation",
    "stop_step",
    "n_parameters",
    "tokens_seen",
    "fit_passed",
    "first_fit_step",
]
_CELLS_HEADER = [
    "experiment",
    "stage",
    "seed",
    "learning_rate",
    "cell",
    "metric",
    "value",
    "n",
]


# The value a migrated row takes for each column added after it was written.
_ADDED_COLUMN_DEFAULTS = {"first_fit_step": "0"}


def _migrate_header(path: Path, header: list[str]) -> None:
    """Bring a results file written under an older header up to ``header``.

    A file whose header is a strict prefix of ``header`` predates columns added
    since. It is rewritten under ``header``, and each row shorter than the
    header is padded with the added columns' defaults. Rows already as long as
    the header are kept as they are.

    Raises:
        ValueError: if the file's header is neither ``header`` nor a prefix of it.
    """
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    existing = rows[0] if rows else []
    if existing == header:
        return
    if existing != header[: len(existing)]:
        message = f"{path} has header {existing}, which is not a prefix of {header}"
        raise ValueError(message)
    padded = [
        record + [_ADDED_COLUMN_DEFAULTS[name] for name in header[len(record) :]]
        for record in rows[1:]
    ]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(padded)


class ResultsStore:
    """Append-only access to the two results files under one directory."""

    def __init__(self, directory: str | Path) -> None:
        """Open (creating if needed) the store under ``directory``."""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.training_path = self.directory / "training.csv"
        self.cells_path = self.directory / "runs.csv"

    def _append(self, path: Path, header: list[str], row: list[object]) -> None:
        fresh = not path.exists()
        if not fresh:
            _migrate_header(path, header)
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(header)
            writer.writerow(row)

    def completed(self, key: RunKey) -> bool:
        """Whether this run's training record is already present."""
        if not self.training_path.exists():
            return False
        with self.training_path.open() as handle:
            for row in csv.DictReader(handle):
                if (
                    row["experiment"] == key.experiment
                    and row["stage"] == key.stage
                    and int(row["seed"]) == key.seed
                    and float(row["learning_rate"]) == key.learning_rate
                ):
                    return True
        return False

    def record_training(self, key: RunKey, record: TrainingRecord) -> None:
        """Record a completed run, rejecting a key already recorded.

        Args:
            key: the run's identity.
            record: the training outcome.

        Raises:
            ValueError: if the key is already recorded, so a resumed matrix
                must skip completed work, never duplicate it.
        """
        if self.completed(key):
            message = f"run already recorded: {key}"
            raise ValueError(message)
        self._append(
            self.training_path,
            _TRAINING_HEADER,
            [
                key.experiment,
                key.stage,
                key.seed,
                key.learning_rate,
                record.steps_trained,
                record.best_validation,
                record.stop_step,
                record.n_parameters,
                record.tokens_seen,
                record.fit_passed,
                record.first_fit_step,
            ],
        )

    def record_cells(self, key: RunKey, results: list[CellResult]) -> None:
        """Append one run's evaluated cells."""
        for result in results:
            self._append(
                self.cells_path,
                _CELLS_HEADER,
                [
                    key.experiment,
                    key.stage,
                    key.seed,
                    key.learning_rate,
                    result.cell,
                    result.metric,
                    result.value,
                    result.n,
                ],
            )

    def read_training(self) -> list[TrainingRow]:
        """Every recorded training row, in append order."""
        if not self.training_path.exists():
            return []
        with self.training_path.open() as handle:
            return [
                TrainingRow(
                    key=RunKey(
                        experiment=row["experiment"],
                        stage=row["stage"],
                        seed=int(row["seed"]),
                        learning_rate=float(row["learning_rate"]),
                    ),
                    record=TrainingRecord(
                        steps_trained=int(row["steps_trained"]),
                        best_validation=float(row["best_validation"]),
                        stop_step=int(row["stop_step"]),
                        n_parameters=int(row["n_parameters"]),
                        tokens_seen=int(row["tokens_seen"]),
                        fit_passed=row["fit_passed"] == "True",
                        first_fit_step=int(row.get("first_fit_step") or 0),
                    ),
                )
                for row in csv.DictReader(handle)
            ]

    def read_cells(self) -> list[CellRow]:
        """Every recorded cell row, in append order."""
        if not self.cells_path.exists():
            return []
        with self.cells_path.open() as handle:
            return [
                CellRow(
                    experiment=row["experiment"],
                    stage=row["stage"],
                    seed=int(row["seed"]),
                    learning_rate=float(row["learning_rate"]),
                    cell=row["cell"],
                    metric=row["metric"],
                    value=float(row["value"]),
                    n=int(row["n"]),
                )
                for row in csv.DictReader(handle)
            ]


# --- The rate an experiment reports ---


def tied_selection(store: ResultsStore, experiment: str) -> list[TrainingRow]:
    """The selection rows that tie for the best validation on seed 0, smallest rate first."""
    rows = [
        row
        for row in store.read_training()
        if row.key.experiment == experiment and row.key.stage == "select"
    ]
    if not rows:
        return []
    best = max(row.record.best_validation for row in rows)
    tied = [row for row in rows if row.record.best_validation == best]
    return sorted(tied, key=lambda row: row.key.learning_rate)


def reported_rate(store: ResultsStore, experiment: str) -> float | None:
    """The rate an experiment reports, by the tie rule.

    The rate with the best validation on seed 0. When rates tie there, every tied rate
    trains the final seeds, and the one with the best mean validation over its final
    seeds is reported; a further tie goes to the smaller rate. Before any tied rate
    has a final seed, the smallest tied rate.

    Args:
        store: the results store.
        experiment: the experiment's name.

    Returns:
        The reported rate, or None when the experiment has no selection rows.
    """
    tied = [row.key.learning_rate for row in tied_selection(store, experiment)]
    if not tied:
        return None
    finals: dict[float, list[float]] = {}
    for row in store.read_training():
        if row.key.experiment == experiment and row.key.stage == "final":
            finals.setdefault(row.key.learning_rate, []).append(row.record.best_validation)
    scored = [rate for rate in tied if rate in finals]
    if not scored:
        return tied[0]
    return max(scored, key=lambda rate: (sum(finals[rate]) / len(finals[rate]), -rate))
