"""Command-line entry point for fetching the data and writing the results.

Every result in ``results/`` is written by a subcommand here, and the two
datasets are fetched into ``data/`` by ``fetch-clutrr`` and ``fetch-nora``,
never shipped::

    python src/run.py fetch-clutrr
    python src/run.py fetch-nora
    python src/run.py matrix --all
    python src/run.py matrix possession/fhm --dry-run
    python src/run.py matrix --status

    python src/run.py nora-rules 0
    python src/run.py nora-constraints 0
    python src/run.py nora-score 0
    python src/run.py nora-score 0 --store sets
    python src/run.py reference
    python src/run.py capacity
    python src/run.py timing
    python src/run.py reproduce

``matrix`` selects experiments by name or glob over the registry, plans
them, reports progress, or runs them into the results store, resuming
past completed runs. ``nora-rules`` trains one seed's rule controllers on
the training rows the Edge Transformer was trained on and writes the rules
they keep. ``nora-constraints`` trains that seed's constraint controller on
those rules. ``nora-score`` scores the four held-out splits, on the rows
the Edge Transformer was scored on, with the seed's rules and constraints;
with ``--store sets`` a Python set holds each story's facts in the store's
place. ``reference`` writes the guess by recency on possession.
``capacity`` writes the capacity test of Appendix B.1, and
``timing`` the time per training step of each sequence model (Appendix
C.4). ``reproduce`` runs the whole matrix, then NoRA at every seed, then
the reference and the capacity test.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

# The stores run on the accelerator without reserving its memory.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

import experiments.capacity
import experiments.reference
import experiments.timing
import nora.constraint_controller
import nora.data
import nora.rule_controllers
import nora.rules
import nora.scoring
import nora.solve
import nora.stories
import tasks.possession
from experiments import matrix, registry, results_io

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nora.data import Instance

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# CLUTRR (Sinha et al., 2019), CC BY-NC 4.0: the ``gen_train23_test2to10``
# configuration as the Hugging Face ``CLUTRR/v1`` loading script fetches it.
CLUTRR_URL = (
    "https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/main/"
    "gen_train23_test2to10/"
)
CLUTRR_FILES = ("train.csv", "validation.csv", "test.csv")
CLUTRR_DIRECTORY = Path("clutrr") / "gen_train23_test2to10"

# NoRA (Das et al., 2025), CC BY-NC 2.0: the training split and the four
# held-out test splits with ambiguity, from the Hugging Face dataset.
NORA_URL = "https://huggingface.co/datasets/axd353/NoRA/resolve/main/"
NORA_FILES = (
    "training_data_all.csv",
    "test_subset1_OutOfSampleREasoningDepth.csv",
    "test_subset2_OutOfSampleREasoningWidth.csv",
    "test_subset3_2_OutOfSampleOPEC.csv",
    "test_subset3_OutOfSampleBL.csv",
)
NORA_DIRECTORY = Path("nora")
NORA_TRAINING = NORA_FILES[0]
NORA_SPLITS = {
    "opec": "test_subset3_2_OutOfSampleOPEC.csv",
    "depth": "test_subset1_OutOfSampleREasoningDepth.csv",
    "width": "test_subset2_OutOfSampleREasoningWidth.csv",
    "bl": "test_subset3_OutOfSampleBL.csv",
}

# The rows the Edge Transformer was trained and scored on: the NoRA
# authors' split notebook shuffles every file with this seed and keeps
# the first 12,000 rows, which cuts only the training split and Test-BL.
ET_SEED = 100
ET_ROWS = 12_000

# NoRA's files: one folder per seed under ``results/nora`` holds the rules and
# the constraints that seed's controllers keep.
NORA_RESULTS = Path("nora")
NORA_RULES = "rules.txt"
NORA_CONSTRAINTS = "constraints.txt"

# What holds a story's facts when a split is scored: the store's bundles, or a
# Python set in their place (Section 3.4).
BUNDLES, SETS = "bundles", "sets"
NORA_SCORES = {BUNDLES: "nora_scores.csv", SETS: "nora_scores_sets.csv"}

# One row per seed and split: the questions scored and their exact-match count,
# the wrong answers with an extra relation and with a missing one, the questions
# hard by the NoRA paper's Definition 1, read off each question's released
# derivation, with their exact-match count, and the numbers of rules and
# constraints the seed keeps.
SCORES_HEADER: tuple[str, ...] = (
    "seed",
    "split",
    "questions",
    "exact",
    "over",
    "under",
    "hard_questions",
    "hard_exact",
    "rules",
    "constraints",
)

# A function that fetches one URL into one path, injectable by the tests.
Downloader = Callable[[str, Path], None]

CHUNK_BYTES = 1 << 20

# Rate-limited (429) and server-side (500, 502, 503, 504) responses are
# retried after the server's Retry-After delay, or this many seconds when it
# names none.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_ATTEMPTS = 6
RETRY_SECONDS = 10.0


def download(url: str, path: Path) -> None:
    """Stream one URL into a file, written whole or not at all, retrying RETRY_STATUSES."""
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url) as response, partial.open("wb") as out:
                while chunk := response.read(CHUNK_BYTES):
                    out.write(chunk)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUSES or attempt == RETRY_ATTEMPTS:
                raise
            delay = float(error.headers.get("Retry-After") or RETRY_SECONDS)
            print(f"[fetch] {url} answered {error.code}, retrying in {delay:.0f}s")
            time.sleep(delay)
            continue
        partial.replace(path)
        return


def _fetch(
    base_url: str, names: Sequence[str], directory: Path, downloader: Downloader | None
) -> list[Path]:
    fetch_one = downloader or download
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name in names:
        path = directory / name
        if path.exists():
            print(f"[fetch] {path} present, skipped")
        else:
            print(f"[fetch] {base_url}{name} -> {path}")
            fetch_one(base_url + name, path)
        paths.append(path)
    return paths


def fetch_clutrr(data_root: Path, downloader: Downloader | None = None) -> list[Path]:
    """Fetch the CLUTRR configuration's three split files, through ``download`` unless given.

    Skips any file already present.
    """
    return _fetch(CLUTRR_URL, CLUTRR_FILES, data_root / CLUTRR_DIRECTORY, downloader)


def fetch_nora(data_root: Path, downloader: Downloader | None = None) -> list[Path]:
    """Fetch the NoRA training and four held-out test splits, through ``download`` unless given.

    Skips any file already present.
    """
    return _fetch(NORA_URL, NORA_FILES, data_root / NORA_DIRECTORY, downloader)


def run_matrix(arguments: argparse.Namespace) -> int:
    """List, report, plan, or execute the selected experiments."""
    if arguments.list:
        for spec in registry.EXPERIMENTS:
            print(spec.name)
        return 0
    if arguments.status:
        print(matrix.format_status(results_io.ResultsStore(arguments.results)))
        return 0
    patterns = list(arguments.patterns) + (["--all"] if arguments.all else [])
    if not patterns:
        print("select experiments by name or pattern, or pass --all or --list", file=sys.stderr)
        return 2
    specs = matrix.select_experiments(patterns)
    plan = matrix.build_plan(specs, arguments.seeds)
    total = sum(entry.estimated_seconds for entry in plan)
    print(
        f"{len(specs)} experiments, {sum(e.runs for e in plan)} runs, "
        f"projected upper bound {total / 3600:.1f} h"
    )
    for entry in plan:
        print(
            f"  {entry.experiment:<36} {entry.stage:<7} runs {entry.runs:>2}  "
            f"~{entry.estimated_seconds / 60:6.1f} min"
        )
    if arguments.dry_run:
        return 0
    matrix.execute(specs, arguments.seeds, arguments.results)
    return 0


def et_subset[T](rows: list[T]) -> list[T]:
    """The rows the Edge Transformer saw: all rows up to ``ET_ROWS``, else the shuffled prefix."""
    if len(rows) <= ET_ROWS:
        return rows
    order = np.random.RandomState(ET_SEED).choice(len(rows), size=len(rows), replace=False)
    return [rows[int(at)] for at in order[:ET_ROWS]]


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr, force=True
    )


def _render(rules: Sequence[nora.rules.Rule]) -> str:
    return "".join(nora.rules.render(rule) + "\n" for rule in rules)


def _nora_folder(results: Path, seed: int) -> Path:
    """The folder of one seed's rules and constraints."""
    return results / NORA_RESULTS / f"seed-{seed}"


def _nora_training(data: Path) -> list[Instance]:
    """The training questions the Edge Transformer was trained on."""
    return et_subset(list(nora.data.read_instances(data / NORA_DIRECTORY / NORA_TRAINING)))


def nora_rules(seed: int, data: Path, results: Path) -> None:
    """Train one seed's rule controllers and write the rules they keep (Section 2.5).

    The controllers train in rounds (:func:`nora.rule_controllers.learn_rules`). Each
    round's kept rules are written to ``round-<n>.txt`` and the last round's to
    ``rules.txt``, under ``results/nora/seed-<seed>``.
    """
    _configure_logging()
    log = logging.getLogger("run")
    folder = _nora_folder(results, seed)
    folder.mkdir(parents=True, exist_ok=True)
    stories = tuple(nora.stories.gather(_nora_training(data)).values())
    started = time.perf_counter()

    def progress(number: int, step: int, loss: float) -> None:
        log.info("round %s step %s: loss %.1f", number, step, loss)

    def report(
        round_: nora.rule_controllers.RoundReport,
        rules: tuple[nora.rules.Rule, ...],
        _state: nora.rule_controllers.RoundState,
    ) -> None:
        (folder / f"round-{round_.number}.txt").write_text(_render(rules))
        log.info(
            "round %s: %s if-parts, %s rules considered, %s kept (%s added, %s dropped, "
            "%s dropped so far), loss %.1f to %.1f, %.0fs",
            round_.number,
            round_.if_parts,
            round_.considered,
            round_.kept,
            round_.added,
            round_.dropped,
            round_.dropped_so_far,
            round_.loss_first,
            round_.loss_last,
            time.perf_counter() - started,
        )

    rules, reports, _controllers = nora.rule_controllers.learn_rules(
        stories, seed=seed, on_round=report, on_progress=progress
    )
    (folder / NORA_RULES).write_text(_render(rules))
    log.info(
        "seed %s over %s stories: %s rules after %s rounds, %.0fs",
        seed,
        len(stories),
        len(rules),
        len(reports),
        time.perf_counter() - started,
    )


def nora_constraints(seed: int, data: Path, results: Path) -> None:
    """Train one seed's constraint controller on its rules and write the constraints it keeps.

    Reads ``rules.txt`` from ``results/nora/seed-<seed>`` and writes
    ``constraints.txt`` beside it (:func:`nora.constraint_controller.learn_constraints`).
    """
    _configure_logging()
    log = logging.getLogger("run")
    folder = _nora_folder(results, seed)
    rules = nora.rules.parse_rules((folder / NORA_RULES).read_text())
    questions = _nora_training(data)
    by_story: dict[tuple[str, int], list[Instance]] = {}
    for question in questions:
        by_story.setdefault(question.story, []).append(question)
    started = time.perf_counter()
    rows = nora.constraint_controller.constraint_rows(list(by_story.values()), rules)
    log.info(
        "seed %s: %s constraints considered, %.0fs",
        seed,
        len(rows.considered),
        time.perf_counter() - started,
    )

    def progress(step: int, loss: float) -> None:
        log.info("step %s: loss %.1f", step, loss)

    learned = nora.constraint_controller.learn_constraints(
        rows, float(len(questions)), seed=seed, on_progress=progress
    )
    (folder / NORA_CONSTRAINTS).write_text(_render(learned.constraints))
    log.info(
        "seed %s: %s constraints kept, %.0fs",
        seed,
        len(learned.constraints),
        time.perf_counter() - started,
    )


def write_scores(results: Path, row: dict[str, object], name: str) -> None:
    """Replace or add this seed and split's row of the scores file ``name``, kept sorted."""
    path = results / name
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="") as handle:
            rows = [
                r
                for r in csv.DictReader(handle)
                if (r["seed"], r["split"]) != (str(row["seed"]), str(row["split"]))
            ]
    rows.append({key: str(row[key]) for key in SCORES_HEADER})
    order = {name: at for at, name in enumerate(NORA_SPLITS)}
    rows.sort(key=lambda r: (int(r["seed"]), order[r["split"]]))
    with path.open("w", newline="") as handle:
        writer: csv.DictWriter[str] = csv.DictWriter(handle, fieldnames=list(SCORES_HEADER))
        writer.writeheader()
        writer.writerows(rows)


def nora_score(
    seed: int,
    data: Path,
    results: Path,
    store: str = BUNDLES,
    splits: Sequence[str] = tuple(NORA_SPLITS),
) -> None:
    """Score the held-out splits with one seed's rules and constraints (Section 4.3).

    Each split is scored on the questions the Edge Transformer was scored on, and
    its row is written to ``results/nora_scores.csv``. With ``store`` set to
    ``sets``, a Python set holds each story's facts in the store's place
    (``nora.store.ScopedSetStore``, Section 3.4) and the rows go to
    ``results/nora_scores_sets.csv``.
    """
    _configure_logging()
    log = logging.getLogger("run")
    folder = _nora_folder(results, seed)
    rules = nora.rules.parse_rules((folder / NORA_RULES).read_text())
    constraints = nora.rules.parse_rules((folder / NORA_CONSTRAINTS).read_text())

    def answer(
        instances: Sequence[Instance], program: Sequence[nora.rules.Rule]
    ) -> list[nora.solve.Verdict]:
        return nora.solve.answer_split(instances, program, exact=store == SETS)

    for split in splits:
        questions = et_subset(
            list(nora.data.read_instances(data / NORA_DIRECTORY / NORA_SPLITS[split]))
        )
        started = time.perf_counter()
        scores = nora.scoring.score_many(questions, (*rules, *constraints), answer)
        hits, total = nora.scoring.overall(scores)
        over = sum(1 for s in scores if not s.exact and s.answered > s.gold)
        under = sum(1 for s in scores if not s.exact and s.answered < s.gold)
        hard = [s for s in scores if s.hard_published]
        write_scores(
            results,
            {
                "seed": seed,
                "split": split,
                "questions": total,
                "exact": hits,
                "over": over,
                "under": under,
                "hard_questions": len(hard),
                "hard_exact": sum(s.exact for s in hard),
                "rules": len(rules),
                "constraints": len(constraints),
            },
            NORA_SCORES[store],
        )
        log.info(
            "seed %s on %s (%s): exact %s/%s = %.4f, %s over, %s under, hard %s/%s, %.0fs",
            seed,
            split,
            store,
            hits,
            total,
            hits / total,
            over,
            under,
            sum(s.exact for s in hard),
            len(hard),
            time.perf_counter() - started,
        )


def reference(results: Path) -> None:
    """Write the guess by recency on possession to ``results/reference.csv`` (Section 4.1)."""
    _configure_logging()
    log = logging.getLogger("run")
    started = time.perf_counter()
    rows = experiments.reference.possession_rows(tasks.possession.build_concept_pools(seed=0))
    results.mkdir(parents=True, exist_ok=True)
    experiments.reference.write_reference(results / "reference.csv", rows)
    log.info("reference: %s rows, %.0fs", len(rows), time.perf_counter() - started)


def capacity(results: Path) -> None:
    """Write the capacity test to ``results/capacity.csv`` (Appendix B.1)."""
    _configure_logging()
    log = logging.getLogger("run")
    started = time.perf_counter()
    rows = experiments.capacity.capacity_rows()
    results.mkdir(parents=True, exist_ok=True)
    experiments.capacity.write_capacity(results / "capacity.csv", rows)
    for row in rows:
        log.info(
            "%s read, %s (%s codes): computed %s, probed %s",
            row.read,
            row.codebook,
            row.codes,
            row.computed,
            list(row.probed),
        )
    log.info("capacity: %s rows, %.0fs", len(rows), time.perf_counter() - started)


def timing(results: Path) -> None:
    """Write each sequence model's time per training step to ``results/timing.csv``."""
    _configure_logging()
    log = logging.getLogger("run")
    rows: list[experiments.timing.TimingRow] = []
    for spec in registry.EXPERIMENTS:
        if spec.kind == "baseline":
            rows.append(experiments.timing.time_model(spec))
            log.info("%s: %.4f s a step", spec.name, rows[-1].seconds_per_step)
    results.mkdir(parents=True, exist_ok=True)
    experiments.timing.write_timing(results / "timing.csv", rows)


def reproduce(data: Path, results: Path, seeds: int) -> None:
    """Run the matrix, NoRA at every seed, the reference, and the capacity test."""
    matrix.execute(list(registry.EXPERIMENTS), seeds, str(results))
    for seed in range(seeds):
        nora_rules(seed, data, results)
        nora_constraints(seed, data, results)
        nora_score(seed, data, results)
        nora_score(seed, data, results, store=SETS)
    reference(results)
    capacity(results)


def build_parser() -> argparse.ArgumentParser:
    """The parser, one subparser per subcommand."""
    parser = argparse.ArgumentParser(prog="run.py", description=(__doc__ or "").split("::")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    for name, helptext in (
        (
            "fetch-clutrr",
            "download the CLUTRR split files into data/, skipping any file already present",
        ),
        (
            "fetch-nora",
            "download the NoRA split files into data/, skipping any file already present",
        ),
    ):
        fetch = commands.add_parser(name, help=helptext)
        fetch.add_argument("--data", type=Path, default=DATA, help="the data root")

    grid = commands.add_parser("matrix", help="plan, report, or run the experiment matrix")
    grid.add_argument("patterns", nargs="*", help="experiment names or glob patterns")
    grid.add_argument("--all", action="store_true", help="select every experiment")
    grid.add_argument("--list", action="store_true", help="list experiment names")
    grid.add_argument("--dry-run", action="store_true", help="plan only, run nothing")
    grid.add_argument("--status", action="store_true", help="report progress, run nothing")
    grid.add_argument("--seeds", type=int, default=registry.FINAL_SEEDS)
    grid.add_argument("--results", default=str(RESULTS), help="the results directory")

    rules = commands.add_parser("nora-rules", help="train one seed's NoRA rule controllers")
    constraints = commands.add_parser(
        "nora-constraints", help="train one seed's NoRA constraint controller on its rules"
    )
    score = commands.add_parser(
        "nora-score", help="score the NoRA splits with one seed's rules and constraints"
    )
    for command in (rules, constraints, score):
        command.add_argument("seed", type=int, help="the seed")
    score.add_argument(
        "--split",
        choices=tuple(NORA_SPLITS),
        action="append",
        help="a held-out split to score, repeatable; all four by default",
    )
    score.add_argument(
        "--store",
        choices=(BUNDLES, SETS),
        default=BUNDLES,
        help="what holds a story's facts: the store's bundles, or a Python set in their place",
    )
    measure = commands.add_parser(
        "reference", help="write the guess by recency on possession (Section 4.1)"
    )
    probe = commands.add_parser("capacity", help="write the capacity test of Appendix B.1")
    clock = commands.add_parser(
        "timing", help="write each sequence model's time per training step (Appendix C.4)"
    )
    for command in (measure, probe, clock):
        command.add_argument("--results", type=Path, default=RESULTS, help="the results root")
    whole = commands.add_parser(
        "reproduce",
        help="run the matrix (resuming recorded runs), NoRA at every seed, the reference, "
        "and the capacity test",
    )
    whole.add_argument("--seeds", type=int, default=registry.FINAL_SEEDS)
    for command in (rules, constraints, score, whole):
        command.add_argument("--data", type=Path, default=DATA, help="the data root")
        command.add_argument("--results", type=Path, default=RESULTS, help="the results root")
    return parser


def main(argv: list[str] | None = None) -> int:
    """The command-line entry point."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "fetch-clutrr":
        fetch_clutrr(arguments.data)
        return 0
    if arguments.command == "fetch-nora":
        fetch_nora(arguments.data)
        return 0
    if arguments.command == "nora-rules":
        nora_rules(arguments.seed, arguments.data, arguments.results)
        return 0
    if arguments.command == "nora-constraints":
        nora_constraints(arguments.seed, arguments.data, arguments.results)
        return 0
    if arguments.command == "nora-score":
        nora_score(
            arguments.seed,
            arguments.data,
            arguments.results,
            arguments.store,
            arguments.split or tuple(NORA_SPLITS),
        )
        return 0
    if arguments.command == "reference":
        reference(arguments.results)
        return 0
    if arguments.command == "capacity":
        capacity(arguments.results)
        return 0
    if arguments.command == "timing":
        timing(arguments.results)
        return 0
    if arguments.command == "reproduce":
        reproduce(arguments.data, arguments.results, arguments.seeds)
        return 0
    return run_matrix(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
