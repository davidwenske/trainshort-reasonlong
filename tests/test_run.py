"""Tests for the ``run`` command line.

The tests check that fetching writes each dataset file once and retries a rate limit, that
each subcommand reaches its function with its arguments, the order ``reproduce`` runs in,
and the Edge Transformer's NoRA training subset.
"""

from __future__ import annotations

import hashlib
import urllib.error
from typing import TYPE_CHECKING

import run

if TYPE_CHECKING:
    import pathlib

    import pytest


def _recording_downloader(written: list[tuple[str, pathlib.Path]]) -> run.Downloader:
    def download(url: str, path: pathlib.Path) -> None:
        written.append((url, path))
        path.write_text(url)

    return download


def test_fetch_writes_each_file_once_and_skips_files_present(tmp_path: pathlib.Path) -> None:
    """Each named file is fetched from its base URL into the directory; a rerun fetches nothing."""
    written: list[tuple[str, pathlib.Path]] = []
    paths = run.fetch_nora(tmp_path, _recording_downloader(written))
    assert [p.name for p in paths] == list(run.NORA_FILES)
    assert all(p.parent == tmp_path / "nora" for p in paths)
    assert [url for url, _ in written] == [run.NORA_URL + name for name in run.NORA_FILES]
    assert all(p.read_text() == url for url, p in written)

    again = run.fetch_nora(tmp_path, _recording_downloader(written))
    assert again == paths
    assert len(written) == len(run.NORA_FILES)

    clutrr = run.fetch_clutrr(tmp_path, _recording_downloader(written))
    assert [p.name for p in clutrr] == list(run.CLUTRR_FILES)
    assert all(p.parent == tmp_path / "clutrr" / "gen_train23_test2to10" for p in clutrr)


def test_fetch_subcommands_reach_their_functions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parser routes each fetch subcommand with the data root it was given."""
    calls: list[tuple[str, pathlib.Path]] = []

    def fake_download(url: str, path: pathlib.Path) -> None:
        calls.append((url, path))
        path.write_text("")

    monkeypatch.setattr(run, "download", fake_download)
    assert run.main(["fetch-nora", "--data", str(tmp_path)]) == 0
    assert run.main(["fetch-clutrr", "--data", str(tmp_path)]) == 0
    names = sorted(path.name for _, path in calls)
    assert names == sorted([*run.NORA_FILES, *run.CLUTRR_FILES])


def test_matrix_subcommand_lists_and_plans_without_running(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``matrix --list`` prints registry names and ``--dry-run`` plans without a store."""
    assert run.main(["matrix", "--list"]) == 0
    listed = capsys.readouterr().out.split()
    assert "possession/fhm" in listed
    assert "possession/event-transformer" in listed

    assert run.main(["matrix", "possession/fhm", "--dry-run", "--results", str(tmp_path)]) == 0
    assert "projected upper bound" in capsys.readouterr().out
    assert not (tmp_path / "training.csv").exists()


def test_et_subset_is_the_seed_100_shuffle_prefix() -> None:
    """The rows the Edge Transformer saw: a seed-100 shuffle, first 12,000, whole below that."""
    for n_rows, digest in (
        (17712, "257c73564bc41cc976a88f24b33902d7a34378639bf246a10f23ef9e17c54934"),
        (18443, "d5ab3aa652f3b0969382ab39120ff6595f15a372dc2e4bb6deb5622da9e60c48"),
    ):
        chosen = run.et_subset(list(range(n_rows)))
        assert len(chosen) == run.ET_ROWS
        assert len(set(chosen)) == run.ET_ROWS
        assert hashlib.sha256(",".join(map(str, chosen)).encode()).hexdigest() == digest
    assert run.et_subset(list(range(216))) == list(range(216))


def test_nora_subcommands_reach_their_functions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NoRA subcommands reach their functions with the seed, both roots, and the store."""
    calls: list[tuple[object, ...]] = []

    def rules(seed: int, data: pathlib.Path, results: pathlib.Path) -> None:
        calls.append(("rules", seed, data, results))

    def constraints(seed: int, data: pathlib.Path, results: pathlib.Path) -> None:
        calls.append(("constraints", seed, data, results))

    def score(
        seed: int, data: pathlib.Path, results: pathlib.Path, store: str, splits: tuple[str, ...]
    ) -> None:
        calls.append(("score", seed, data, results, store, tuple(splits)))

    monkeypatch.setattr(run, "nora_rules", rules)
    monkeypatch.setattr(run, "nora_constraints", constraints)
    monkeypatch.setattr(run, "nora_score", score)
    roots = ["--data", str(tmp_path / "d"), "--results", str(tmp_path / "r")]
    assert run.main(["nora-rules", "3", *roots]) == 0
    assert run.main(["nora-constraints", "3", *roots]) == 0
    assert run.main(["nora-score", "3", *roots]) == 0
    assert run.main(["nora-score", "4", "--split", "bl", "--store", "sets", *roots]) == 0
    assert calls == [
        ("rules", 3, tmp_path / "d", tmp_path / "r"),
        ("constraints", 3, tmp_path / "d", tmp_path / "r"),
        ("score", 3, tmp_path / "d", tmp_path / "r", "bundles", tuple(run.NORA_SPLITS)),
        ("score", 4, tmp_path / "d", tmp_path / "r", "sets", ("bl",)),
    ]


def test_the_scores_file_keeps_one_row_per_seed_and_split_in_order(tmp_path: pathlib.Path) -> None:
    """A rescored seed and split replaces its row; rows sort by seed, then by split."""
    row: dict[str, object] = dict.fromkeys(run.SCORES_HEADER, 0)
    for seed, split, exact in ((1, "depth", 5), (0, "bl", 6), (0, "opec", 7), (0, "bl", 8)):
        run.write_scores(tmp_path, {**row, "seed": seed, "split": split, "exact": exact}, "s.csv")
    lines = (tmp_path / "s.csv").read_text().splitlines()
    assert lines[0] == ",".join(run.SCORES_HEADER)
    assert [tuple(line.split(",")[:4]) for line in lines[1:]] == [
        ("0", "opec", "0", "7"),
        ("0", "bl", "0", "8"),
        ("1", "depth", "0", "5"),
    ]


def test_reproduce_runs_the_matrix_then_nora_at_every_seed_then_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``reproduce`` runs the matrix, NoRA at each seed, the reference, and the capacity test."""
    log: list[object] = []

    def execute(specs: list[object], seeds: int, results: str) -> None:
        del seeds, results
        log.append(len(specs))

    def rules(seed: int, data: pathlib.Path, results: pathlib.Path) -> None:
        del data, results
        log.append(("rules", seed))

    def constraints(seed: int, data: pathlib.Path, results: pathlib.Path) -> None:
        del data, results
        log.append(("constraints", seed))

    def score(seed: int, data: pathlib.Path, results: pathlib.Path, store: str = "bundles") -> None:
        del data, results
        log.append(("score", seed, store))

    def reference(results: pathlib.Path) -> None:
        del results
        log.append(("reference",))

    def capacity(results: pathlib.Path) -> None:
        del results
        log.append(("capacity",))

    monkeypatch.setattr(run.matrix, "execute", execute)
    monkeypatch.setattr(run, "capacity", capacity)
    monkeypatch.setattr(run, "nora_rules", rules)
    monkeypatch.setattr(run, "nora_constraints", constraints)
    monkeypatch.setattr(run, "nora_score", score)
    monkeypatch.setattr(run, "reference", reference)
    assert run.main(["reproduce", "--seeds", "2"]) == 0
    assert log[0] == len(run.registry.EXPERIMENTS)
    assert log[1:] == [
        *(
            item
            for seed in range(2)
            for item in (
                ("rules", seed),
                ("constraints", seed),
                ("score", seed, "bundles"),
                ("score", seed, "sets"),
            )
        ),
        ("reference",),
        ("capacity",),
    ]


def test_capacity_subcommand_reaches_its_function(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``capacity`` subcommand reaches its function with the results root."""
    calls: list[pathlib.Path] = []
    monkeypatch.setattr(run, "capacity", calls.append)
    assert run.main(["capacity", "--results", str(tmp_path / "r")]) == 0
    assert calls == [tmp_path / "r"]


def test_timing_times_every_sequence_model_and_writes_one_row_each(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``timing`` times each sequence model of the registry and writes its row."""
    timed: list[str] = []

    def time_model(spec: run.registry.ExperimentSpec) -> run.experiments.timing.TimingRow:
        timed.append(spec.name)
        return run.experiments.timing.TimingRow(spec.name, 10.0, 60.0, 0.1)

    monkeypatch.setattr(run.experiments.timing, "time_model", time_model)
    assert run.main(["timing", "--results", str(tmp_path)]) == 0
    assert timed == [spec.name for spec in run.registry.EXPERIMENTS if spec.kind == "baseline"]
    lines = (tmp_path / "timing.csv").read_text().splitlines()
    assert lines[0] == "experiment,short_seconds,long_seconds,seconds_per_step"
    assert lines[1:] == [f"{name},10.0,60.0,0.1000" for name in timed]


def test_reference_subcommand_reaches_its_function(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``reference`` subcommand reaches its function with the results root."""
    calls: list[pathlib.Path] = []
    monkeypatch.setattr(run, "reference", calls.append)
    assert run.main(["reference", "--results", str(tmp_path / "r")]) == 0
    assert calls == [tmp_path / "r"]


def test_download_retries_a_rate_limited_response(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 429 is retried after the server's Retry-After delay, and the file lands whole."""
    attempts: list[str] = []
    waits: list[float] = []

    class Response:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def read(self, size: int) -> bytes:
            chunk, self.body = self.body[:size], self.body[size:]
            return chunk

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def urlopen(url: str) -> Response:
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "2"}, None)  # type: ignore[arg-type]
        return Response(b"rows")

    monkeypatch.setattr(run.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(run.time, "sleep", waits.append)
    run.download("https://example/file.csv", tmp_path / "file.csv")
    assert len(attempts) == 3
    assert waits == [2.0, 2.0]
    assert (tmp_path / "file.csv").read_bytes() == b"rows"
    assert not (tmp_path / "file.csv.part").exists()
