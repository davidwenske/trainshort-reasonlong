"""NoRA's training stories, and how well a set of rules explains their answers.

:func:`gather` groups the training questions into stories. :func:`fit` files every
story in the fact store, applies the rules until no new fact is derived, and counts
the answers' relations the stories then hold and the relations they hold outside an
answer. Stories are closed in groups, one scope each, in a pool of worker processes.
"""

from __future__ import annotations

import atexit
import hashlib
import multiprocessing
import multiprocessing.pool
import os
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import nora.codes
import nora.fact_store
import nora.solve

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from nora.data import Fact, Instance
    from nora.keys import Key
    from nora.rules import Rule


GROUP = 8
WORKER_TASKS = 16


@dataclass(frozen=True)
class Story:
    """A story's explicit facts and its labeled pairs, each with its gold relation set."""

    facts: tuple[Fact, ...]
    pairs: tuple[tuple[int, int, frozenset[str]], ...]


@dataclass(frozen=True)
class Fit:
    """Labeled positives in the closed stories, explicit or derived, and relations outside gold."""

    positives: int
    violations: int


def gather(instances: Iterable[Instance]) -> dict[tuple[str, int], Story]:
    """Group instances into stories with their labeled pairs."""
    facts: dict[tuple[str, int], tuple[Fact, ...]] = {}
    pairs: dict[tuple[str, int], list[tuple[int, int, frozenset[str]]]] = {}
    for instance in instances:
        facts.setdefault(instance.story, instance.facts)
        pairs.setdefault(instance.story, []).append((*instance.query, instance.gold))
    return {key: Story(facts[key], tuple(pairs[key])) for key in facts}


def story_groups(stories: Sequence[Story], group: int = GROUP) -> list[tuple[Story, ...]]:
    """The stories in order, cut into groups that are each closed in one store."""
    return [tuple(stories[start : start + group]) for start in range(0, len(stories), group)]


def _run[T](task: Callable[..., T], jobs: Sequence[tuple[object, ...]]) -> list[T]:
    """Each job's result in order, one job in this process, more in the worker pool."""
    if len(jobs) <= 1:
        return [task(job) for job in jobs]
    return list(worker_pool().run(task, list(jobs)))


@cache
def worker_pool() -> _Workers:
    """The worker pool, one per process, its workers kept off the accelerator.

    One worker per two logical cores, since a task holds every story's
    closure of its group and the workers' peaks add. A worker retires after
    `WORKER_TASKS` jobs, so its heap never grows across a long run.
    """
    workers = max(1, (os.process_cpu_count() or 4) // 2)
    nora.solve.single_threaded_workers()
    pool = multiprocessing.get_context("forkserver").Pool(
        workers, initializer=nora.solve.pin_worker, maxtasksperchild=WORKER_TASKS
    )
    atexit.register(pool.terminate)
    return _Workers(pool)


class _Workers:
    """A pool that runs jobs in order."""

    def __init__(self, pool: multiprocessing.pool.Pool) -> None:
        self._pool = pool

    def run[T](self, task: Callable[..., T], jobs: Sequence[tuple[object, ...]]) -> Iterable[T]:
        """Each job's result, in job order."""
        return self._pool.imap(task, jobs)


_WORKER_CODES: dict[tuple[int, int], nora.codes.Codes] = {}


type StoreShape = tuple[int, int, int]


def store_shape(codes: nora.codes.Codes | None) -> StoreShape:
    """The bins, the seed, and the presence capacity the workers' stores take from the codebook.

    The capacity is computed here once, so no worker recomputes it.
    """
    bins = codes.n_bins if codes is not None else nora.codes.DEFAULT_BINS
    seed = codes.seed if codes is not None else 0
    return bins, seed, nora.fact_store.presence_capacity(bins, nora.fact_store.PRESENCE_FLOOR, seed)


def closed_snapshots(
    batch: tuple[Story, ...], rules: Sequence[Rule], shape: StoreShape
) -> tuple[dict[int, nora.solve.Closure], dict[int, nora.solve.Snapshot]]:
    """Close one group of stories in one store, a scope each, inside the worker."""
    bins, seed, capacity = shape
    codes = _WORKER_CODES.get((bins, seed))
    if codes is None:
        codes = nora.codes.Codes(bins, seed, nora.fact_store.WORKER_BACKEND)
        _WORKER_CODES[bins, seed] = codes
    store = nora.fact_store.FactStore(
        codes=codes,
        n_bins=bins,
        seed=seed,
        capacity=capacity,
        backend=nora.fact_store.WORKER_BACKEND,
    )
    store.add_scoped({scope: story.facts for scope, story in enumerate(batch)})
    closed = nora.solve.close_many(store, rules, range(len(batch)))
    return closed, nora.solve.snapshots(store)


def key_digest(key: Key) -> int:
    """A 64-bit digest of a key that every process computes alike."""
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big")


def _fit_group(job: tuple[tuple[Story, ...], tuple[Rule, ...], StoreShape]) -> tuple[int, int]:
    """One group's gold relations, explicit or derived, and violations, counted in the worker."""
    batch, rules, shape = job
    _, reads = closed_snapshots(batch, rules, shape)
    positives = 0
    violations = 0
    for scope, story in enumerate(batch):
        held = reads[scope].held()
        for subject, target, gold in story.pairs:
            derived = {relation for relation, concepts in held if concepts == (subject, target)}
            positives += len(derived & gold)
            violations += len(derived - gold)
    return positives, violations


def fit(
    stories: Sequence[Story], rules: Sequence[Rule], codes: nora.codes.Codes | None = None
) -> Fit:
    """Close every story under the rules and count the closure's gold relations and violations."""
    shape = store_shape(codes)
    jobs = [(batch, tuple(rules), shape) for batch in story_groups(stories)]
    positives = 0
    violations = 0
    for found, wrong in _run(_fit_group, jobs):
        positives += found
        violations += wrong
    return Fit(positives, violations)
