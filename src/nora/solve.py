"""Answer NoRA questions by reads of the fact store (Sections 2.5 and 3.3).

A story's facts are filed in a fact store. A rule's if-part is walked from its
bound concepts, one lookup per fact in the round's batched read: a bound subject
reads its values under the fact's relation, a bound value reads its subjects
from the reversed key, and a fact with neither bound reads every key of its
relation. Every then-part the walk reaches is written back by the store's
edit, and rounds repeat until the edit writes nothing. The first round reads
every key in one batched read, and each later round rereads only the keys the
last edit touched.

A story with ambiguous facts is answered once for each version of it, a copy
with every ambiguous fact settled one way. A version in which a constraint's
if-part holds after the last round is dropped. Many versions and questions
share one store, each in its own scope, so a round is one read and one edit
for all of them. A question's answer is the relations between its two concepts
that hold in every version left.
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing
import multiprocessing.pool
import os
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax

import nora.codes
import nora.fact_store
import nora.store
from nora.rules import is_placeholder

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from nora.data import Choice, Concept, Fact, Instance
    from nora.rules import Rule, RuleFact
    from nora.store import Unary

logger = logging.getLogger(__name__)

type Binding = dict[str, Concept]
type Values = dict[tuple[Concept, str, bool], tuple[Concept, ...]]
GROUP = 2
PROGRESS_GROUPS = 200
SCORER_TASKS = 64
WORKER_THREADS = 1
# A worker's resident memory peaks at 1.37 GiB on a job of two rows with 63
# versions each, the largest in Test-W. Sixteen such workers at once exhaust
# a 30 GiB host, so the pool takes the workers available memory affords
# under this budget, after a reserve for the parent and the rest of the
# machine, up to one per logical core.
WORKER_BUDGET = 2 * 2**30
MEMORY_RESERVE = 4 * 2**30
WORKERS_VARIABLE = "NORA_SCORER_WORKERS"


def scorer_workers(available: int | None, cores: int, override: str | None = None) -> int:
    """How many scoring workers to run: the count `override` names, else what memory affords.

    What memory affords is at most one per core, and one per core when
    memory is unknown.

    Args:
        available: The host's available memory in bytes, or None when unknown.
        cores: The logical cores.
        override: An explicit count, from the environment.
    """
    if override:
        return max(1, int(override))
    if available is None:
        return max(1, cores)
    return max(1, min(cores, (available - MEMORY_RESERVE) // WORKER_BUDGET))


def available_memory() -> int | None:
    """The host's available memory in bytes from the kernel, or None where it is not reported."""
    try:
        with Path("/proc/meminfo").open(encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


@dataclass(frozen=True)
class Origin:
    """The rule index and the ground if-part facts that derived a fact."""

    rule: int
    support: tuple[Fact, ...]


@dataclass(frozen=True)
class Closure:
    """A scope closed under the definite rules, with each derived fact's origin.

    `consistent` is whether no constraint if-part reads present in it, and
    `reads` counts the store's reads spent closing every scope of the call.
    """

    origin: dict[Fact, Origin]
    consistent: bool
    reads: int


@dataclass(frozen=True)
class Verdict:
    """What the versions of an instance's story hold together, read from their stores.

    `hard` is Definition 1 of the NoRA paper: a choice fact supports the
    query fact in some consistent version, and some version does not derive it.
    `reads` is the instance's share of the reads its group's store spent,
    so the shares of a group sum to the store's reads.
    """

    versions: int
    consistent: int
    entailed: frozenset[Fact]
    relations: frozenset[str]
    hard: bool
    reads: int


def snapshots(store: nora.store.ScopedStore) -> dict[int, Snapshot]:
    """One batched read of the store, split by scope."""
    reads = _Round(store)
    return {scope: reads.scope(scope) for scope in reads.scopes()}


def _ground(relation: str, subject: Concept, value: Concept) -> Fact:
    """The fact a subject's key and its read value stand for."""
    return (relation, (subject,) if value == relation else (subject, value))


class _Round:
    """The reads of one round, every key of every scope read once."""

    def __init__(self, store: nora.store.ScopedStore) -> None:
        self._scopes: dict[int, Values] = {}
        for (scope, subject, relation, reverse), values in store.read_all().items():
            self._scopes.setdefault(scope, {})[subject, relation, reverse] = values

    def scope(self, scope: int) -> Snapshot:
        """One scope's reads."""
        return Snapshot(self._scopes.get(scope, {}))

    def scopes(self) -> Sequence[int]:
        """Every scope read."""
        return sorted(self._scopes)


class Snapshot:
    """One scope's reads of a round, answering the `Reads` protocol of `nora.store`.

    The ground facts under each forward key and each reverse key are built
    once, so a rule fact's candidates are one lookup.
    """

    def __init__(self, values: Values) -> None:
        self._values = values
        self._by_relation: dict[str, list[Fact]] = {}
        self._forward: dict[tuple[Concept, str], list[Fact]] = {}
        self._backward: dict[tuple[Concept, str], list[Fact]] = {}
        self._unary: dict[Concept, set[Unary]] = {}
        self._touching: dict[Concept, list[Fact]] = {}
        for (subject, relation, reverse), found in values.items():
            if reverse:
                self._backward[subject, relation] = [
                    _ground(relation, value, subject) for value in found
                ]
                continue
            facts = [_ground(relation, subject, value) for value in found]
            self._forward[subject, relation] = facts
            self._by_relation.setdefault(relation, []).extend(facts)
            for fact in facts:
                concepts = fact[1]
                if len(concepts) == 1 or isinstance(concepts[1], str):
                    text = None if len(concepts) == 1 else str(concepts[1])
                    self._unary.setdefault(subject, set()).add((relation, text))
                else:
                    for concept in concepts:
                        self._touching.setdefault(concept, []).append(fact)

    def held(self) -> frozenset[Fact]:
        """Every fact the store reads."""
        return frozenset(fact for facts in self._by_relation.values() for fact in facts)

    def touching(self, concept: int) -> Sequence[Fact]:
        """Every binary fact read with the concept at either end."""
        return tuple(self._touching.get(concept, ()))

    def unary(self, concept: int) -> frozenset[Unary]:
        """The concept's unary facts read, as (relation, value)."""
        return frozenset(self._unary.get(concept, ()))

    def mentions(self, relation: str) -> bool:
        """Whether any fact of the relation was read."""
        return relation in self._by_relation

    def candidates(self, rule_fact: _PreparedFact, binding: Binding) -> Sequence[Fact]:
        """The ground facts a rule fact can match, read from its bound end."""
        subject = (
            binding.get(rule_fact.subject) if rule_fact.subject_placeholder else rule_fact.subject
        )
        value = binding.get(rule_fact.value) if rule_fact.value_placeholder else rule_fact.value
        if subject is not None:
            if value is None:
                return self._forward.get((subject, rule_fact.relation), ())
            if value in self._values.get((subject, rule_fact.relation, False), ()):
                return (_ground(rule_fact.relation, subject, value),)
            return ()
        if value is not None:
            return self._backward.get((value, rule_fact.relation), ())
        return self._by_relation.get(rule_fact.relation, ())


@dataclass(frozen=True, slots=True)
class _PreparedFact:
    """One if-part fact prepared for matching.

    `subject` and `value` are the concept names, the value being the
    relation's name for arity one, each flagged as a placeholder, and
    `placeholders` and `constants` pair each placeholder's name and each
    constant with its position among the concepts.
    """

    relation: str
    arity: int
    subject: str
    subject_placeholder: bool
    value: str
    value_placeholder: bool
    placeholders: tuple[tuple[str, int], ...]
    constants: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class _Plan:
    """A rule prepared for matching.

    `then_part_placeholders` flags each then-part concept, `inequalities` pairs the concepts
    that must differ, and `positions` lists the if-part positions in order.
    """

    if_part: tuple[_PreparedFact, ...]
    then_part: RuleFact | None
    then_part_placeholders: tuple[bool, ...]
    inequalities: tuple[tuple[str, str], ...]
    positions: tuple[int, ...]


def _prepare(rule_fact: RuleFact) -> _PreparedFact:
    relation, concepts = rule_fact
    value = relation if len(concepts) == 1 else concepts[1]
    placeholders = tuple((name, at) for at, name in enumerate(concepts) if is_placeholder(name))
    constants = tuple((name, at) for at, name in enumerate(concepts) if not is_placeholder(name))
    return _PreparedFact(
        relation,
        len(concepts),
        concepts[0],
        is_placeholder(concepts[0]),
        value,
        len(concepts) > 1 and is_placeholder(value),
        placeholders,
        constants,
    )


def _plan(rule: Rule) -> _Plan:
    """The rule prepared for matching."""
    then_part = rule.then_part
    return _Plan(
        tuple(_prepare(rule_fact) for rule_fact in rule.if_part),
        then_part,
        ()
        if then_part is None
        else tuple(is_placeholder(concept) for concept in then_part.concepts),
        tuple((pair.left, pair.right) for pair in rule.inequalities),
        tuple(range(len(rule.if_part))),
    )


def _seed(rule_fact: _PreparedFact, concepts: tuple[Concept, ...]) -> Binding | None:
    """The rule fact's placeholders bound to a delta fact's concepts, or None on a clash."""
    if len(concepts) != rule_fact.arity:
        return None
    for name, at in rule_fact.constants:
        if concepts[at] != name:
            return None
    binding: Binding = {}
    for name, at in rule_fact.placeholders:
        concept = concepts[at]
        bound = binding.get(name)
        if bound is None:
            binding[name] = concept
        elif bound != concept:
            return None
    return binding


def _extend(
    rule_fact: _PreparedFact, concepts: tuple[Concept, ...], binding: Binding
) -> Binding | None:
    """The binding extended at the rule fact's placeholders by a candidate read from its bound end.

    The candidate was read under the rule fact's bound concepts, so only the
    placeholders are bound or checked.
    """
    if len(concepts) != rule_fact.arity:
        return None
    extended = dict(binding)
    for name, at in rule_fact.placeholders:
        concept = concepts[at]
        bound = extended.get(name)
        if bound is None:
            extended[name] = concept
        elif bound != concept:
            return None
    return extended


def _matches(
    plan: _Plan, reads: Snapshot, delta: dict[str, list[Fact]] | None = None
) -> Iterator[tuple[Binding, tuple[Fact, ...]]]:
    """Yield every binding of the rule's if-part, each fact read from the bindings so far.

    At each step the if-part fact with the fewest candidates under the binding
    so far is matched next. With `delta`, the facts added last round by
    relation, only bindings that use at least one of them are walked: each
    if-part position in turn draws from the delta, the rest from the reads.
    """
    if delta is None:
        for binding, support in _walk(plan, reads, {}, {}, plan.positions):
            yield binding, _in_order(support)
        return
    seen: set[tuple[Fact, ...]] = set()
    for at, rule_fact in enumerate(plan.if_part):
        rest = tuple(position for position in plan.positions if position != at)
        for candidate in delta.get(rule_fact.relation, ()):
            binding = _seed(rule_fact, candidate[1])
            if binding is None:
                continue
            for found, support in _walk(plan, reads, binding, {at: candidate}, rest):
                ordered = _in_order(support)
                if ordered not in seen:
                    seen.add(ordered)
                    yield found, ordered


def _in_order(support: dict[int, Fact]) -> tuple[Fact, ...]:
    return tuple(support[at] for at in sorted(support))


def _walk(
    plan: _Plan,
    reads: Snapshot,
    binding: Binding,
    support: dict[int, Fact],
    remaining: tuple[int, ...],
) -> Iterator[tuple[Binding, dict[int, Fact]]]:
    """Match the remaining if-part positions, fewest candidates first, support by position."""
    if not remaining:
        if _apart(plan, binding):
            yield binding, support
        return
    if len(remaining) == 1:
        at = remaining[0]
        rule_fact = plan.if_part[at]
        for candidate in reads.candidates(rule_fact, binding):
            extended = _extend(rule_fact, candidate[1], binding)
            if extended is not None and _apart(plan, extended):
                yield extended, {**support, at: candidate}
        return
    at = remaining[0]
    candidates = reads.candidates(plan.if_part[at], binding)
    for other in remaining[1:]:
        if not candidates:
            return
        found = reads.candidates(plan.if_part[other], binding)
        if len(found) < len(candidates):
            at, candidates = other, found
    rule_fact = plan.if_part[at]
    rest = tuple(position for position in remaining if position != at)
    for candidate in candidates:
        extended = _extend(rule_fact, candidate[1], binding)
        if extended is not None:
            yield from _walk(plan, reads, extended, {**support, at: candidate}, rest)


def _apart(plan: _Plan, binding: Binding) -> bool:
    """Whether every inequality of the rule holds under the binding."""
    return all(
        binding.get(left, left) != binding.get(right, right) for left, right in plan.inequalities
    )


def _if_part_index(rules: Sequence[Rule]) -> dict[str, list[int]]:
    """Each relation's definite rules, by the if-parts that mention it."""
    index: dict[str, list[int]] = {}
    for number, rule in enumerate(rules):
        if rule.then_part is None:
            continue
        for fact in rule.if_part:
            found = index.setdefault(fact.relation, [])
            if not found or found[-1] != number:
                found.append(number)
    return index


def _derive(
    plans: Sequence[_Plan],
    reads: Snapshot,
    delta: dict[str, list[Fact]] | None,
    index: dict[str, list[int]] | None = None,
) -> dict[Fact, Origin]:
    """Every then-part fact the definite rules reach in one round, with its first origin.

    After the first round a rule fires only through last round's facts, so
    only the rules whose if-parts mention a delta relation are walked, and a
    rule whose if-part names a relation the scope holds no fact of is
    skipped.
    """
    derived: dict[Fact, Origin] = {}
    if delta is None or index is None:
        numbers: Iterable[int] = range(len(plans))
    else:
        numbers = sorted({number for relation in delta for number in index.get(relation, ())})
    for number in numbers:
        plan = plans[number]
        then_part = plan.then_part
        if then_part is None or not _mentioned(plan, reads):
            continue
        for binding, support in _matches(plan, reads, delta):
            concepts = tuple(
                binding[name] if placeholder else name
                for name, placeholder in zip(
                    then_part.concepts, plan.then_part_placeholders, strict=True
                )
            )
            derived.setdefault((then_part.relation, concepts), Origin(number, support))
    return derived


def _mentioned(plan: _Plan, reads: Snapshot) -> bool:
    """Whether the scope holds facts of every relation the if-part names."""
    return all(reads.mentions(rule_fact.relation) for rule_fact in plan.if_part)


def close_many(
    store: nora.store.ScopedStore, rules: Sequence[Rule], scopes: Iterable[int]
) -> dict[int, Closure]:
    """Close every scope of the store under the rules, one read and one edit per round.

    The first round reads every key once, and every later round reads only
    the keys the last edit touched, since an unchanged bundle reads the same.

    Args:
        store: The fact store holding one story per scope, edited in place.
        rules: Definite rules and constraints, indexed by position.
        scopes: The scopes to close.

    Returns:
        Each scope's closure, with each derived fact's first origin,
        consistent when no constraint if-part reads present in it.
    """
    started = store.reads
    open_scopes = list(scopes)
    origins: dict[int, dict[Fact, Origin]] = {scope: {} for scope in open_scopes}
    settled: dict[int, Snapshot] = {}
    deltas: dict[int, dict[str, list[Fact]] | None] = dict.fromkeys(open_scopes)
    index = _if_part_index(rules)
    plans = [_plan(rule) for rule in rules]
    held: dict[int, Values] = {scope: {} for scope in open_scopes}
    for (scope, subject, relation, reverse), values in store.read_all().items():
        if scope in held:
            held[scope][subject, relation, reverse] = values
    while open_scopes:
        reads = {scope: Snapshot(held[scope]) for scope in open_scopes}
        derived = {
            scope: _derive(plans, reads[scope], deltas[scope], index) for scope in open_scopes
        }
        added = store.add_scoped(derived)
        for scope in open_scopes:
            for fact in added.get(scope, ()):
                origins[scope][fact] = derived[scope][fact]
            if scope not in added:
                settled[scope] = reads[scope]
            else:
                delta: dict[str, list[Fact]] = {}
                for fact in added[scope]:
                    delta.setdefault(fact[0], []).append(fact)
                deltas[scope] = delta
        changed: list[nora.fact_store.Key] = []
        for scope, facts in added.items():
            for relation, concepts in facts:
                value: Concept = relation if len(concepts) == 1 else concepts[1]
                changed.append((scope, concepts[0], relation, False))
                changed.append((scope, value, relation, True))
        for (scope, subject, relation, reverse), values in store.read_of(changed).items():
            held[scope][subject, relation, reverse] = values
        open_scopes = [scope for scope in open_scopes if scope in added]
    closures: dict[int, Closure] = {}
    for scope, reads in settled.items():
        consistent = all(
            next(_matches(plan, reads), None) is None
            for plan in plans
            if plan.then_part is None and _mentioned(plan, reads)
        )
        closures[scope] = Closure(origins[scope], consistent, store.reads - started)
    return closures


def leaves(closure: Closure, fact: Fact) -> frozenset[Fact]:
    """The facts a fact's derivation rests on, the fact itself when it is a fact."""
    origin = closure.origin.get(fact)
    if origin is None:
        return frozenset([fact])
    found: frozenset[Fact] = frozenset()
    for support in origin.support:
        found |= leaves(closure, support)
    return found


def versions(choices: Sequence[Choice]) -> Iterator[tuple[Fact, ...]]:
    """Yield the facts of every resolution of the choices, one version at a time."""
    options: list[list[tuple[Fact, ...]]] = []
    for choice in choices:
        facts = [(choice.relation, (choice.subject, candidate)) for candidate in choice.candidates]
        sizes = [1] if choice.exactly_one else list(range(1, len(facts) + 1))
        options.append([subset for size in sizes for subset in combinations(facts, size)])
    for version in product(*options):
        yield tuple(fact for subset in version for fact in subset)


def answer_many(
    instances: Sequence[Instance],
    rules: Sequence[Rule],
    codes: nora.codes.Codes | None = None,
    backend: nora.fact_store.Backend = "jax",
    capacity: int | None = None,
    exact: bool = False,
) -> list[Verdict]:
    """Solve every version of every instance's story in one store, a scope each, and intersect.

    Args:
        instances: Decoded rows.
        rules: The world's rules.
        codes: The codebook shared by the stores of one run.
        backend: The store's backend, the accelerator or the process's own arrays.
        capacity: The store's presence capacity, computed here when None.
        exact: solve over `nora.store.ScopedSetStore`, Python sets in place of
            the bundles (Section 3.4), instead of `nora.fact_store.FactStore`.

    Returns:
        One verdict per instance, in order: the version counts, the facts
        every consistent version reads (none when no version is consistent),
        the relations among them between the query pair, and the
        instance's share of the group's reads.
    """
    store: nora.store.ScopedStore = (
        nora.store.ScopedSetStore()
        if exact
        else nora.fact_store.FactStore(codes=codes, capacity=capacity, backend=backend)
    )
    by_scope: dict[int, tuple[int, tuple[Fact, ...]]] = {}
    stories: dict[int, tuple[Fact, ...]] = {}
    for at, instance in enumerate(instances):
        for extra in versions(instance.choices):
            scope = len(by_scope)
            by_scope[scope] = (at, extra)
            stories[scope] = (*instance.facts, *extra)
    store.add_scoped(stories)
    closures = close_many(store, rules, by_scope)
    final = _Round(store)
    share, remainder = divmod(store.reads, len(instances))
    verdicts: list[Verdict] = []
    for at, instance in enumerate(instances):
        query_fact: Fact = (instance.relation, instance.query)
        count = 0
        consistent = 0
        entailed: frozenset[Fact] | None = None
        uses_choice = False
        missing_somewhere = False
        for scope, (owner, extra) in by_scope.items():
            if owner != at:
                continue
            count += 1
            closure = closures[scope]
            held = final.scope(scope).held()
            if query_fact not in held:
                missing_somewhere = True
            if not closure.consistent:
                continue
            consistent += 1
            entailed = held if entailed is None else entailed & held
            if query_fact in held and leaves(closure, query_fact) & frozenset(extra):
                uses_choice = True
        common: frozenset[Fact] = frozenset() if entailed is None else entailed
        relations = frozenset(
            relation for relation, concepts in common if concepts == instance.query
        )
        hard = uses_choice and missing_somewhere
        reads = share + (1 if at < remainder else 0)
        verdicts.append(Verdict(count, consistent, common, relations, hard, reads))
    return verdicts


def answer_split(
    instances: Iterable[Instance], rules: Sequence[Rule], group: int = GROUP, exact: bool = False
) -> list[Verdict]:
    """Solve the instances `group` at a time, groups side by side in worker processes.

    One group solves in this process. More solve in the scoring pool
    (`_pool`), whose workers are kept off the accelerator, each group in its
    own store on the shared codebook seed and the presence capacity computed
    here once, and the verdicts come back in instance order, with a
    progress line every `PROGRESS_GROUPS` groups. With `exact`, every group
    solves over `nora.store.ScopedSetStore`.
    """
    rows = list(instances)
    capacity = nora.fact_store.presence_capacity(
        nora.codes.DEFAULT_BINS, nora.fact_store.PRESENCE_FLOOR, 0
    )
    jobs = [
        (tuple(rows[start : start + group]), tuple(rules), capacity, exact)
        for start in range(0, len(rows), group)
    ]
    if len(jobs) <= 1:
        return [verdict for job in jobs for verdict in _answer_group(job)]
    verdicts: list[Verdict] = []
    for done, found in enumerate(_pool().imap(_answer_group, jobs), start=1):
        verdicts.extend(found)
        if done % PROGRESS_GROUPS == 0 or done == len(jobs):
            logger.info("  scored %s/%s instances", min(done * group, len(rows)), len(rows))
    return verdicts


def _answer_group(
    job: tuple[tuple[Instance, ...], tuple[Rule, ...], int, bool],
) -> list[Verdict]:
    """One group's verdicts, solved in the worker over its own codebook."""
    batch, rules, capacity, exact = job
    if exact:
        return answer_many(list(batch), rules, exact=True)
    codes = _WORKER_CODES.get(nora.codes.DEFAULT_BINS)
    if codes is None:
        codes = nora.codes.Codes(backend=nora.fact_store.WORKER_BACKEND)
        _WORKER_CODES[nora.codes.DEFAULT_BINS] = codes
    return answer_many(list(batch), rules, codes, nora.fact_store.WORKER_BACKEND, capacity)


_WORKER_CODES: dict[int, nora.codes.Codes] = {}


@cache
def _pool() -> multiprocessing.pool.Pool:
    """The scoring pool, one per process, its workers kept off the accelerator.

    The worker count is what available memory affords, up to one per
    logical core, or the count `NORA_SCORER_WORKERS` names. A worker
    retires after `SCORER_TASKS` jobs, so its heap never grows across a
    long run.
    """
    single_threaded_workers()
    workers = scorer_workers(
        available_memory(), os.process_cpu_count() or 4, os.environ.get(WORKERS_VARIABLE)
    )
    logger.info("scoring with %s workers", workers)
    pool = multiprocessing.get_context("forkserver").Pool(
        workers, initializer=pin_worker, maxtasksperchild=SCORER_TASKS
    )
    atexit.register(pool.terminate)
    return pool


def single_threaded_workers() -> None:
    """Hold each worker's numeric libraries to `WORKER_THREADS` threads.

    The forkserver inherits the environment when it starts, and the
    libraries read these names when they load, so this runs before the
    first pool is built.
    """
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(WORKER_THREADS)


def pin_worker() -> None:
    """Keep a worker off the accelerator and on `WORKER_THREADS` threads.

    The forkserver preloads the script, which imports jax, and jax captures
    the platform from the environment at import time, so the config is
    updated as well. XLA reads its flags when the worker's backend starts.
    """
    os.environ["JAX_PLATFORMS"] = "cpu"
    flags = (
        os.environ.get("XLA_FLAGS", ""),
        "--xla_cpu_multi_thread_eigen=false",
        f"intra_op_parallelism_threads={WORKER_THREADS}",
    )
    os.environ["XLA_FLAGS"] = " ".join(flag for flag in flags if flag)
    cast("Callable[[str, str], None]", jax.config.update)("jax_platforms", "cpu")
