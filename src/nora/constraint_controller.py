"""NoRA's constraint controller: a story's versions and the constraints considered (Section 2.5).

Some stories leave a fact ambiguous between two or three values. Such a story is
answered once for each version of it, a copy with every ambiguous fact settled one
way (`nora.solve.versions`). The versions in which a constraint's if-part holds are
dropped, and the answer is what holds in every version left
(`nora.solve.answer_many`). A constraint is an if-part with no then-part: two facts
that cannot both be true.

This module lists what the constraint controller is trained on: each version of a
story with the rules applied, the relations it holds between the story's question
pairs, and every if-part of exactly two facts that holds anywhere in it.

The controller is the rule controller with one then-part, and its loss is the rule
controller's (`nora.rule_controllers.answer_loss`). A version that an answer needs
dropped is a row with a named relation: it costs minus the log of the noisy-or of
the keep probabilities of the considered constraints that hold in it. A story's
certain facts are a row with a relation the answer does not name: every considered
constraint that holds in them is charged at the weight, since it would drop every
version of that story. A constraint derives no fact, so there is one round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
import scipy.sparse

import fhm
import nora.if_parts
import nora.rule_controllers as rc
import nora.solve
import nora.stories
from nora.rules import Inequality, Rule

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from nora.data import Choice, Fact, Instance
    from nora.if_parts import IfPart
    from nora.rules import RuleFact
    from nora.stories import StoreShape

# The most facts a considered constraint has, and the fewest: two facts that cannot
# both be true (Section 2.5).
CONSTRAINT_FACTS = 2

# Where an if-part was read: at one concept, X, or at an ordered pair of concepts, X and Y.
AT_CONCEPT, AT_PAIR = "X", "XY"

# The name the constraint's kind code is drawn under (Equation 6 binds a key with a
# code for the kind of then-part; a constraint has none), and the controller's name.
CONSTRAINT = "constraint"

# The controller's seed, apart from the rule controllers' (1000 to 2999).
CONTROLLER_SEED = 3000

type Considered = tuple[IfPart, str]


class ClosedStory(NamedTuple):
    """A story closed once without its open facts and once for each version of it.

    Attributes:
        certain: the story's certain facts, closed.
        versions: each version, with the rules applied, in the solver's order.
        consistent: per version, whether no constraint among the rules holds in it.
    """

    certain: nora.solve.Snapshot
    versions: tuple[nora.solve.Snapshot, ...]
    consistent: tuple[bool, ...]


def close_story(
    facts: Sequence[Fact],
    choices: Sequence[Choice],
    rules: Sequence[Rule],
    shape: StoreShape | None = None,
) -> ClosedStory:
    """Apply the rules to a story's certain facts and to every version of the story.

    The versions are the solver's (`nora.solve.versions`) and each is closed by the
    solver in a scope of its own, as `nora.solve.answer_many` closes them.

    Args:
        facts: the story's stated facts.
        choices: its open facts.
        rules: the rules to close under; constraints among them decide `consistent`.
        shape: the fact store's bins, seed and capacity, the defaults when None.

    Returns:
        The closed story.
    """
    extras = tuple(nora.solve.versions(choices))
    batch = (
        nora.stories.Story(tuple(facts), ()),
        *(nora.stories.Story((*facts, *extra), ()) for extra in extras),
    )
    closed, reads = nora.stories.closed_snapshots(
        batch, rules, shape or nora.stories.store_shape(None)
    )
    return ClosedStory(
        certain=reads[0],
        versions=tuple(reads[scope] for scope in range(1, len(batch))),
        consistent=tuple(closed[scope].consistent for scope in range(1, len(batch))),
    )


def relations_between(reads: nora.solve.Snapshot, subject: int, target: int) -> frozenset[str]:
    """The relations a closed story holds between two concepts, in that order."""
    return frozenset(
        relation for relation, concepts in reads.held() if concepts == (subject, target)
    )


def two_fact_if_parts(reads: nora.solve.Snapshot) -> frozenset[Considered]:
    """Every if-part of exactly two facts that holds anywhere in a closed story.

    The if-part lister with its limit at two (`nora.if_parts.if_parts`), read at
    every concept and at every ordered pair of concepts, so an if-part is listed when
    some concepts of the story make it hold.
    """
    concepts = sorted(
        {concept for _, of_fact in reads.held() for concept in of_fact if isinstance(concept, int)}
    )
    found: set[Considered] = set()
    for subject in concepts:
        for target in (None, *concepts):
            if target == subject:
                continue
            kind = AT_CONCEPT if target is None else AT_PAIR
            for if_part in nora.if_parts.if_parts(reads, subject, target, CONSTRAINT_FACTS):
                if len(if_part) == CONSTRAINT_FACTS:
                    found.add((if_part, kind))
    return frozenset(found)


def constraint_of(item: Considered) -> Rule:
    """A considered constraint written as a constraint for the solver.

    The lister binds X, Y and Z to different concepts, so the constraint says so, as
    `nora.if_parts.to_rule` says it for a rule.
    """
    if_part, kind = item
    unequal: list[Inequality] = []
    if kind == AT_PAIR:
        unequal.append(Inequality(nora.if_parts.X, nora.if_parts.Y))
    if any(nora.if_parts.Z in fact.concepts for fact in if_part):
        unequal.append(Inequality(nora.if_parts.Z, nora.if_parts.X))
        if kind == AT_PAIR:
            unequal.append(Inequality(nora.if_parts.Z, nora.if_parts.Y))
    return Rule(None, tuple(if_part), tuple(unequal))


class Unit(NamedTuple):
    """A version an answer needs dropped: a question, a named relation, a version that lacks it."""

    story: int
    question: int
    relation: str
    version: int


class Rows(NamedTuple):
    """What a constraint controller is trained on.

    Attributes:
        considered: the two-fact if-parts that hold in some version to drop.
        units: the versions to drop, one for each question, named relation and version that lacks
            it.
        pulls: units by considered constraints, 1 where the considered constraint holds in the
            unit's version.
        charges: stories by considered constraints, 1 where the considered constraint holds in the
            story's certain facts.
        support: per considered constraint, the questions with a unit whose version holds it.
    """

    considered: list[Considered]
    units: list[Unit]
    pulls: scipy.sparse.csr_matrix
    charges: scipy.sparse.csr_matrix
    support: np.ndarray


type Evidence = tuple[
    list[tuple[int, str, int]], list[Considered], dict[int, list[int]], np.ndarray
]


def story_evidence(
    job: tuple[
        Sequence[Fact],
        Sequence[Choice],
        Sequence[tuple[tuple[int, int], frozenset[str]]],
        Sequence[Rule],
        StoreShape,
    ],
) -> Evidence:
    """One story's evidence about constraints, read from its closed versions.

    A relation an answer names that holds in some versions and not in others makes one unit
    for each version that lacks it. The two-fact if-parts are listed for those versions, and for
    the story's certain facts.

    Returns:
        The units as (question, relation, version); the if-parts listed for the versions, each
        once; per version to drop, the places of its if-parts in that list; the digests of
        the if-parts that hold in the certain facts.
    """
    facts, choices, questions, rules, shape = job
    story = close_story(facts, choices, rules, shape)
    held = [[relations_between(reads, *pair) for pair, _ in questions] for reads in story.versions]
    units: list[tuple[int, str, int]] = []
    for position, (_, gold) in enumerate(questions if held else ()):
        sets = [version[position] for version in held]
        everywhere = sets[0].intersection(*sets[1:])
        somewhere = sets[0].union(*sets[1:])
        for relation in sorted(gold):
            if relation in everywhere or relation not in somewhere:
                continue
            units.extend(
                (position, relation, version)
                for version, relations in enumerate(sets)
                if relation not in relations
            )
    table: dict[Considered, int] = {}
    listed: dict[int, list[int]] = {}
    for version in sorted({version for _, _, version in units}):
        listed[version] = sorted(
            table.setdefault(found, len(table))
            for found in two_fact_if_parts(story.versions[version])
        )
    certain = two_fact_if_parts(story.certain)
    digests = np.fromiter(
        (nora.stories.key_digest(found) for found in certain), dtype=np.uint64, count=len(certain)
    )
    return units, list(table), listed, digests


def _matrix(columns: Sequence[np.ndarray], width: int) -> scipy.sparse.csr_matrix:
    sizes = [len(row) for row in columns]
    joined = np.concatenate(columns) if columns else np.zeros(0, dtype=np.int64)
    return scipy.sparse.csr_matrix(
        (np.ones(len(joined)), (np.repeat(np.arange(len(columns)), sizes), joined)),
        shape=(len(columns), width),
    )


def constraint_rows(stories: Sequence[Sequence[Instance]], rules: Sequence[Rule]) -> Rows:
    """List the versions the answers need dropped and the constraints that hold in them.

    Args:
        stories: the training questions, grouped by story; a story's questions share its
            stated and open facts.
        rules: the learned rules; constraints among them are left out.

    Returns:
        The rows.
    """
    shape = nora.stories.store_shape(None)
    definite = tuple(rule for rule in rules if rule.then_part is not None)
    jobs = [
        (
            rows[0].facts,
            rows[0].choices,
            tuple((row.query, row.gold) for row in rows),
            definite,
            shape,
        )
        for rows in stories
    ]
    results: list[Evidence] = (
        [story_evidence(job) for job in jobs]
        if len(jobs) <= nora.stories.GROUP
        else list(nora.stories.worker_pool().run(story_evidence, jobs))
    )
    index: dict[Considered, int] = {}
    units: list[Unit] = []
    pulled: list[np.ndarray] = []
    for at, (found, table, listed, _) in enumerate(results):
        place = np.array([index.setdefault(item, len(index)) for item in table], dtype=np.int64)
        for position, relation, version in found:
            units.append(Unit(at, position, relation, version))
            pulled.append(place[listed[version]])
    considered = list(index)
    by_digest = {nora.stories.key_digest(item): at for at, item in enumerate(considered)}
    if len(by_digest) != len(considered):
        message = "two considered constraints share a digest"
        raise ValueError(message)
    charged = [
        np.array(
            sorted(by_digest[digest] for digest in digests.tolist() if digest in by_digest),
            dtype=np.int64,
        )
        for _, _, _, digests in results
    ]
    support = np.zeros(len(considered), dtype=np.int64)
    by_question: dict[tuple[int, int], set[int]] = {}
    for unit, columns in zip(units, pulled, strict=True):
        by_question.setdefault((unit.story, unit.question), set()).update(columns.tolist())
    for columns in by_question.values():
        support[sorted(columns)] += 1
    return Rows(
        considered,
        units,
        _matrix(pulled, len(considered)),
        _matrix(charged, len(considered)),
        support,
    )


def as_round(rows: Rows) -> tuple[rc.Round, rc.StoryBlock]:
    """Lay the rows out for the rule controller's loss.

    The considered constraints are the round's if-parts under the constraint's kind code. A version
    to drop is a question whose answer names the one then-part, "dropped"; a story's certain facts
    are a question whose answer does not name it.

    Returns:
        The round, holding one block, and that block.
    """
    facts: dict[RuleFact, int] = {}
    slots = np.zeros((len(rows.considered), len(rc.FACT_POWERS)), dtype=np.int32)
    for row, (if_part, _) in enumerate(rows.considered):
        for position, fact in enumerate(if_part):
            slots[row, position] = facts.setdefault(fact, len(facts)) + 1
    n_pulls, n_charges = rows.pulls.shape[0], rows.charges.shape[0]
    block = rc.StoryBlock(
        key_ids=np.arange(len(rows.considered), dtype=np.int64),
        membership=scipy.sparse.vstack([rows.pulls, rows.charges]).tocsr(),
        gold=np.concatenate(
            [np.ones((n_pulls, 1), dtype=bool), np.zeros((n_charges, 1), dtype=bool)]
        ),
        stated=np.zeros((n_pulls + n_charges, 1), dtype=bool),
    )
    round_ = rc.Round(
        keys=[(if_part, CONSTRAINT) for if_part, _ in rows.considered],
        facts=list(facts),
        slots=slots,
        shape_index=np.zeros(len(rows.considered), dtype=np.int32),
        blocks=[{CONSTRAINT: block}],
    )
    return round_, block


def start_controller(n_considered: int, bins: int = rc.KEY_BINS, seed: int = 0) -> rc.Controllers:
    """A two-option controller, every constraint starting at keep probability 1/``n_considered``.

    As `nora.rule_controllers.start_controllers` starts a rule controller.
    """
    drawn = fhm.init_controller(n_options=2, n_bins=bins, seed=seed + CONTROLLER_SEED)
    start = 1.0 / max(n_considered, 2)
    shift = np.zeros(2, dtype=np.float32)
    shift[rc.KEEP] = np.log(start / (1.0 - start))
    return {
        CONSTRAINT: fhm.ControllerParams(
            drawn.weight[None], (drawn.bias + fhm.device_array(shift))[None]
        )
    }


class Learned(NamedTuple):
    """A trained constraint controller's result.

    Attributes:
        constraints: the kept constraints, written for the solver.
        kept: their places among the rows' considered constraints.
        allowed: per considered constraint, whether it is at the question threshold.
        losses: the loss at each step.
        controllers: the trained controller.
    """

    constraints: tuple[Rule, ...]
    kept: np.ndarray
    allowed: np.ndarray
    losses: list[float]
    controllers: rc.Controllers


def learn_constraints(
    rows: Rows,
    against_weight: float,
    seed: int = 0,
    bins: int = rc.KEY_BINS,
    steps: int = rc.STEPS_PER_ROUND,
    threshold: int = rc.QUESTION_THRESHOLD,
    on_progress: Callable[[int, float], None] | None = None,
    progress_every: int = 500,
    on_device: bool = True,
) -> Learned:
    """Train the constraint controller on the rows and return the constraints it keeps.

    The rule controller's training for one round: considered constraints at the question threshold,
    every considered constraint starting at keep probability 1/K, every row in each step, Adam at
    the rule controller's rate, the hard choice at the end.

    Args:
        rows: the versions to drop, the certain facts, and the considered constraints.
        against_weight: the charge on a considered constraint that holds in a story's certain facts;
            the number of training questions, as for rules.
        seed: the seed for the controller and the key codes.
        bins: the key's width.
        steps: optimizer steps, each over every row.
        threshold: the question threshold: a considered constraint needs this many questions with
            a version it would drop.
        on_progress: called every ``progress_every`` steps with the step and the loss.
        progress_every: steps between progress calls.
        on_device: whether the loss is summed on the accelerator or on the host.

    Returns:
        The result.

    Raises:
        ValueError: if a considered constraint has as many supporting rows as the weight, so that
            one contradiction would not outweigh its support.
    """
    round_, block = as_round(rows)
    allowed = (rows.support >= threshold)[None, :]
    supporting = np.asarray(rows.pulls.sum(axis=0)).ravel()
    most = int(supporting[allowed[0]].max()) if allowed.any() else 0
    if most >= against_weight:
        message = (
            f"a considered constraint has {most} supporting rows, "
            f"not fewer than the weight {against_weight}"
        )
        raise ValueError(message)
    tables = rc.key_tables(round_.facts, bins, seed, kinds=(CONSTRAINT,))
    controllers: rc.Controllers = start_controller(len(rows.considered), bins, seed)
    optimizer = optax.adam(rc.LEARNING_RATE)
    state = optimizer.init(controllers)
    placed = {CONSTRAINT: rc.device_block(block, round_, allowed)} if on_device else None
    losses: list[float] = []
    for step in range(1, steps + 1):
        if placed is not None:
            loss, gradient = rc.round_gradient(controllers, tables, placed, against_weight)
        else:
            loss, gradient = rc.story_gradient(
                controllers,
                tables,
                round_,
                {CONSTRAINT: block},
                against_weight,
                {CONSTRAINT: allowed},
            )
        updates, state = optimizer.update(gradient, state, controllers)
        controllers = optax.apply_updates(controllers, updates)  # pyright: ignore[reportAssignmentType]
        losses.append(loss)
        if on_progress is not None and step % progress_every == 0:
            on_progress(step, loss)
    scores = rc.log_probabilities(controllers[CONSTRAINT], tables, round_, block.key_ids)[0]
    kept = np.flatnonzero((scores[:, rc.KEEP] > scores[:, rc.LEAVE]) & allowed[0])
    return Learned(
        constraints=tuple(constraint_of(rows.considered[at]) for at in kept),
        kept=kept,
        allowed=allowed[0],
        losses=losses,
        controllers=controllers,
    )
