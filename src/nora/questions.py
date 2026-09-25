"""The questions a round of NoRA's rule learning lists, with the if-parts that hold for each.

Every story is filed in the fact store and the rules kept so far are applied to
it. For each training question, every if-part that holds for its two concepts is
read from the story. A question whose two concepts differ lists its if-parts for
a relation between two concepts, and one whose concepts coincide lists them for
a relation between a concept and itself. Every if-part that holds is listed;
which rules a round considers is decided in `nora.rule_controllers`.

Rules whose then-part is a fact about one concept are not listed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import nora.if_parts
import nora.keys
import nora.stories

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from nora.codes import Codes
    from nora.if_parts import IfPart
    from nora.keys import Key
    from nora.rules import Rule
    from nora.stories import StoreShape, Story


class Question(NamedTuple):
    """One labeled pair of a closed story and the if-parts that hold for it.

    Attributes:
        subject: the pair's first concept.
        target: the pair's second concept, the subject again for a reflexive pair.
        gold: the relations the answer names between the pair.
        shape: the then-part's kind, `nora.keys.BINARY` or `REFLEXIVE`.
        if-parts: every if-part of the space that holds for the pair, in a fixed order.
        held: the relations the closed story already holds between the pair,
            explicit or derived by the rules kept so far.
    """

    subject: int
    target: int
    gold: frozenset[str]
    shape: str
    if_parts: tuple[IfPart, ...]
    held: frozenset[str]

    def rule_keys(self) -> tuple[Key, ...]:
        """The if-parts as rule-store keys, each with the question's shape."""
        return tuple((if_part, self.shape) for if_part in self.if_parts)


def _question_group(
    job: tuple[tuple[Story, ...], tuple[Rule, ...], StoreShape],
) -> list[list[Question]]:
    """One group's questions, listed over its closed snapshots in the worker."""
    batch, rules, shape = job
    _, reads = nora.stories.closed_snapshots(batch, rules, shape)
    listed: list[list[Question]] = []
    for scope, story in enumerate(batch):
        snapshot = reads[scope]
        between: dict[tuple[int, int], set[str]] = {}
        for relation, concepts in snapshot.held():
            if len(concepts) == 2 and isinstance(concepts[0], int) and isinstance(concepts[1], int):
                between.setdefault((concepts[0], concepts[1]), set()).add(relation)
        questions: list[Question] = []
        for subject, target, gold in story.pairs:
            reflexive = subject == target
            if_parts = nora.if_parts.if_parts(snapshot, subject, None if reflexive else target)
            questions.append(
                Question(
                    subject=subject,
                    target=target,
                    gold=gold,
                    shape=nora.keys.REFLEXIVE if reflexive else nora.keys.BINARY,
                    if_parts=tuple(sorted(if_parts, key=repr)),
                    held=frozenset(between.get((subject, target), ())),
                )
            )
        listed.append(questions)
    return listed


def iter_questions(
    stories: Sequence[Story],
    rules: Sequence[Rule] = (),
    codes: Codes | None = None,
) -> Iterator[list[Question]]:
    """Close every story under the rules and yield each story's questions, in story order.

    The stories close in groups in the worker pool of `nora.stories`, and each
    group's questions are
    yielded as the group returns, so a caller can reduce a round's list
    without holding all of it.

    Args:
        stories: the training stories.
        rules: the rules kept so far; none in the first round.
        codes: the codebook the workers' fact stores take their width and seed from.

    Yields:
        One story's questions at a time.
    """
    shape = nora.stories.store_shape(codes)
    jobs = [(batch, tuple(rules), shape) for batch in nora.stories.story_groups(stories)]
    groups = (
        (_question_group(job) for job in jobs)
        if len(jobs) <= 1
        else nora.stories.worker_pool().run(_question_group, jobs)
    )
    for group in groups:
        yield from group
