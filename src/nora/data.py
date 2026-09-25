"""NoRA instance loader.

Reads the published NoRA splits (Hugging Face `axd353/NoRA`) into instances a
rule engine can consume. A row's story is `story_edges` zipped with
`edge_types`. Three edge shapes occur:

* a self-loop `(p, p)` carries a unary tag, which is the fact `tag(p)`, one
  relation per tag,
* an edge `(x, y)` between two concepts is the binary fact `relation(x, y)`,
* an edge `(x, amb_nodeK)` tagged with a relation, followed by candidate edges
  `(amb_nodeK, y_i)` tagged `amb_exactly_1_true` or `amb_atleast_1_true`, is
  the choice `1{relation(x, y_1); ...}1` or `1{...}n`.

The gold set of a row is `other_relationships` plus `query_relation`, every
binary relation between the query pair that holds in every answer set.
"""

from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

Concept = int | str
Fact = tuple[str, tuple[Concept, ...]]

AMB_PREFIX = "amb_node"
AMB_TAG = re.compile(r"^amb_(exactly|atleast)_1_true$")
METRIC_COLUMNS = (
    "Reasoning Depth",
    "Reasoning Width",
    "BL",
    "OPEC",
    "Reasoning Depth (Exclude negative refinements)",
    "BL (Exclude negative refinements)",
    "OPEC (Exclude negative refinements)",
    "max_non_path_contradictions",
)
PUBLISHED_HARD_COLUMN = "derivation_chain"
_CITED_FACT = re.compile(r"fact: (\w+)\((\d+),(\d+)\)")
csv.field_size_limit(2**31 - 1)


class StoryError(ValueError):
    """A story edge list that the generator could not have written."""


@dataclass(frozen=True)
class Choice:
    """An ambiguous fact, `relation(subject, y)` for one or more candidates y."""

    relation: str
    subject: int
    candidates: tuple[int, ...]
    exactly_one: bool


@dataclass(frozen=True)
class Instance:
    """One row of a split, decoded."""

    concepts: tuple[int, ...]
    facts: tuple[Fact, ...]
    choices: tuple[Choice, ...]
    query: tuple[int, int]
    relation: str
    gold: frozenset[str]
    metrics: Mapping[str, float]
    story: tuple[str, int]
    hard_published: bool = False


def _concept(concept: object, edge: object) -> int:
    if not isinstance(concept, int):
        msg = f"concept {concept!r} in edge {edge!r} is not an integer"
        raise StoryError(msg)
    return concept


def _choice(node: str, incoming: tuple[str, int] | None, tail: list[tuple[str, int]]) -> Choice:
    if incoming is None:
        msg = f"{node} has no incoming relation edge"
        raise StoryError(msg)
    if len(tail) < 2:
        msg = f"{node} has {len(tail)} candidate edges, at least 2 expected"
        raise StoryError(msg)
    bounds = {tag for tag, _ in tail}
    if len(bounds) != 1:
        msg = f"{node} mixes candidate tags {sorted(bounds)}"
        raise StoryError(msg)
    relation, subject = incoming
    return Choice(
        relation,
        subject,
        tuple(candidate for _, candidate in tail),
        exactly_one=bounds.pop() == "exactly",
    )


def decode_story(
    edges: Sequence[tuple[object, object]], types: Sequence[str]
) -> tuple[tuple[Fact, ...], tuple[Choice, ...]]:
    """Turn a row's edges and their tags into definite facts and choices.

    Args:
        edges: The `story_edges` column, pairs of concept ids or amb node names.
        types: The `edge_types` column, one tag per edge.

    Returns:
        The definite facts in edge order, then the choices in amb node order.

    Raises:
        StoryError: On an edge shape the generator never writes.
    """
    if len(edges) != len(types):
        msg = f"{len(edges)} edges but {len(types)} edge types"
        raise StoryError(msg)
    facts: list[Fact] = []
    incoming: dict[str, tuple[str, int]] = {}
    tails: dict[str, list[tuple[str, int]]] = {}
    order: list[str] = []
    for edge, tag in zip(edges, types, strict=True):
        left, right = edge
        if isinstance(right, str) and right.startswith(AMB_PREFIX):
            if right in incoming:
                msg = f"{right} has two incoming relation edges"
                raise StoryError(msg)
            incoming[right] = (tag, _concept(left, edge))
            order.append(right)
        elif isinstance(left, str) and left.startswith(AMB_PREFIX):
            bound = AMB_TAG.match(tag)
            if bound is None:
                msg = f"candidate edge {edge!r} carries tag {tag!r}"
                raise StoryError(msg)
            if left not in tails:
                tails[left] = []
                if left not in incoming:
                    order.append(left)
            tails[left].append((bound.group(1), _concept(right, edge)))
        elif left == right:
            facts.append((tag, (_concept(left, edge),)))
        else:
            facts.append((tag, (_concept(left, edge), _concept(right, edge))))
    choices = tuple(_choice(node, incoming.get(node), tails.get(node, [])) for node in order)
    return tuple(facts), choices


def published_hard(row: Mapping[str, str]) -> bool:
    """NoRA's Definition 1, read off the row's own derivation chains.

    The row carries one entry per version of the story: the derivation of the
    query relation where the version derives it, and the derivation of the
    contradiction where it does not. The instance is hard when (i) some
    version's derivation of the query relation cites a candidate fact
    of an ambiguous fact, and (ii) some version is the two-places
    contradiction, an entry keyed by an inequality. This
    reading marks 389 of the 6,452 rows of Test-W, where the benchmark's
    authors report 390. A row without the derivation column is not hard.
    """
    chain_text = row.get(PUBLISHED_HARD_COLUMN)
    if not chain_text:
        return False
    edges = ast.literal_eval(row["story_edges"])
    types = ast.literal_eval(row["edge_types"])
    incoming: dict[str, tuple[str, int]] = {}
    candidates: set[tuple[str, int, int]] = set()
    for (left, right), tag in zip(edges, types, strict=True):
        if isinstance(right, str) and right.startswith(AMB_PREFIX):
            incoming[right] = (tag, left)
    for (left, right), _ in zip(edges, types, strict=True):
        if isinstance(left, str) and left.startswith(AMB_PREFIX):
            relation, subject = incoming[left]
            candidates.add((relation, subject, right))
    source, target = ast.literal_eval(row["query_edge"])
    query = f"{row['query_relation']}({source},{target})"
    chains = ast.literal_eval(chain_text)
    if not isinstance(chains, dict):
        return False
    entries = cast("dict[str, dict[str, str]]", chains)
    cites_choice = any(
        (m.group(1), int(m.group(2)), int(m.group(3))) in candidates
        for entry in entries.values()
        if query in entry
        for m in _CITED_FACT.finditer(entry[query])
    )
    contradicts = any(
        any(key.startswith("!=") for key in entry)
        for entry in entries.values()
        if query not in entry
    )
    return cites_choice and contradicts


def _metrics(row: Mapping[str, str]) -> Mapping[str, float]:
    return {name: float(row[name]) for name in METRIC_COLUMNS if name in row}


def _instance(row: Mapping[str, str]) -> Instance:
    edges = ast.literal_eval(row["story_edges"])
    types = ast.literal_eval(row["edge_types"])
    facts, choices = decode_story(edges, types)
    concepts = {concept for _, of_fact in facts for concept in of_fact if isinstance(concept, int)}
    concepts.update(choice.subject for choice in choices)
    concepts.update(candidate for choice in choices for candidate in choice.candidates)
    source, target = ast.literal_eval(row["query_edge"])
    relation = row["query_relation"]
    others = ast.literal_eval(row["other_relationships"])
    return Instance(
        concepts=tuple(sorted(concepts)),
        facts=facts,
        choices=choices,
        query=(int(source), int(target)),
        relation=relation,
        gold=frozenset([relation, *others]),
        metrics=_metrics(row),
        story=(row["source_file"], int(row["story_index"])),
        hard_published=published_hard(row),
    )


def read_instances(path: Path, limit: int | None = None) -> Iterator[Instance]:
    """Yield the instances of one split file in row order.

    Args:
        path: A split CSV as published.
        limit: Stop after this many rows, or read every row when None.
    """
    with path.open(newline="") as handle:
        for count, row in enumerate(csv.DictReader(handle)):
            if limit is not None and count >= limit:
                return
            yield _instance(row)
