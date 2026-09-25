"""NoRA rule parser.

Reads the subset of Clingo syntax the rule files use, which `render` writes.
A rule is a then-part fact or nothing, `:-`, an if-part of facts and `!=`
inequalities in any order, and a period. A placeholder starts with an
upper-case letter, a constant with a lower-case one, and a relation is the
name before a parenthesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NamedTuple

FACT = re.compile(r"^\s*([A-Za-z_]\w*)\s*\(\s*([^()]*?)\s*\)\s*$")
INEQUALITY = re.compile(r"^\s*(\w+)\s*!=\s*(\w+)\s*$")
COMMENT_STARTS = ("%", "#")
SEPARATOR = ":-"
PERIOD = "."


class RuleError(ValueError):
    """A line that is not a rule in this grammar."""


class RuleFact(NamedTuple):
    """A relation applied to concepts, each a placeholder or a constant."""

    relation: str
    concepts: tuple[str, ...]


class Inequality(NamedTuple):
    """The builtin `left != right`."""

    left: str
    right: str


@dataclass(frozen=True)
class Rule:
    """A definite rule, or a constraint when the then-part is None."""

    then_part: RuleFact | None
    if_part: tuple[RuleFact, ...]
    inequalities: tuple[Inequality, ...]


def is_placeholder(concept: str) -> bool:
    """Whether a concept is a placeholder, by its upper-case first letter."""
    return concept[:1].isupper()


def _fact(text: str) -> RuleFact:
    match = FACT.match(text)
    if match is None:
        msg = f"not a fact: {text.strip()!r}"
        raise RuleError(msg)
    concepts = tuple(concept.strip() for concept in match.group(2).split(","))
    if any(not re.fullmatch(r"\w+", concept) for concept in concepts):
        msg = f"malformed concepts in {text.strip()!r}"
        raise RuleError(msg)
    return RuleFact(match.group(1), concepts)


def _split_if_part(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for at, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:at])
            start = at + 1
    parts.append(text[start:])
    return parts


def parse_rule(line: str) -> Rule:
    """Parse one rule line.

    Args:
        line: A rule ending in a period, with or without a then-part.

    Returns:
        The rule with its if-part facts and inequalities in source order.

    Raises:
        RuleError: When the line does not fit the grammar.
    """
    text = line.strip()
    if not text.endswith(PERIOD):
        msg = f"missing period: {text!r}"
        raise RuleError(msg)
    text = text[: -len(PERIOD)]
    if SEPARATOR not in text:
        msg = f"no ':-' in {text!r}"
        raise RuleError(msg)
    then_part_text, if_part_text = text.split(SEPARATOR, 1)
    then_part = _fact(then_part_text) if then_part_text.strip() else None
    if_part: list[RuleFact] = []
    inequalities: list[Inequality] = []
    for part in _split_if_part(if_part_text):
        inequality = INEQUALITY.match(part)
        if inequality is not None:
            inequalities.append(Inequality(inequality.group(1), inequality.group(2)))
        else:
            if_part.append(_fact(part))
    if not if_part:
        msg = f"no if_part fact in {text!r}"
        raise RuleError(msg)
    return Rule(then_part, tuple(if_part), tuple(inequalities))


def render(rule: Rule) -> str:
    """The rule as one line of this grammar, which `parse_rule` reads back."""
    parts = [f"{fact.relation}({','.join(fact.concepts)})" for fact in rule.if_part]
    parts.extend(f"{pair.left} != {pair.right}" for pair in rule.inequalities)
    then_part = (
        ""
        if rule.then_part is None
        else f"{rule.then_part.relation}({','.join(rule.then_part.concepts)}) "
    )
    return f"{then_part}:- {', '.join(parts)}."


def parse_rules(text: str) -> tuple[Rule, ...]:
    """Parse every rule line of a file, skipping blank and comment lines."""
    return tuple(
        parse_rule(line)
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith(COMMENT_STARTS)
    )
