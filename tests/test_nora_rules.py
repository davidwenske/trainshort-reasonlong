"""Tests for the NoRA rule parser.

The grammar is the subset of Clingo that NoRA's rules use: a then-part fact or
none, `:-`, an if-part of facts and `!=` inequalities, a period. Placeholders start
with an upper-case letter, constants with a lower-case one.
"""

from __future__ import annotations

import pytest

import nora.rules
from nora.rules import Inequality, Rule, RuleFact


def test_chain_rule_with_inequality() -> None:
    """A rule parses into its then-part, if-part facts, and inequalities in order."""
    rule = nora.rules.parse_rule("sibling_of(Y, X) :- parent_of(Z1, X) , child_of(Y, Z1), Y != X.")
    assert rule == Rule(
        then_part=RuleFact("sibling_of", ("Y", "X")),
        if_part=(RuleFact("parent_of", ("Z1", "X")), RuleFact("child_of", ("Y", "Z1"))),
        inequalities=(Inequality("Y", "X"),),
    )


def test_constants_and_unary_facts() -> None:
    """Lower-case arguments are constants, and a one-argument fact is allowed."""
    rule = nora.rules.parse_rule("has_property(X, no_daughters):- parent_of(X,Y), is_person(Y).")
    assert rule.then_part == RuleFact("has_property", ("X", "no_daughters"))
    assert rule.if_part == (RuleFact("parent_of", ("X", "Y")), RuleFact("is_person", ("Y",)))
    assert nora.rules.is_placeholder("X")
    assert nora.rules.is_placeholder("Z1")
    assert not nora.rules.is_placeholder("no_daughters")


def test_constraint_has_no_then_part() -> None:
    """A rule starting with `:-` is a constraint, then-part None."""
    rule = nora.rules.parse_rule(":- spouse_of(X,U), spouse_of(X,V), U != V.")
    assert rule.then_part is None
    assert len(rule.if_part) == 2
    assert rule.inequalities == (Inequality("U", "V"),)


def test_capitalised_relation_is_a_relation() -> None:
    """A relation name is whatever precedes the parenthesis, whatever its case."""
    rule = nora.rules.parse_rule("Not_living_in(X,V) :- living_in(X,U), U != V.")
    assert rule.then_part == RuleFact("Not_living_in", ("X", "V"))


@pytest.mark.parametrize(
    "text",
    [
        "sibling_of(X,Y) :- brother_of(X,Y)",
        "sibling_of(X,Y :- brother_of(X,Y).",
        "sibling_of(X,Y).",
        ":- .",
        "sibling_of(X,Y) :- X != Y.",
    ],
)
def test_malformed_rules_are_rejected(text: str) -> None:
    """No period, unbalanced parentheses, a fact, an empty if-part, or only inequalities."""
    with pytest.raises(nora.rules.RuleError):
        nora.rules.parse_rule(text)


def test_parse_rules_skips_blank_and_comment_lines() -> None:
    """Blank lines and lines starting with `%` or `#` are not rules."""
    rules = nora.rules.parse_rules("% note\n\n## note\nsibling_of(X,Y) :- brother_of(X,Y).\n")
    assert len(rules) == 1


def test_render_round_trips_through_parse() -> None:
    """Rendering a rule and parsing it back gives the same rule, constraints included."""
    for text in (
        "sibling_of(Y,X) :- parent_of(Z1,X), child_of(Y,Z1), Y != X.",
        ":- spouse_of(X,U), spouse_of(X,V), U != V.",
        "has_property(X,no_daughters) :- parent_of(X,Y), belongs_to_group(Y,male).",
    ):
        rule = nora.rules.parse_rule(text)
        assert nora.rules.parse_rule(nora.rules.render(rule)) == rule
