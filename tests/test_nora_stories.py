"""Tests for NoRA's training stories and how well a set of rules explains their answers.

Questions are grouped into stories, and a set of rules is scored by the answers' relations
the stories hold once the rules are applied, and by the relations they hold outside an answer.
"""

from __future__ import annotations

import nora_support

import nora.data
import nora.rules
import nora.stories

WORLD = nora.rules.parse_rules(
    """
    parent_of(X,Y) :- father_of(X,Y).
    parent_of(X,Y) :- mother_of(X,Y).
    grandparent_of(X,Z) :- parent_of(X,Y), parent_of(Y,Z).
    is_male(X) :- father_of(X,Y).
    """
)
VOCABULARY = ("parent_of", "grandparent_of", "father_of", "mother_of")
N_BINS = 256


def _closed(
    facts: tuple[nora.data.Fact, ...], rules: tuple[nora.rules.Rule, ...]
) -> frozenset[nora.data.Fact]:
    """The facts a bundle store reads once it holds the story and the rules are applied."""
    store = nora_support.fact_store(list(facts), n_bins=N_BINS)
    nora_support.close(store, rules)
    return nora_support.held(store)


def _story(name: str, facts: tuple[nora.data.Fact, ...]) -> nora.stories.Story:
    """Label every ordered pair of distinct concepts with the world's closure over VOCABULARY."""
    closure = _closed(facts, WORLD)
    concepts = sorted({t for _, of_fact in facts for t in of_fact if isinstance(t, int)})
    pairs = tuple(
        (s, t, frozenset(r for r in VOCABULARY if (r, (s, t)) in closure))
        for s in concepts
        for t in concepts
        if s != t
    )
    return nora.stories.Story(facts, pairs)


def _tagged(*genders: tuple[int, str]) -> tuple[nora.data.Fact, ...]:
    return tuple((f"is_{gender}", (concept,)) for concept, gender in genders)


# Every person is tagged with a gender.
STORIES = [
    _story(
        "a",
        (
            ("father_of", (0, 1)),
            ("father_of", (1, 2)),
            *_tagged((0, "male"), (1, "male"), (2, "female")),
        ),
    ),
    _story(
        "b",
        (
            ("father_of", (3, 4)),
            ("mother_of", (4, 5)),
            *_tagged((3, "male"), (4, "female"), (5, "male")),
        ),
    ),
    _story(
        "c",
        (
            ("mother_of", (6, 7)),
            ("father_of", (7, 8)),
            *_tagged((6, "female"), (7, "male"), (8, "female")),
        ),
    ),
    _story(
        "d",
        (
            ("mother_of", (9, 10)),
            ("mother_of", (10, 11)),
            *_tagged((9, "female"), (10, "female"), (11, "male")),
        ),
    ),
]


def test_gather_groups_instances_by_story() -> None:
    """Instances of one story share its facts and contribute one labeled pair each."""
    rows = [
        nora.data.Instance(
            (0, 1),
            (("father_of", (0, 1)),),
            (),
            (0, 1),
            "parent_of",
            frozenset({"parent_of", "father_of"}),
            {},
            ("s", 1),
        ),
        nora.data.Instance(
            (0, 1),
            (("father_of", (0, 1)),),
            (),
            (1, 0),
            "child_of",
            frozenset({"child_of"}),
            {},
            ("s", 1),
        ),
    ]
    stories = nora.stories.gather(rows)
    assert list(stories) == [("s", 1)]
    assert stories[("s", 1)].pairs == (
        (0, 1, frozenset({"parent_of", "father_of"})),
        (1, 0, frozenset({"child_of"})),
    )


def test_fit_counts_positives_derived_and_gold_violations() -> None:
    """Fit is the labeled positives, explicit or derived, and the relations derived outside gold."""
    rules = nora.rules.parse_rules(
        "parent_of(X,Y) :- father_of(X,Y).\nparent_of(X,Y) :- mother_of(X,Y)."
    )
    fit = nora.stories.fit(STORIES, rules)
    # Every ordered pair is labeled; each story has two explicit parent facts and their parent_of.
    assert fit == nora.stories.Fit(positives=16, violations=0)
    wrong = nora.rules.parse_rules("grandparent_of(X,Y) :- father_of(X,Y).")
    assert nora.stories.fit(STORIES, wrong).violations == len(STORIES)


def test_the_solver_fires_rules_of_shapes_only_the_generic_space_lists() -> None:
    """A triangle if-part and an if-part of two facts on the pair both derive their then-parts."""
    rules = nora.rules.parse_rules(
        """
        sibling_of(X,Y) :- sister_of(X,Y), mother_of(Z,X), mother_of(Z,Y), X != Y, Z != X, Z != Y.
        close_to(X,Y) :- sister_of(X,Y), colleague_of(Y,X), X != Y.
        """
    )
    facts: tuple[nora.data.Fact, ...] = (
        ("sister_of", (0, 1)),
        ("colleague_of", (1, 0)),
        ("mother_of", (2, 0)),
        ("mother_of", (2, 1)),
        ("sister_of", (3, 4)),
    )
    closure = _closed(facts, rules)
    assert ("sibling_of", (0, 1)) in closure
    assert ("close_to", (0, 1)) in closure
    assert ("sibling_of", (3, 4)) not in closure
    assert ("close_to", (3, 4)) not in closure
