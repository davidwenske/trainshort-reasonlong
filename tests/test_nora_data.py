"""Tests for the NoRA instance loader.

The CSV shape follows the published split (Hugging Face `axd353/NoRA`)
and the generator (`story_builders/world_descriptors/*.py` in
`axd353/WhenNoPathsLeadToRome`): a story is `story_edges` zipped with
`edge_types`, a self-loop edge is a unary tag, and an ambiguous fact is one
edge into an `amb_nodeK` pseudo-concept followed by its candidate edges.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import nora.data

# --- Fixture ---

OPEC_SPLIT = Path(__file__).parent.parent / "data" / "nora" / "test_subset3_2_OutOfSampleOPEC.csv"

# One story: persons 0..3 and place 4; 1 is female with no daughters; 3 is
# underage. An exactly-one choice on father_of(0, ·) over {1, 2} and an
# at-least-one choice on living_in(2, ·) over {4, 3}.
EDGES = [
    (0, 0),
    (0, 0),
    (1, 1),
    (1, 1),
    (1, 1),
    (2, 2),
    (3, 3),
    (3, 3),
    (4, 4),
    (2, 1),
    (0, "amb_node0"),
    ("amb_node0", 1),
    ("amb_node0", 2),
    (2, "amb_node1"),
    ("amb_node1", 4),
    ("amb_node1", 3),
]
TYPES = [
    "is_person",
    "is_male",
    "is_person",
    "is_female",
    "no_daughters",
    "is_person",
    "is_person",
    "is_underage",
    "is_place",
    "sibling_of",
    "father_of",
    "amb_exactly_1_true",
    "amb_exactly_1_true",
    "living_in",
    "amb_atleast_1_true",
    "amb_atleast_1_true",
]
ROW = {
    "query_edge": "(2, 1)",
    "query_relation": "sister_of",
    "story_index": "7",
    "source_file": "result_1.csv",
    "original_row_index": "3",
    "other_relationships": "['sibling_of']",
    "Reasoning Depth": "1.0",
    "Reasoning Width": "2",
    "BL": "0.5",
    "OPEC": "1",
    "story_edges": str(EDGES),
    "edge_types": str(TYPES),
}


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# --- Decoding ---


def test_self_loops_become_unary_facts_named_by_their_tag() -> None:
    """A tag on a self-loop edge is a unary fact under that tag, one relation per tag."""
    facts, choices = nora.data.decode_story(EDGES[:9], TYPES[:9])
    assert choices == ()
    assert set(facts) == {
        ("is_person", (0,)),
        ("is_male", (0,)),
        ("is_person", (1,)),
        ("is_female", (1,)),
        ("no_daughters", (1,)),
        ("is_person", (2,)),
        ("is_person", (3,)),
        ("is_underage", (3,)),
        ("is_place", (4,)),
    }


def test_binary_edges_are_binary_facts() -> None:
    """An edge between two concepts is a binary fact with the same argument order."""
    facts, _ = nora.data.decode_story([(2, 1)], ["sibling_of"])
    assert facts == (("sibling_of", (2, 1)),)


def test_ambiguous_groups_decode_to_choices() -> None:
    """An amb node with its candidates is one choice with the bound its tag names."""
    facts, choices = nora.data.decode_story(EDGES[10:], TYPES[10:])
    assert facts == ()
    assert choices == (
        nora.data.Choice("father_of", 0, (1, 2), exactly_one=True),
        nora.data.Choice("living_in", 2, (4, 3), exactly_one=False),
    )


def test_malformed_ambiguous_group_is_rejected() -> None:
    """An amb node with no incoming relation edge, or one candidate, raises."""
    with pytest.raises(nora.data.StoryError, match="amb_node0"):
        nora.data.decode_story([("amb_node0", 1)], ["amb_exactly_1_true"])
    with pytest.raises(nora.data.StoryError, match="amb_node0"):
        nora.data.decode_story(
            [(0, "amb_node0"), ("amb_node0", 1)], ["father_of", "amb_exactly_1_true"]
        )


# --- Reading ---


def test_read_instances_builds_the_instance(tmp_path: Path) -> None:
    """A row becomes an Instance with concepts, facts, choices, query, and the gold set."""
    path = _write(tmp_path / "split.csv", [ROW])
    (instance,) = list(nora.data.read_instances(path))
    assert instance.concepts == (0, 1, 2, 3, 4)
    assert len(instance.facts) == 10
    assert len(instance.choices) == 2
    assert instance.query == (2, 1)
    assert instance.relation == "sister_of"
    assert instance.gold == frozenset({"sister_of", "sibling_of"})
    assert instance.metrics == {
        "Reasoning Depth": 1.0,
        "Reasoning Width": 2.0,
        "BL": 0.5,
        "OPEC": 1.0,
    }
    assert instance.story == ("result_1.csv", 7)


def test_read_instances_honors_the_limit(tmp_path: Path) -> None:
    """A limit stops the reader after that many rows."""
    path = _write(tmp_path / "split.csv", [ROW, ROW, ROW])
    assert len(list(nora.data.read_instances(path, limit=2))) == 2


@pytest.mark.skipif(not OPEC_SPLIT.exists(), reason="published OPEC split not downloaded")
def test_published_opec_split_decodes_end_to_end() -> None:
    """Every row of the published OPEC split decodes, with 2 or 3 candidates per choice."""
    instances = list(nora.data.read_instances(OPEC_SPLIT))
    assert len(instances) == 216
    for instance in instances:
        assert instance.relation in instance.gold
        assert all(2 <= len(choice.candidates) <= 3 for choice in instance.choices)
        assert all(isinstance(concept, int) for concept in instance.concepts)


# --- The published hard label ---

# A derivation chain in the released shape: entry 0 derives the query from
# father_of(0, 1), a candidate of the exactly-one choice on father_of(0, ·);
# entry 1 is the two-places contradiction on living_in(2, ·).
DERIVES = "fact: father_of(0,1)  |  sister_of(2,1) :- father_of(0,1), father_of(0,2)."
CONTRADICTS = {
    "!=(4,3)": "",
    "living_in(2,4)": "fact: living_in(2,4)",
    "living_in(2,3)": "fact: living_in(2,3)",
}
CHAIN = {0: {"sister_of(2,1)": DERIVES}, 1: CONTRADICTS}


def test_published_hard_needs_a_cited_candidate_and_a_contradiction() -> None:
    """A row is hard only when a derivation cites a candidate fact and a version contradicts."""
    row = {**ROW, "derivation_chain": str(CHAIN)}
    assert nora.data.published_hard(row)
    without_contradiction = {**ROW, "derivation_chain": str({0: CHAIN[0]})}
    assert not nora.data.published_hard(without_contradiction)
    definite = "fact: sibling_of(2,1)  |  sister_of(2,1) :- sibling_of(2,1)."
    from_definite = {0: {"sister_of(2,1)": definite}, 1: CONTRADICTS}
    assert not nora.data.published_hard({**ROW, "derivation_chain": str(from_definite)})
    assert not nora.data.published_hard(ROW)


def test_read_instances_carries_the_published_hard_label(tmp_path: Path) -> None:
    """The label reaches the instance, and a row without the column is not hard."""
    path = _write(tmp_path / "split.csv", [{**ROW, "derivation_chain": str(CHAIN)}])
    (instance,) = list(nora.data.read_instances(path))
    assert instance.hard_published
    (plain,) = list(nora.data.read_instances(_write(tmp_path / "plain.csv", [ROW])))
    assert not plain.hard_published
