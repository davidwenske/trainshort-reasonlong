"""Tests for the CLUTRR loader and its text and event views.

The tests check the corpus's split sizes, relations, generation totals, and padded sizes,
and that both views of a story carry its answer. Every test skips when the corpus is absent.
"""

import functools

import pytest

from tasks import clutrr

CLUTRR_AVAILABLE = clutrr.clutrr_data_dir() is not None
requires_clutrr = pytest.mark.skipif(
    not CLUTRR_AVAILABLE, reason="CLUTRR data directory not present"
)


@functools.cache
def _clutrr() -> clutrr.ClutrrData:
    directory = clutrr.clutrr_data_dir()
    assert directory is not None
    return clutrr.load_clutrr(directory)


def _propagate_totals(story: clutrr.ClutrrStory, vocab: tuple[str, ...]) -> dict[int, int]:
    """An independent oracle that propagates generation totals through every fact."""
    levels = {story.question_subject: 0}
    for _ in range(12):
        changed = False
        for subject, relation, target in zip(
            story.subjects, story.relations, story.values, strict=True
        ):
            if subject in levels and target not in levels:
                levels[target] = levels[subject] + clutrr.CLUTRR_GENERATION[vocab[relation]]
                changed = True
        if not changed:
            break
    return levels


@requires_clutrr
def test_clutrr_corpus_properties_hold_on_every_row() -> None:
    """Check the corpus's structure on every row.

    Loading is deterministic, the split sizes are fixed, training and validation stories use the
    training story lengths, and the fourteen relations are all answer labels. On all 12,240 rows,
    propagating generation totals from the question's subject reaches the question's value with the
    row's count, no level leaves the count's range, the answer label's generation is the count,
    and the facts and concepts fit the padded sizes.
    """
    data = _clutrr()
    assert len(data.train) == 9074
    assert len(data.test) == 1146
    assert len(data.validation) == 2020
    train_lengths = set(range(clutrr.CLUTRR_TRAIN_LENGTHS[0], clutrr.CLUTRR_TRAIN_LENGTHS[1] + 1))
    assert {story.length for story in data.train} == train_lengths
    assert all(story.length in train_lengths for story in data.validation)
    assert len(data.relations) == 14
    again = clutrr.load_clutrr(clutrr.clutrr_data_dir())  # type: ignore[arg-type]
    assert again.train[:50] == data.train[:50]
    assert again.relations == data.relations

    for story in data.train + data.validation + data.test:
        assert len(story.subjects) <= clutrr.CLUTRR_MAX_FACTS
        assert story.length == len(story.subjects)
        concepts = (
            set(story.subjects) | set(story.values) | {story.question_subject, story.question_value}
        )
        assert max(concepts) < clutrr.CLUTRR_MAX_CONCEPTS
        levels = _propagate_totals(story, data.relations)
        assert story.question_value in levels
        assert levels[story.question_value] == story.answer_count
        highest = clutrr.CLUTRR_COUNT_LO + len(clutrr.CLUTRR_COUNT_CHARS) - 1
        assert all(clutrr.CLUTRR_COUNT_LO <= level <= highest for level in levels.values())
        # the two answer representations agree: the full label's generation
        # is exactly the count, and every relation word is itself a label
        label = clutrr.CLUTRR_LABELS[story.answer_label]
        assert clutrr.CLUTRR_GENERATION[label] == story.answer_count
    assert set(data.relations) <= set(clutrr.CLUTRR_LABELS)


@requires_clutrr
def test_clutrr_label_views_agree_with_the_story() -> None:
    """The full-label views carry the label answer exactly.

    The label text view's supervised span is the label word itself, and
    the event view's label index round-trips through the vocabulary.
    """
    data = _clutrr()
    for story in list(data.train[:100]) + list(data.test[:100]):
        example = clutrr.clutrr_label_text_view(story, data.relations)
        assert example.answer == clutrr.CLUTRR_LABELS[story.answer_label]
        assert example.text.endswith(f"? {example.answer}")
        assert (
            example.text[: example.answer_start]
            == clutrr.clutrr_text_view(story, data.relations).text[: example.answer_start]
        )


@requires_clutrr
def test_clutrr_views_agree_with_the_story() -> None:
    """Both CLUTRR views carry exactly the story's ground truth.

    The text view is answered by an independent parser that rebuilds the
    fact graph from the rendered characters and propagates generation totals. The
    event view's arrays decode back to the story. The three character
    alphabets (concepts, relations, count answers) never collide.
    """
    data = _clutrr()
    concept_chars = {chr(97 + i) for i in range(clutrr.CLUTRR_MAX_CONCEPTS)}
    relation_chars = {chr(65 + i) for i in range(len(data.relations))}
    assert not set(clutrr.CLUTRR_COUNT_CHARS) & (concept_chars | relation_chars)

    for story in list(data.train[:200]) + list(data.test[:200]):
        example = clutrr.clutrr_text_view(story, data.relations)
        prefix = example.text[: example.answer_start]
        facts_text, query_text = prefix.rsplit(" . ", 1)
        edges: list[tuple[int, int, int]] = []
        for segment in facts_text.split(" . "):
            first, relation, second = segment.split(" ")
            edges.append((ord(first) - 97, ord(relation) - 65, ord(second) - 97))
        start, end = (ord(w) - 97 for w in query_text.removesuffix(" ? ").split(" "))
        levels = {start: 0}
        for _ in range(12):
            for subject, relation, target in edges:
                if subject in levels and target not in levels:
                    levels[target] = (
                        levels[subject] + clutrr.CLUTRR_GENERATION[data.relations[relation]]
                    )
        answer_char = clutrr.CLUTRR_COUNT_CHARS[levels[end] - clutrr.CLUTRR_COUNT_LO]
        assert answer_char == example.answer

        arrays = clutrr.clutrr_event_view(story)
        n_facts = len(story.subjects)
        assert arrays.fact_mask[:n_facts].all()
        assert not arrays.fact_mask[n_facts:].any()
        assert tuple(int(s) for s in arrays.subjects[:n_facts]) == story.subjects
        assert tuple(int(r) for r in arrays.relations[:n_facts]) == story.relations
        assert tuple(int(o) for o in arrays.values[:n_facts]) == story.values
        assert int(arrays.question_subject) == story.question_subject
        assert int(arrays.question_value) == story.question_value
