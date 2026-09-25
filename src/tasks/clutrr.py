"""The CLUTRR benchmark in two projections: net generation and the full label.

CLUTRR (Sinha et al., 2019) states kinship facts between concepts and asks
how one queried concept relates to another. The training split holds stories
of two and three facts, and the test split reaches ten facts. The
net-generation projection predicts the signed number of generations
separating the queried pair; the full-label projection predicts the
relation label itself. The dataset is distributed under CC-BY-NC 4.0 and is
not shipped with this repository. The loader reads a local directory (the
Hugging Face dataset ``CLUTRR/v1``, configuration ``gen_train23_test2to10``),
found through the ``CLUTRR_DATA_DIR`` environment variable or the
repository-local ``data/clutrr/gen_train23_test2to10`` copy that
``run.py fetch-clutrr`` writes.
"""

import ast
import csv
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from tasks import TextExample

# The integer offset each relation label carries. A positive offset steps
# down the family tree toward descendants, so daughter carries +1 and
# father carries -1. Offsets add along a story's path to its answer's
# offset, and the test suite checks this on every row.
CLUTRR_GENERATION = {
    "aunt": -1,
    "brother": 0,
    "daughter": 1,
    "daughter-in-law": 1,
    "father": -1,
    "father-in-law": -1,
    "granddaughter": 2,
    "grandfather": -2,
    "grandmother": -2,
    "grandson": 2,
    "husband": 0,
    "mother": -1,
    "mother-in-law": -1,
    "nephew": 1,
    "niece": 1,
    "sister": 0,
    "son": 1,
    "son-in-law": 1,
    "uncle": -1,
    "wife": 0,
}

# The count's five values start here. The test suite verifies that no concept's
# propagated total ever leaves them.
CLUTRR_COUNT_LO = -2

# The sorted answer-label vocabulary. The story relations are a
# subset, so relations and answers share one value space.
CLUTRR_LABELS = tuple(sorted(CLUTRR_GENERATION))

# The text view's answer alphabet, one character per value of the count, chosen outside
# both the concept letters and the relation letters.
CLUTRR_COUNT_CHARS = "VWXYZ"

# Corpus-measured budgets, checked by the test suite. Concepts per story
# and facts per story never exceed these.
CLUTRR_MAX_CONCEPTS = 11
CLUTRR_MAX_FACTS = 10

# The released split's training regime, stories of two and three facts
# (the ``gen_train23_test2to10`` configuration). The test suite pins it
# against the loaded corpus, and figures shade this span as the
# training regime on extrapolation plots.
CLUTRR_TRAIN_LENGTHS = (2, 3)

# The environment variable naming the dataset directory.
CLUTRR_DATA_ENV = "CLUTRR_DATA_DIR"


class ClutrrStory(NamedTuple):
    """One CLUTRR story, holding its facts, the query pair, and both answer forms.

    ``answer_count`` is the net-generation projection. ``answer_label``
    indexes :data:`CLUTRR_LABELS`, the full kinship label.
    """

    subjects: tuple[int, ...]
    relations: tuple[int, ...]
    values: tuple[int, ...]
    question_subject: int
    question_value: int
    answer_count: int
    answer_label: int
    length: int


class ClutrrData(NamedTuple):
    """The loaded benchmark, holding all three splits and the relation vocabulary.

    The validation split shares the training regime's story lengths and
    serves early stopping and model selection. The test split never feeds
    training or model selection.
    """

    train: tuple[ClutrrStory, ...]
    validation: tuple[ClutrrStory, ...]
    test: tuple[ClutrrStory, ...]
    relations: tuple[str, ...]


class ClutrrArrays(NamedTuple):
    """A CLUTRR story's event view, padded fact arrays and the query."""

    subjects: npt.NDArray[np.int32]
    relations: npt.NDArray[np.int32]
    values: npt.NDArray[np.int32]
    fact_mask: npt.NDArray[np.float32]
    question_subject: npt.NDArray[np.int32]
    question_value: npt.NDArray[np.int32]


def clutrr_data_dir() -> Path | None:
    """Locate the CLUTRR data directory, or None when it is absent.

    Uses ``CLUTRR_DATA_DIR`` when set, otherwise the repository-local
    ``data/clutrr/gen_train23_test2to10`` path, and returns it only if it
    contains ``train.csv``. Consumers
    (and the test suite) treat None as "skip", so the repository works
    without the dataset present.

    Returns:
        The directory containing ``train.csv``, ``validation.csv``, and
        ``test.csv``, or None.
    """
    override = os.environ.get(CLUTRR_DATA_ENV)
    candidate = (
        Path(override)
        if override
        else Path(__file__).parents[2] / "data" / "clutrr" / "gen_train23_test2to10"
    )
    return candidate if (candidate / "train.csv").exists() else None


def _parse_clutrr_rows(path: Path, vocabulary: dict[str, int]) -> tuple[ClutrrStory, ...]:
    """Parse one CLUTRR csv split into stories under a fixed relation vocabulary."""
    stories: list[ClutrrStory] = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            edges = ast.literal_eval(row["story_edges"])
            types = ast.literal_eval(row["edge_types"])
            question_subject, question_value = ast.literal_eval(row["query_edge"])
            answer = row["target_text"]
            if answer not in CLUTRR_GENERATION:
                message = f"unknown answer label {answer!r}"
                raise ValueError(message)
            unknown = [kind for kind in types if kind not in vocabulary]
            if unknown:
                message = f"relations {unknown!r} missing from the training vocabulary"
                raise ValueError(message)
            stories.append(
                ClutrrStory(
                    subjects=tuple(int(a) for a, _ in edges),
                    relations=tuple(vocabulary[kind] for kind in types),
                    values=tuple(int(b) for _, b in edges),
                    question_subject=int(question_subject),
                    question_value=int(question_value),
                    answer_count=CLUTRR_GENERATION[answer],
                    answer_label=CLUTRR_LABELS.index(answer),
                    length=len(edges),
                )
            )
    return tuple(stories)


def load_clutrr(directory: Path) -> ClutrrData:
    """Load the three CLUTRR splits under the training split's relation vocabulary.

    The vocabulary is the sorted set of relation words appearing as story
    edges in training. A validation or test row using a relation outside it
    would be untrainable, so it raises a ValueError, as does any row whose
    answer label is unknown.

    Args:
        directory: the dataset directory holding ``train.csv``,
            ``validation.csv``, and ``test.csv``.

    Returns:
        The loaded benchmark.
    """
    with (directory / "train.csv").open() as handle:
        observed = sorted(
            {kind for row in csv.DictReader(handle) for kind in ast.literal_eval(row["edge_types"])}
        )
    vocabulary = {kind: index for index, kind in enumerate(observed)}
    return ClutrrData(
        train=_parse_clutrr_rows(directory / "train.csv", vocabulary),
        validation=_parse_clutrr_rows(directory / "validation.csv", vocabulary),
        test=_parse_clutrr_rows(directory / "test.csv", vocabulary),
        relations=tuple(observed),
    )


def clutrr_event_view(story: ClutrrStory, max_facts: int = CLUTRR_MAX_FACTS) -> ClutrrArrays:
    """Render a CLUTRR story as the padded fact arrays FHM reads from.

    Args:
        story: the story to render.
        max_facts: the static fact budget to pad to.

    Returns:
        The event arrays.

    Raises:
        ValueError: if the story exceeds the fact budget.
    """
    n_facts = len(story.subjects)
    if n_facts > max_facts:
        message = f"story has {n_facts} facts but the budget is {max_facts}"
        raise ValueError(message)
    subjects = np.zeros(max_facts, dtype=np.int32)
    relations = np.zeros(max_facts, dtype=np.int32)
    values = np.zeros(max_facts, dtype=np.int32)
    fact_mask = np.zeros(max_facts, dtype=np.float32)
    subjects[:n_facts] = story.subjects
    relations[:n_facts] = story.relations
    values[:n_facts] = story.values
    fact_mask[:n_facts] = 1.0
    return ClutrrArrays(
        subjects=subjects,
        relations=relations,
        values=values,
        fact_mask=fact_mask,
        question_subject=np.asarray(story.question_subject, dtype=np.int32),
        question_value=np.asarray(story.question_value, dtype=np.int32),
    )


def clutrr_text_view(story: ClutrrStory, relations: tuple[str, ...]) -> TextExample:
    """Render a CLUTRR story as byte-level text, the sequence baselines' view.

    Concepts become lowercase letters and relations uppercase letters, facts
    join with period separators in story order, the query names the two
    concepts before a question mark, and the answer is the single count
    character, the only supervised position.

    Args:
        story: the story to render.
        relations: the closed relation vocabulary, unused because a relation's letter is its index.

    Returns:
        The rendered example with its answer span.
    """
    del relations  # unused: a relation's letter comes from its index alone
    prefix = _clutrr_prefix(story)
    answer = CLUTRR_COUNT_CHARS[story.answer_count - CLUTRR_COUNT_LO]
    return TextExample(text=prefix + answer, answer_start=len(prefix), answer=answer)


def _clutrr_prefix(story: ClutrrStory) -> str:
    """The shared story-and-query rendering both CLUTRR text views use."""
    facts = " . ".join(
        f"{chr(97 + subject)} {chr(65 + relation)} {chr(97 + target)}"
        for subject, relation, target in zip(
            story.subjects, story.relations, story.values, strict=True
        )
    )
    return f"{facts} . {chr(97 + story.question_subject)} {chr(97 + story.question_value)} ? "


def clutrr_label_text_view(story: ClutrrStory, relations: tuple[str, ...]) -> TextExample:
    """Render a CLUTRR story with the full kinship label as the answer.

    The story and query render identically to the net-generation view. The
    supervised span is the answer label word itself, so a sequence model
    answers by producing the label string.

    Args:
        story: the story to render.
        relations: the closed relation vocabulary, unused because a relation's letter is its index.

    Returns:
        The rendered example with the label word as its answer span.
    """
    del relations  # unused: a relation's letter comes from its index alone
    prefix = _clutrr_prefix(story)
    answer = CLUTRR_LABELS[story.answer_label]
    return TextExample(text=prefix + answer, answer_start=len(prefix), answer=answer)
