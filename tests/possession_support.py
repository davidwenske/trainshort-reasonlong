"""Reference pieces the possession tests check the code against.

The unrestricted readout computed one story at a time: the answer spelled from the
content store, and its exact-match accuracy. The batched readout that scores the reported
runs is checked against it. Neither is used outside the tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

import tasks.possession
from train_eval import possession

if TYPE_CHECKING:
    import fhm


def spell_answers(
    params: fhm.ControllerParams,
    model: possession.PossessionModel,
    stories: list[tasks.possession.PossessionStory],
    pools: tasks.possession.ConceptPools,
) -> list[str]:
    """Answer stories with no candidate list, returning the spelled names.

    The query's value scores range over every concept name rather than the
    story's people, item names are scored alongside people even though
    only people are ever written, and the winning id is spelled out
    of the content store. This is the unrestricted counterpart of the
    restricted readout, matching how a sequence model answers by
    generating an answer string with nothing ruled out in advance.

    Args:
        params: the controller parameters.
        model: the possession model (codebooks and store capacities).
        stories: the stories to answer.
        pools: the concept universe.

    Returns:
        One answer string per story, padding stripped.
    """
    content_store = possession.build_content_store(model, pools)
    budget = max(len(story.events) for story in stories)
    answers: list[str] = []
    for story in stories:
        tensors = possession.story_tensors(tasks.possession.event_view(story, budget))
        scores = possession.unrestricted_scores(params, model, tensors)
        chars = np.asarray(
            possession.read_word(
                content_store,
                scores.argmax().astype(jnp.int32),
                model.subject_codes,
                model.char_codes,
                model.position_codes,
                model.content_capacity,
            )
        )
        answers.append(bytes(chars[chars > 0].astype(np.uint8)).decode("ascii"))
    return answers


def exact_match_accuracy(
    answers: list[str],
    stories: list[tasks.possession.PossessionStory],
    pools: tasks.possession.ConceptPools,
) -> float:
    """The fraction of answers matching the true holder's name exactly.

    Args:
        answers: the answer strings, in story order.
        stories: the stories answered.
        pools: the concept universe naming each person.

    Returns:
        The exact-match accuracy.
    """
    hits = sum(
        answer == pools.people[story.answer_person]
        for answer, story in zip(answers, stories, strict=True)
    )
    return hits / len(stories)
