"""Possession: the model's codebooks, the controller, and both readouts.

The possession store replaces values inside loaded bundles, so it is
chunked at the presence-criterion capacity computed for the presence floor
it uses. The controller trains by answer cross-entropy alone, one story
per step, and evaluation runs hard selection over the held-out grid and
its train-concept twin under the restricted readout (the story's four people) and the
unrestricted readout
(every concept name, spelled from the content store).
"""

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import optax  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Complex, Float, Int

import fhm
import tasks.possession
from train_eval import N_BINS, PRESENCE_FLOOR, OptimizerState

# The byte-level character vocabulary every word encoding draws from.
CHAR_VOCAB = 128

# Every name the unrestricted readout may answer with, people and items
# alike, so no candidate list narrows the answer space.
N_CONCEPTS = tasks.possession.N_PEOPLE + tasks.possession.N_ITEMS

# The training settings. Answer cross-entropy only, one story per
# optimizer step, stories drawn from the training ranges.
TRAIN_STEPS = 3000
LEARNING_RATE = 5e-3
TRAIN_EVENT_BUDGET = tasks.possession.max_events_for(
    tasks.possession.TRAIN_DEPTH_RANGE[1], tasks.possession.TRAIN_DISTRACT_RANGE[1]
)


# The gate's two options are to write an event's fact or to do nothing. This is
# the column of the controller's output that writes.
WRITE_OPTION = 0


def track_story(
    params: fhm.ControllerParams,
    verb_signatures: Complex[Array, "n_events nb"],
    event_items: Int[Array, "n_events"],
    event_values: Int[Array, "n_events"],
    event_mask: Float[Array, "n_events"],
    query_item: Int[Array, ""],
    subject_codes: Complex[Array, "n_concepts nb"],
    relation: Complex[Array, "nb"],
    value_codes: Complex[Array, "n_values nb"],
    capacity: int,
    floor: float,
    hard: bool,
) -> Float[Array, "n_values"]:
    """Run one event stream through the gated store and read out the query.

    Each event names a verb, an item, and a value. The controller reads
    the verb's signature and decides, through its write-option weight,
    how hard the event writes. The events are applied in stream order by a
    scan over :func:`fhm.write_value`, padding events are silenced by the
    mask, and the query item's value scores are returned. These are soft
    reads for training, and the same scan serves evaluation under hard
    selection.

    Args:
        params: the controller parameters.
        verb_signatures: each event's verb signature.
        event_items: each event's item id.
        event_values: each event's value id.
        event_mask: one for real events, zero for padding.
        query_item: the item whose value answers the story.
        subject_codes: the frozen codebook of the concepts' subject codes.
        relation: the relation code values are bound under.
        value_codes: the value codebook.
        capacity: the bundle capacity of the story state, static.
        floor: the presence floor of the create-vs-replace decision.
        hard: one-hot selection at evaluation, soft mixture in training. Static.

    Returns:
        The query item's cosine scores over the value codebook.
    """
    gates = fhm.select_option(params, verb_signatures, hard)[..., WRITE_OPTION] * event_mask
    n_concepts, n_bins = subject_codes.shape

    def apply_event(
        state: Complex[Array, "n_bundles nb"],
        event: tuple[Int[Array, ""], Int[Array, ""], Float[Array, ""]],
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        item, value, gate = event
        written = fhm.write_value(
            state, item, value, subject_codes, relation, value_codes, capacity, floor, gate
        )
        return written, None

    state, _ = jax.lax.scan(
        apply_event,
        fhm.empty_state(n_concepts, capacity, n_bins),
        (event_items, event_values, gates),
    )
    return fhm.value_scores(state, query_item, subject_codes, relation, value_codes, capacity)


# The content store: each concept's name, one character per binding,
# spelled back one position at a time.


def store_words(
    subject_codes: Complex[Array, "n_concepts nb"],
    words: Int[Array, "n_concepts span"],
    char_codes: Complex[Array, "vocab nb"],
    position_codes: Complex[Array, "span nb"],
    capacity: int,
) -> Complex[Array, "n_bundles span nb"]:
    """Store one character span per concept into a chunked content store.

    Every character is bound to its concept's subject code and its within-word
    position, and the spans are grouped into bundles of at most
    ``capacity``, so each bundle superposes a bounded number of spans.

    Args:
        subject_codes: the frozen codebook of the concepts' subject codes.
        words: each concept's character ids, zero-padded to a common span.
        char_codes: the character codebook.
        position_codes: one code per within-word position.
        capacity: the bundle capacity, a static int.

    Returns:
        The content store, shape ``[n_bundles, span, n_bins]``.
    """
    n_concepts, span = words.shape
    n_bins = subject_codes.shape[-1]
    n_bundles = -(-n_concepts // capacity)
    bindings = fhm.bind(
        subject_codes[:n_concepts][:, None, :], position_codes[:span][None], char_codes[words]
    )
    padding = n_bundles * capacity - n_concepts
    if padding:
        bindings = jnp.pad(bindings, ((0, padding), (0, 0), (0, 0)))  # pyright: ignore[reportUnknownMemberType]
    return bindings.reshape(n_bundles, capacity, span, n_bins).sum(axis=1)


def read_word(
    store: Complex[Array, "n_bundles span nb"],
    concept: Int[Array, ""],
    subject_codes: Complex[Array, "n_concepts nb"],
    char_codes: Complex[Array, "vocab nb"],
    position_codes: Complex[Array, "span nb"],
    capacity: int,
) -> Int[Array, "span"]:
    """Spell a stored concept back to its character ids.

    Unbinding the concept's bundle by its subject code and each position code
    recovers that position's character, which snaps to the codebook. The
    place of every character is known, so each character is read directly, not
    searched for.

    Args:
        store: the content store from :func:`store_words`.
        concept: the concept to spell.
        subject_codes: the frozen codebook of the concepts' subject codes.
        char_codes: the character codebook to snap against.
        position_codes: one code per within-word position.
        capacity: the bundle capacity the store was built with, static.

    Returns:
        The concept's character ids, padding included.
    """
    span = store.shape[1]
    recovered = fhm.unbind(
        store[concept // capacity], subject_codes[concept][None], position_codes[:span]
    )
    return fhm.cosine_scores(recovered, char_codes).argmax(axis=-1).astype(jnp.int32)


class PossessionModel(NamedTuple):
    """The possession model's codebooks, relation code, and store capacities."""

    item_subject_codes: Complex[Array, "n_items nb"]
    person_codes: Complex[Array, "n_people nb"]
    concept_codes: Complex[Array, "n_concepts nb"]
    subject_codes: Complex[Array, "n_concepts nb"]
    relation: Complex[Array, "nb"]
    char_codes: Complex[Array, "vocab nb"]
    position_codes: Complex[Array, "span nb"]
    capacity: int
    content_capacity: int


class StoryTensors(NamedTuple):
    """One story's event view as device arrays."""

    verbs: Int[Array, "n_events span"]
    persons: Int[Array, "n_events"]
    items: Int[Array, "n_events"]
    mask: Float[Array, "n_events"]
    query_item: Int[Array, ""]
    people: Int[Array, "story_people"]
    answer_index: Int[Array, ""]


def build_possession_model(seed: int, n_bins: int = N_BINS) -> PossessionModel:
    """Assemble the possession model's codebooks and store capacities.

    Seven codebooks draw from the consecutive seeds ``seed`` to
    ``seed + 6``. The state store takes the presence capacity and the
    content store the argmax capacity, as the comments below explain.

    Args:
        seed: the base seed.
        n_bins: the number of frequency bins.

    Returns:
        The model.
    """
    # The state store replaces values in loaded bundles, so it takes the
    # presence capacity for its presence floor. The content store is written
    # once and read by argmax, so it takes the argmax capacity over the
    # character codebook it discriminates against.
    capacity = fhm.presence_capacity(n_bins=n_bins, floor=PRESENCE_FLOOR)
    content_capacity = fhm.argmax_capacity(n_bins=n_bins, n_codes=CHAR_VOCAB)
    # Only people are ever written as values, but the unrestricted readout
    # ranges over every concept name. The item codes below are appended as
    # distractors the read must reject, so widening the candidate set
    # leaves the codes actually written untouched.
    person_codes = fhm.random_unitary_codes(tasks.possession.N_PEOPLE, n_bins, seed + 1)
    item_name_codes = fhm.random_unitary_codes(tasks.possession.N_ITEMS, n_bins, seed + 5)
    return PossessionModel(
        item_subject_codes=fhm.random_unitary_codes(tasks.possession.N_ITEMS, n_bins, seed),
        person_codes=person_codes,
        concept_codes=jnp.concatenate([person_codes, item_name_codes], axis=0),
        subject_codes=fhm.random_unitary_codes(N_CONCEPTS, n_bins, seed + 6),
        relation=fhm.random_unitary_codes(1, n_bins, seed + 2)[0],
        char_codes=fhm.random_unitary_codes(CHAR_VOCAB, n_bins, seed + 3),
        position_codes=fhm.random_unitary_codes(tasks.possession.WORD_SPAN, n_bins, seed + 4),
        capacity=capacity,
        content_capacity=content_capacity,
    )


def story_tensors(arrays: tasks.possession.EventArrays) -> StoryTensors:
    """Move one story's event view onto the device."""
    return StoryTensors(
        verbs=fhm.device_array(arrays.verbs),
        persons=fhm.device_array(arrays.persons),
        items=fhm.device_array(arrays.items),
        mask=fhm.device_array(arrays.mask),
        query_item=fhm.device_array(arrays.query_item),
        people=fhm.device_array(arrays.people),
        answer_index=fhm.device_array(arrays.answer_index),
    )


def story_people_scores(
    params: fhm.ControllerParams, model: PossessionModel, story: StoryTensors, hard: bool
) -> Float[Array, "story_people"]:
    """Run one story through the gated store and read the scores of the story's people.

    Verb signatures are built from the frozen character and position
    codebooks, the event stream runs through the controller-gated scan,
    and the query's value scores are restricted to the story's people,
    the restricted readout every model under comparison answers.

    Args:
        params: the controller parameters.
        model: the possession model (codebooks and store capacities).
        story: the story tensors.
        hard: one-hot selection at eval, soft mixture in training. Static.

    Returns:
        The query's cosine scores at the story's people.
    """
    signatures = fhm.word_signature(model.char_codes, model.position_codes, story.verbs)
    scores = track_story(
        params,
        signatures,
        story.items,
        story.persons,
        story.mask,
        story.query_item,
        model.item_subject_codes,
        model.relation,
        model.person_codes,
        model.capacity,
        PRESENCE_FLOOR,
        hard,
    )
    return scores[story.people]


def person_scores(
    params: fhm.ControllerParams, model: PossessionModel, story: StoryTensors, hard: bool
) -> Float[Array, "n_people"]:
    """:func:`story_people_scores` with nobody ruled out: the query's scores at every person.

    The same scan and the same read. Nothing rules a person out, so the answer
    is chosen among all the people the store can hold, not the story's four.
    """
    signatures = fhm.word_signature(model.char_codes, model.position_codes, story.verbs)
    return track_story(
        params,
        signatures,
        story.items,
        story.persons,
        story.mask,
        story.query_item,
        model.item_subject_codes,
        model.relation,
        model.person_codes,
        model.capacity,
        PRESENCE_FLOOR,
        hard,
    )


# The scoring function the trainer and the evaluator call. The default is
# :func:`story_people_scores`, and each ablation passes a variant in its place.
PossessionScores = Callable[
    ["fhm.ControllerParams", "PossessionModel", "StoryTensors", bool],
    Float[Array, "story_people"],
]


def _scoring_and_target(
    scores_fn: PossessionScores | None, every_person: bool
) -> tuple[PossessionScores, Callable[[StoryTensors], Int[Array, ""]]]:
    """The scoring path and the index of the answer among its scores.

    The restricted readout's answer is its place among the story's people. The every-person
    readout's is the answer person's place in the codebook, and its scoring path,
    :func:`person_scores` unless an ablation passes its own, must score every person
    in the codebook.
    """
    if every_person:
        path = scores_fn if scores_fn is not None else person_scores

        def every_person_scores(
            params: fhm.ControllerParams, model: PossessionModel, story: StoryTensors, hard: bool
        ) -> Float[Array, "n_people"]:
            scores = path(params, model, story, hard)
            if scores.shape[-1] != model.person_codes.shape[0]:
                message = "the every-person readout needs a score for every person in the codebook"
                raise ValueError(message)
            return scores

        return every_person_scores, lambda story: story.people[story.answer_index]
    scoring = scores_fn if scores_fn is not None else story_people_scores
    return scoring, lambda story: story.answer_index


def train_possession_controller(
    pools: tasks.possession.ConceptPools,
    model: PossessionModel,
    seed: int,
    n_steps: int = TRAIN_STEPS,
    learning_rate: float = LEARNING_RATE,
    scores_fn: PossessionScores | None = None,
    on_check: Callable[[int, fhm.ControllerParams], bool | None] | None = None,
    check_every: int = 250,
    every_person: bool = False,
) -> tuple[fhm.ControllerParams, list[float]]:
    """Train the controller by answer cross-entropy over the scores of the story's people.

    One training story per step, soft selection, and no option labels
    anywhere. With ``every_person``, the cross-entropy is over the scores at
    every person in the codebook (:func:`person_scores`) in place of the
    story's people.

    Args:
        pools: the concept universe.
        model: the possession model (codebooks and store capacities).
        seed: the seed for both the controller init and the story stream.
        n_steps: the number of optimizer steps.
        learning_rate: the optimizer's learning rate.
        scores_fn: the scoring path; :func:`story_people_scores` by default,
            an ablated variant when one is swapped in.
        on_check: called every ``check_every`` steps with the step and the
            current parameters, for validation; returning True stops training
            after that step (the budget rule).
        check_every: steps between checks.
        every_person: score every person in the codebook, not only the story's people.

    Returns:
        The trained parameters and the per-step loss history.
    """
    n_bins = model.person_codes.shape[-1]
    params = fhm.init_controller(n_options=2, n_bins=n_bins, seed=seed)
    optimizer = optax.adam(learning_rate)
    opt_state: OptimizerState = optimizer.init(params)

    scoring, target_of = _scoring_and_target(scores_fn, every_person)

    def loss_fn(p: fhm.ControllerParams, story: StoryTensors) -> Float[Array, ""]:
        scores = scoring(p, model, story, False)
        return -jax.nn.log_softmax(scores)[target_of(story)]

    def step(
        p: fhm.ControllerParams, state: OptimizerState, story: StoryTensors
    ) -> tuple[fhm.ControllerParams, OptimizerState, Float[Array, ""]]:
        loss, grads = jax.value_and_grad(loss_fn)(p, story)  # pyright: ignore[reportUnknownMemberType]
        updates, new_state = optimizer.update(grads, state, p)
        new_params = cast("fhm.ControllerParams", optax.apply_updates(p, updates))
        return new_params, new_state, loss

    compiled_step = jax.jit(step)  # pyright: ignore[reportUnknownMemberType]

    stream = tasks.possession.train_story_stream(pools, seed)
    losses: list[float] = []
    for index in range(1, n_steps + 1):
        arrays = tasks.possession.event_view(next(stream), TRAIN_EVENT_BUDGET)
        # A compiled callable reports its result as untyped. The step's own
        # signature is restored here so the loop's state stays typed
        result = cast(
            "tuple[fhm.ControllerParams, OptimizerState, Float[Array, '']]",
            compiled_step(params, opt_state, story_tensors(arrays)),
        )
        params, opt_state, loss = result
        losses.append(float(loss))
        if on_check is not None and index % check_every == 0 and on_check(index, params):
            break
    return params, losses


def build_content_store(model: PossessionModel, pools: tasks.possession.ConceptPools) -> Array:
    """Store every concept's name in a content store, indexed by concept id.

    The concept codebook answers with a concept id. This store turns that
    id back into text, so the model can produce an answer string
    with no list of candidate spellings. People take the leading concept
    ids, matching the concept codebook's layout.

    Args:
        model: the possession model (codebooks and store capacities).
        pools: the concept universe naming each row.

    Returns:
        The content store over every concept.
    """
    names = list(pools.people) + list(pools.items)
    words = fhm.device_array(
        np.stack([tasks.possession.encode_word(name, tasks.possession.WORD_SPAN) for name in names])
    )
    return store_words(
        model.subject_codes,
        words,
        model.char_codes,
        model.position_codes,
        model.content_capacity,
    )


def unrestricted_scores(
    params: fhm.ControllerParams, model: PossessionModel, story: StoryTensors
) -> Float[Array, "n_concepts"]:
    """Score one story's answer against every concept name, with nobody ruled out.

    The readout that supplies the unrestricted metric. Item names are
    ranked alongside people even though only people are ever written, so
    the returned vector spans the whole concept universe and the answer
    must beat every distractor rather than three alternatives.

    Args:
        params: the controller parameters.
        model: the possession model (codebooks and store capacities).
        story: the story tensors.

    Returns:
        Cosine scores over every concept, shape ``[n_concepts]``.
    """
    signatures = fhm.word_signature(model.char_codes, model.position_codes, story.verbs)
    return track_story(
        params,
        signatures,
        story.items,
        story.persons,
        story.mask,
        story.query_item,
        model.item_subject_codes,
        model.relation,
        model.concept_codes,
        model.capacity,
        PRESENCE_FLOOR,
        hard=True,
    )


def evaluate_cell_unrestricted(
    params: fhm.ControllerParams,
    model: PossessionModel,
    cell: tasks.possession.EvalCell,
    pools: tasks.possession.ConceptPools,
    budget: int | None = None,
    stories: list[tasks.possession.PossessionStory] | None = None,
) -> float:
    """Unrestricted exact-match accuracy over one cell, batched.

    The query's scores range over every concept name, the winner's name is
    spelled from the content store, and the spelled string must equal the
    true holder's name. A test pins the result equal to the same readout
    computed one story at a time.

    Args:
        params: the controller parameters.
        model: the possession model (codebooks and store capacities).
        cell: the grid cell to evaluate.
        pools: the concept universe.
        budget: the padded event budget, defaulting to the cell's own.
        stories: explicit stories to evaluate; the cell's held-out stories
            by default, the train-concept twin's when supplied.

    Returns:
        The exact-string-match accuracy.
    """
    stories = stories if stories is not None else tasks.possession.eval_stories(cell, pools)
    budget = budget or tasks.possession.max_events_for(cell.depth, cell.n_distract)
    views = [tasks.possession.event_view(story, budget) for story in stories]
    batch = StoryTensors(
        verbs=fhm.device_array(np.stack([v.verbs for v in views])),
        persons=fhm.device_array(np.stack([v.persons for v in views])),
        items=fhm.device_array(np.stack([v.items for v in views])),
        mask=fhm.device_array(np.stack([v.mask for v in views])),
        query_item=fhm.device_array(np.stack([v.query_item for v in views])),
        people=fhm.device_array(np.stack([v.people for v in views])),
        answer_index=fhm.device_array(np.stack([v.answer_index for v in views])),
    )

    def _winner(story: StoryTensors) -> Int[Array, ""]:
        return unrestricted_scores(params, model, story).argmax()

    winners = jax.vmap(_winner)(batch)  # pyright: ignore[reportUnknownMemberType]
    content_store = build_content_store(model, pools)

    def spell(concept: Int[Array, ""]) -> Int[Array, "span"]:
        return read_word(
            content_store,
            concept.astype(jnp.int32),
            model.subject_codes,
            model.char_codes,
            model.position_codes,
            model.content_capacity,
        )

    spelled = np.asarray(jax.vmap(spell)(winners))
    hits = 0
    for index, story in enumerate(stories):
        chars = spelled[index]
        answer = bytes(chars[chars > 0].astype(np.uint8)).decode("ascii")
        hits += int(answer == pools.people[story.answer_person])
    return hits / len(stories)


def evaluate_possession_stories(
    params: fhm.ControllerParams,
    model: PossessionModel,
    stories: list[tasks.possession.PossessionStory],
    budget: int,
    scores_fn: PossessionScores | None = None,
    *,
    every_person: bool = False,
) -> float:
    """Restricted-readout accuracy over explicit possession stories.

    An explicit budget lets a whole grid share one padded shape and one
    compilation. With
    ``every_person``, the answer is chosen among every person in the codebook
    (:func:`person_scores`) in place of the story's people.

    Args:
        params: the controller parameters.
        model: the possession model (codebooks and store capacities).
        stories: the stories to answer.
        budget: the padded event budget.
        scores_fn: the scoring path; :func:`story_people_scores` by default,
            an ablated variant when one is swapped in.
        every_person: score every person in the codebook, not only the story's people.

    Returns:
        The fraction of stories answered exactly.
    """
    views = [tasks.possession.event_view(story, budget) for story in stories]
    batch = StoryTensors(
        verbs=fhm.device_array(np.stack([v.verbs for v in views])),
        persons=fhm.device_array(np.stack([v.persons for v in views])),
        items=fhm.device_array(np.stack([v.items for v in views])),
        mask=fhm.device_array(np.stack([v.mask for v in views])),
        query_item=fhm.device_array(np.stack([v.query_item for v in views])),
        people=fhm.device_array(np.stack([v.people for v in views])),
        answer_index=fhm.device_array(np.stack([v.answer_index for v in views])),
    )

    scoring, target_of = _scoring_and_target(scores_fn, every_person)

    def one_story(story: StoryTensors) -> Bool[Array, ""]:
        return scoring(params, model, story, True).argmax() == target_of(story)

    return float(jax.vmap(one_story)(batch).mean())


# --- A dictionary in the store's place, and REINFORCE through it (Section 3.4) ---
#
# Both keep FHM's controller, its input (the verb's signature), its training
# stories, and its readouts. The dictionary executes the controller's
# write-or-skip decisions exactly, with no gradient.


def gate_decisions(
    params: fhm.ControllerParams, model: PossessionModel, verbs: Int[Array, "... span"]
) -> Float[Array, "..."]:
    """The controller's hard write decisions, 1 to write and 0 to skip, per event."""
    signatures = fhm.word_signature(model.char_codes, model.position_codes, verbs)
    return fhm.select_option(params, signatures, hard=True)[..., WRITE_OPTION]


def dictionary_answer(story: tasks.possession.PossessionStory, writes: list[bool]) -> int | None:
    """Execute write decisions on a dictionary from item to holder and read the query.

    An event the decisions mark as a write sets its item's holder to its person;
    any other event changes nothing. The answer is the queried item's holder, or
    None when nothing was ever written for it.

    Args:
        story: the story whose events are executed.
        writes: one decision per event, in order.

    Returns:
        The holder's person index, or None.
    """
    holder: dict[int, int] = {}
    for event, write in zip(story.events, writes, strict=True):
        if write:
            holder[event.item] = event.person
    return holder.get(story.query_item)


def evaluate_dictionary(
    params: fhm.ControllerParams,
    model: PossessionModel,
    stories: list[tasks.possession.PossessionStory],
    budget: int,
) -> float:
    """Accuracy of the controller's hard decisions executed on a dictionary.

    Args:
        params: the controller parameters.
        model: the possession model, for the signatures' codebooks.
        stories: the stories to answer.
        budget: the padded event budget.

    Returns:
        The fraction of stories whose dictionary answer is the holder.
    """
    verbs = np.stack([tasks.possession.event_view(story, budget).verbs for story in stories])
    decisions: npt.NDArray[np.bool_] = (
        np.asarray(gate_decisions(params, model, fhm.device_array(verbs))) > 0.5
    )
    hits = sum(
        dictionary_answer(story, list(row[: len(story.events)])) == story.answer_person
        for story, row in zip(stories, decisions, strict=True)
    )
    return hits / len(stories)


# The REINFORCE baseline's weight on the newest reward, gamma in Williams's
# eq. (10): rbar(t) = gamma * r(t - 1) + (1 - gamma) * rbar(t - 1).
REINFORCE_BASELINE_RATE = 0.01


def train_reinforce_controller(
    pools: tasks.possession.ConceptPools,
    model: PossessionModel,
    seed: int,
    n_steps: int,
    learning_rate: float,
    on_check: Callable[[int, fhm.ControllerParams], bool | None] | None = None,
    check_every: int = 250,
) -> fhm.ControllerParams:
    """Train the gate by episodic REINFORCE through a dictionary (Section 3.4).

    Williams (1992), Section 5, eq. (11): each story is an episode. Every
    event's decision is sampled from the controller's probability of writing,
    a dictionary executes the sampled decisions, and the reward is 1 when the
    read names the holder and 0 otherwise, an unwritten item included. The
    update is (r - rbar) times the sum over the story's events of each
    decision's eligibility, d log pi(a_t) / dw, with the reinforcement
    baseline rbar the exponential average of eq. (10), updated after each
    step so it never uses the current reward. The step goes through Adam, as
    FHM's controller's does.

    Args:
        pools: the concept universe.
        model: the possession model, for the signatures' codebooks.
        seed: the seed for the initialization, the stories, and the samples.
        n_steps: the number of stories, one per step.
        learning_rate: Adam's learning rate.
        on_check: called every ``check_every`` steps with the step and the
            current parameters, for validation; returning True stops training
            after that step (the budget rule).
        check_every: steps between checks.

    Returns:
        The trained parameters.
    """
    n_bins = model.person_codes.shape[-1]
    params = fhm.init_controller(n_options=2, n_bins=n_bins, seed=seed)
    optimizer = optax.adam(learning_rate)
    opt_state: OptimizerState = optimizer.init(params)

    def write_probability(
        p: fhm.ControllerParams, verbs: Int[Array, "n_events span"]
    ) -> Float[Array, "n_events"]:
        signatures = fhm.word_signature(model.char_codes, model.position_codes, verbs)
        return fhm.select_option(p, signatures, hard=False)[..., WRITE_OPTION]

    def surrogate(
        p: fhm.ControllerParams,
        verbs: Int[Array, "n_events span"],
        writes: Float[Array, "n_events"],
        mask: Float[Array, "n_events"],
        advantage: Float[Array, ""],
    ) -> Float[Array, ""]:
        probability = write_probability(p, verbs)
        log_pi = writes * jnp.log(probability) + (1.0 - writes) * jnp.log1p(-probability)
        return -advantage * jnp.sum(mask * log_pi)

    def step(
        p: fhm.ControllerParams,
        state: OptimizerState,
        verbs: Int[Array, "n_events span"],
        writes: Float[Array, "n_events"],
        mask: Float[Array, "n_events"],
        advantage: Float[Array, ""],
    ) -> tuple[fhm.ControllerParams, OptimizerState]:
        grads = cast(
            "fhm.ControllerParams",
            jax.grad(surrogate)(p, verbs, writes, mask, advantage),  # pyright: ignore[reportUnknownMemberType]
        )
        updates, new_state = optimizer.update(grads, state, p)
        return cast("fhm.ControllerParams", optax.apply_updates(p, updates)), new_state

    compiled_probability = jax.jit(write_probability)  # pyright: ignore[reportUnknownMemberType]
    compiled_step = jax.jit(step)  # pyright: ignore[reportUnknownMemberType]
    stream = tasks.possession.train_story_stream(pools, seed)
    sampler = np.random.default_rng(seed)
    baseline = 0.0
    for index in range(1, n_steps + 1):
        story = next(stream)
        arrays = tasks.possession.event_view(story, TRAIN_EVENT_BUDGET)
        verb_tokens = fhm.device_array(arrays.verbs)
        probability: npt.NDArray[np.float32] = np.asarray(
            cast("Float[Array, 'n_events']", compiled_probability(params, verb_tokens))
        )
        writes: npt.NDArray[np.bool_] = sampler.random(probability.shape) < probability
        writes[len(story.events) :] = False
        reward = float(
            dictionary_answer(story, list(writes[: len(story.events)])) == story.answer_person
        )
        params, opt_state = cast(
            "tuple[fhm.ControllerParams, OptimizerState]",
            compiled_step(
                params,
                opt_state,
                verb_tokens,
                fhm.device_array(writes.astype(np.float32)),
                fhm.device_array(arrays.mask),
                fhm.device_array(np.asarray(reward - baseline, dtype=np.float32)),
            ),
        )
        baseline = REINFORCE_BASELINE_RATE * reward + (1.0 - REINFORCE_BASELINE_RATE) * baseline
        if on_check is not None and index % check_every == 0 and on_check(index, params):
            break
    return params
