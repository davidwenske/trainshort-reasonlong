"""CLUTRR's two projections, the count and the label (Sections 2.4 and 3.2).

The count scan carries a count along a story's facts. Each relation adds an
integer, its offset, and the offset controller learns which. The relation scan
carries a label. The product controller chooses, among the twenty labels, the
product of the label a subject holds and a fact's relation. Both controllers
train by the answer's cross-entropy through their scans, with no path given.
A dictionary executes each trained controller's decisions exactly, and
REINFORCE trains the offset controller through that dictionary (Section 3.4).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Complex, Float, Int

import fhm
import tasks.clutrr
from train_eval import N_BINS, PRESENCE_FLOOR, OptimizerState

if TYPE_CHECKING:
    from collections.abc import Callable

# --- The count: shared pieces ---

# The pass budget, one pass per fact of the longest path the task asks.
# A pass visits every fact once and always carries a code at
# least one concept further, so the last pass reaches the path's end.
CLUTRR_PASSES = 10

# The sharpness: each read's cosines and the answer's cosines are multiplied by it
# before the softmax, which concentrates the weight on the nearest code (Appendix B.2).
SHARPNESS = 8.0

# The training recipe, one story per optimizer step, answer loss only.
CLUTRR_LEARNING_RATE = 3e-3


class ClutrrModel(NamedTuple):
    """The net-generation model's subject codes, codes, and store capacity."""

    subject_codes: Complex[Array, "n_concepts nb"]
    relation_codes: Complex[Array, "n_relations nb"]
    total_codes: Complex[Array, "n_totals nb"]
    offset_codes: Complex[Array, "n_offsets nb"]
    capacity: int


class ClutrrTensors(NamedTuple):
    """One CLUTRR story's event view as device arrays."""

    subjects: Int[Array, "max_facts"]
    relations: Int[Array, "max_facts"]
    values: Int[Array, "max_facts"]
    fact_mask: Float[Array, "max_facts"]
    question_subject: Int[Array, ""]
    question_value: Int[Array, ""]


def clutrr_tensors(arrays: tasks.clutrr.ClutrrArrays) -> ClutrrTensors:
    """Move one CLUTRR story's event view onto the device."""
    return ClutrrTensors(
        subjects=fhm.device_array(arrays.subjects),
        relations=fhm.device_array(arrays.relations),
        values=fhm.device_array(arrays.values),
        fact_mask=fhm.device_array(arrays.fact_mask),
        question_subject=fhm.device_array(arrays.question_subject),
        question_value=fhm.device_array(arrays.question_value),
    )


def dictionary_total(
    offsets: "np.ndarray[tuple[int], np.dtype[np.int64]]", story: tasks.clutrr.ClutrrStory
) -> int | None:
    """The total at the question's value, carried on exact integers by a dictionary (Section 3.4).

    The count scan's procedure with the store replaced by a dictionary from
    concept to integer total. The question's subject holds 0, and ten passes visit
    the facts in stream order. A fact writes its subject's total plus its
    relation's offset into its value when the subject holds a total and the
    value doesn't. There is no snapping and no codebook range.

    Args:
        offsets: each relation's integer offset, from :func:`count_scan_offsets`.
        story: the story to answer.

    Returns:
        The total at the question's value, or None if the scan never reaches it.
    """
    totals = {story.question_subject: 0}
    for _ in range(CLUTRR_PASSES):
        for subject, relation, target in zip(
            story.subjects, story.relations, story.values, strict=True
        ):
            if subject in totals and target not in totals:
                totals[target] = totals[subject] + int(offsets[relation])
    return totals.get(story.question_value)


def path_relations(story: tasks.clutrr.ClutrrStory) -> tuple[int, ...]:
    """The relations on the path from the question's subject to its value.

    Replays the count scan without codes or parameters. Passes over the facts
    in stream order record which fact first writes each concept's total, and
    following those facts back from the question's value gives the relation indices
    on the path. No offset value is used. Neither training nor evaluation is
    given this path; :func:`label_sequences` uses it to group the test stories.

    Args:
        story: the story to replay.

    Returns:
        The relation indices along the creation chain, start to end.
    """
    creator: dict[int, int] = {}
    known = {story.question_subject}
    for _ in range(CLUTRR_PASSES):
        changed = False
        for fact, (subject, target) in enumerate(zip(story.subjects, story.values, strict=True)):
            if subject in known and target not in known:
                known.add(target)
                creator[target] = fact
                changed = True
        if not changed:
            break
    sequence: list[int] = []
    node = story.question_value
    while node != story.question_subject:
        fact = creator[node]
        sequence.append(story.relations[fact])
        node = story.subjects[fact]
    return tuple(reversed(sequence))


# The REINFORCE baseline's weight on the newest reward, gamma in Williams's
# eq. (10), as on possession.
REINFORCE_BASELINE_RATE = 0.01


# --- The count scan (Section 2.4, Appendix B.2) ---
#
# The offset controller trains through the count scan, the scan the test runs,
# with no path given. A fact's result is filed when its subject holds a total and its value
# does not. That rule never reads an offset, so which facts write is computed
# exactly, once per story (:func:`filing_order`). In training, each write
# carries the subject's soft read: a softmax of the read's cosines against the
# totals at :data:`SHARPNESS` mixes the exact total codes, rescaled
# by ``fhm.unit_magnitude``, so no read carries crosstalk forward. The soft read
# is bound with the controller's soft offset mixture, rescaled the same way. At
# test, every read is snapped and every gate is a presence read. The answer is
# read against every total the codebook holds, not the count's five values.

# The offset options, -9 to +9.
CLUTRR_OFFSET_SPAN = 9

# The totals codebook's bound: a test story has at most
# ``tasks.clutrr.CLUTRR_MAX_FACTS`` facts on its path, each adding at most the
# offset span, so every reachable total is a code and no snap clips.
CLUTRR_TOTAL_SPAN = CLUTRR_OFFSET_SPAN * tasks.clutrr.CLUTRR_MAX_FACTS

# The training budget: 5,000 steps at the constant rate of 3e-3.
CLUTRR_SCAN_STEPS = 5000


def build_count_scan_model(
    seed: int,
    n_relations: int,
    offset_span: int = CLUTRR_OFFSET_SPAN,
    total_span: int = CLUTRR_TOTAL_SPAN,
    n_bins: int = N_BINS,
) -> ClutrrModel:
    """Draw the count scan's codes: subject codes, relation codes, totals, and offsets.

    One step code is drawn. The totals and the offset options are its integer
    powers, from minus to plus their spans.

    Args:
        seed: the base seed; each codebook draws from its own offset of it.
        n_relations: the closed relation vocabulary's size.
        offset_span: the offsets run from minus to plus this.
        total_span: the totals run from minus to plus this.
        n_bins: the number of frequency bins.

    Returns:
        The model.
    """
    capacity = fhm.presence_capacity(n_bins=n_bins, floor=PRESENCE_FLOOR)
    step = fhm.random_unitary_codes(1, n_bins, seed + 20)[0]
    total_exponents = jnp.arange(-total_span, total_span + 1)  # pyright: ignore[reportUnknownMemberType]
    offset_exponents = jnp.arange(-offset_span, offset_span + 1)  # pyright: ignore[reportUnknownMemberType]
    return ClutrrModel(
        subject_codes=fhm.random_unitary_codes(tasks.clutrr.CLUTRR_MAX_CONCEPTS, n_bins, seed + 21),
        relation_codes=fhm.random_unitary_codes(n_relations, n_bins, seed + 22),
        total_codes=fhm.power_codes(step, total_exponents),
        offset_codes=fhm.power_codes(step, offset_exponents),
        capacity=capacity,
    )


def total_span_of(model: ClutrrModel) -> int:
    """The totals codebook's bound, from its size."""
    return (model.total_codes.shape[0] - 1) // 2


def offset_span_of(model: ClutrrModel) -> int:
    """The offset options' bound, from their number."""
    return (model.offset_codes.shape[0] - 1) // 2


def count_scan_answer(
    params: fhm.ControllerParams,
    model: ClutrrModel,
    story: ClutrrTensors,
    readout_codes: Complex[Array, "n_out nb"],
    n_passes: int,
) -> Int[Array, ""]:
    """The count scan at test, with hard offsets and every read snapped.

    The question's subject is written at a total of zero, ``n_passes`` passes visit the
    facts in stream order, and a fact whose subject's read clears the presence
    floor snaps that read, rotates it by the controller's hard offset, and
    writes it into its value unless the value already holds a total. The
    read at the question's value is snapped to ``readout_codes``.

    Args:
        params: the offset controller's parameters.
        model: the net-generation model.
        story: the story tensors.
        readout_codes: the codes the answer is snapped to.
        n_passes: the number of passes. Static.

    Returns:
        The index of the best readout code.
    """
    capacity = model.capacity
    n_bundles = -(-tasks.clutrr.CLUTRR_MAX_CONCEPTS // capacity)
    n_bins = model.subject_codes.shape[-1]
    zero = total_span_of(model)
    weights = fhm.select_option(params, model.relation_codes[story.relations], hard=True)
    rotations = weights.astype(jnp.complex64) @ model.offset_codes

    state = jnp.zeros((n_bundles, n_bins), dtype=jnp.complex64)  # pyright: ignore[reportUnknownMemberType]
    origin = fhm.bind(model.subject_codes[story.question_subject], model.total_codes[zero])
    state = state.at[story.question_subject // capacity].add(origin)  # pyright: ignore[reportUnknownMemberType]

    def apply_fact(
        carried: Complex[Array, "n_bundles nb"], fact: Int[Array, ""]
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        subject = story.subjects[fact]
        target = story.values[fact]
        source_read = fhm.unbind(carried[subject // capacity], model.subject_codes[subject])
        source_scores = fhm.cosine_scores(source_read[None], model.total_codes)[0]
        source_present = (source_scores.max() > PRESENCE_FLOOR).astype(jnp.float32)
        snapped = model.total_codes[source_scores.argmax()]
        target_read = fhm.unbind(carried[target // capacity], model.subject_codes[target])
        target_scores = fhm.cosine_scores(target_read[None], model.total_codes)[0]
        target_present = (target_scores.max() > PRESENCE_FLOOR).astype(jnp.float32)
        gate = story.fact_mask[fact] * source_present * (1.0 - target_present)
        written = fhm.bind(model.subject_codes[target], snapped * rotations[fact])
        return carried.at[target // capacity].add(gate * written), None  # pyright: ignore[reportUnknownMemberType]

    schedule = jnp.tile(jnp.arange(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=jnp.int32), n_passes)  # pyright: ignore[reportUnknownMemberType]
    state, _ = jax.lax.scan(apply_fact, state, schedule)  # pyright: ignore[reportUnknownMemberType]

    answer_read = fhm.unbind(
        state[story.question_value // capacity], model.subject_codes[story.question_value]
    )
    scores = fhm.cosine_scores(answer_read[None], readout_codes)[0]
    return scores.argmax().astype(jnp.int32)


def filing_order(story: tasks.clutrr.ClutrrStory) -> tuple[int, ...]:
    """Every fact whose result the scan files, in filing order.

    Passes visit the facts in stream order, and a fact's result is filed when its subject holds a
    total and its value does not. The rule never reads an offset, so the facts that write at test
    write here. Each pass carries a code at least one concept further or changes nothing, so a story
    needs at most as many passes as it has facts; the loop stops at the first pass that changes
    nothing. Nothing is traced back from the question's value: every filed fact is kept.

    Args:
        story: the story.

    Returns:
        The filed facts' indices, in filing order.
    """
    known = {story.question_subject}
    filed: list[int] = []
    for _ in range(len(story.subjects)):
        changed = False
        for fact, (subject, target) in enumerate(zip(story.subjects, story.values, strict=True)):
            if subject in known and target not in known:
                known.add(target)
                filed.append(fact)
                changed = True
        if not changed:
            break
    return tuple(filed)


def soft_count_scan_scores(
    weights: Float[Array, "max_facts n_offsets"],
    model: ClutrrModel,
    story: ClutrrTensors,
    filed: Int[Array, "max_facts"],
    filed_mask: Float[Array, "max_facts"],
) -> Float[Array, "n_totals"]:
    """The count scan in training: the cosines at the question's value against every total.

    The question's subject is written at a total of zero. Each filed fact, in filing
    order, reads its subject softly: a softmax of the read's cosines against the
    totals at :data:`SHARPNESS` mixes the total codes, rescaled by
    ``fhm.unit_magnitude``. It binds that with its relation's offset mixture
    (rescaled the same way) and writes the result under its value's subject code. No
    gate is read: the facts that write are the filed ones.

    Args:
        weights: each fact's weights over the offsets.
        model: the net-generation model.
        story: the story tensors.
        filed: the filed facts in filing order, zero-padded.
        filed_mask: one for a filed fact, zero for padding.

    Returns:
        The cosine scores at the question's value against every total.
    """
    capacity = model.capacity
    n_bundles = -(-tasks.clutrr.CLUTRR_MAX_CONCEPTS // capacity)
    n_bins = model.subject_codes.shape[-1]
    zero = total_span_of(model)
    rotations = fhm.unit_magnitude(weights.astype(jnp.complex64) @ model.offset_codes)

    state = jnp.zeros((n_bundles, n_bins), dtype=jnp.complex64)  # pyright: ignore[reportUnknownMemberType]
    origin = fhm.bind(model.subject_codes[story.question_subject], model.total_codes[zero])
    state = state.at[story.question_subject // capacity].add(origin)  # pyright: ignore[reportUnknownMemberType]

    def apply_fact(
        carried: Complex[Array, "n_bundles nb"], step: tuple[Int[Array, ""], Float[Array, ""]]
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        fact, live = step
        subject = story.subjects[fact]
        target = story.values[fact]
        read = fhm.unbind(carried[subject // capacity], model.subject_codes[subject])
        read_weights = jax.nn.softmax(
            SHARPNESS * fhm.cosine_scores(read[None], model.total_codes)[0]
        )
        soft_total = fhm.unit_magnitude(read_weights.astype(jnp.complex64) @ model.total_codes)
        value = soft_total * rotations[fact]
        written = fhm.bind(model.subject_codes[target], value)
        return carried.at[target // capacity].add(live * written), None  # pyright: ignore[reportUnknownMemberType]

    state, _ = jax.lax.scan(apply_fact, state, (filed, filed_mask))  # pyright: ignore[reportUnknownMemberType]
    answer_read = fhm.unbind(
        state[story.question_value // capacity], model.subject_codes[story.question_value]
    )
    return fhm.cosine_scores(answer_read[None], model.total_codes)[0]


def _filed_arrays(
    story: tasks.clutrr.ClutrrStory,
) -> tuple[
    "np.ndarray[tuple[int], np.dtype[np.int32]]", "np.ndarray[tuple[int], np.dtype[np.float32]]"
]:
    filed = filing_order(story)
    padded = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.int32)
    mask = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.float32)
    padded[: len(filed)] = filed
    mask[: len(filed)] = 1.0
    return padded, mask


def _stack_tensors(stories: list[tasks.clutrr.ClutrrStory]) -> ClutrrTensors:
    views = [tasks.clutrr.clutrr_event_view(story) for story in stories]
    return ClutrrTensors(
        subjects=fhm.device_array(np.stack([v.subjects for v in views])),
        relations=fhm.device_array(np.stack([v.relations for v in views])),
        values=fhm.device_array(np.stack([v.values for v in views])),
        fact_mask=fhm.device_array(np.stack([v.fact_mask for v in views])),
        question_subject=fhm.device_array(np.stack([v.question_subject for v in views])),
        question_value=fhm.device_array(np.stack([v.question_value for v in views])),
    )


def evaluate_count_scan_by_length(
    params: fhm.ControllerParams, model: ClutrrModel, stories: list[tasks.clutrr.ClutrrStory]
) -> dict[int, float]:
    """Exact-answer accuracy of the count scan at test, per story length.

    The answer is read against every total the codebook holds. A story's passes
    are ``tasks.clutrr.CLUTRR_MAX_FACTS``: a story needs at most as many passes
    as it has facts (:func:`filing_order`), and a pass past the last change
    writes nothing, so this is the scan run to the point where nothing changes.

    Args:
        params: the offset controller's parameters.
        model: the net-generation model.
        stories: the stories to answer.

    Returns:
        Accuracy per story length.
    """
    batch = _stack_tensors(stories)

    def one_story(story: ClutrrTensors) -> Int[Array, ""]:
        return count_scan_answer(
            params, model, story, model.total_codes, tasks.clutrr.CLUTRR_MAX_FACTS
        )

    predicted = np.asarray(jax.vmap(one_story)(batch)) - total_span_of(model)
    totals: dict[int, list[int]] = {}
    for index, story in enumerate(stories):
        hit, seen = totals.setdefault(story.length, [0, 0])
        totals[story.length] = [hit + int(predicted[index] == story.answer_count), seen + 1]
    return {length: hit / seen for length, (hit, seen) in sorted(totals.items())}


def count_scan_offsets(
    params: fhm.ControllerParams, model: ClutrrModel
) -> "np.ndarray[tuple[int], np.dtype[np.int64]]":
    """Each relation's integer offset under the controller's hard selection."""
    weights = fhm.select_option(params, model.relation_codes, hard=True)
    return np.asarray(weights.argmax(axis=-1)) - offset_span_of(model)


def evaluate_count_scan_dictionary_by_length(
    params: fhm.ControllerParams, model: ClutrrModel, stories: list[tasks.clutrr.ClutrrStory]
) -> dict[int, float]:
    """The controller's hard offsets executed by :func:`dictionary_total`, per story length."""
    offsets = count_scan_offsets(params, model)
    totals: dict[int, list[int]] = {}
    for story in stories:
        hit, seen = totals.setdefault(story.length, [0, 0])
        correct = dictionary_total(offsets, story) == story.answer_count
        totals[story.length] = [hit + int(correct), seen + 1]
    return {length: hit / seen for length, (hit, seen) in sorted(totals.items())}


def train_count_scan_controller(
    data: tasks.clutrr.ClutrrData,
    model: ClutrrModel,
    seed: int,
    n_steps: int = CLUTRR_SCAN_STEPS,
    learning_rate: float = CLUTRR_LEARNING_RATE,
    on_check: Callable[[int, fhm.ControllerParams], bool | None] | None = None,
    check_every: int = 250,
) -> tuple[fhm.ControllerParams, list[float]]:
    """Train the offset controller through the count scan, by answer cross-entropy.

    One training story per step, in an order shuffled by the seed, with Adam at
    a constant rate. The gradient path is the count scan run softly
    (:func:`soft_count_scan_scores`). The loss is the answer total's
    cross-entropy at :data:`SHARPNESS`, against every total.

    Args:
        data: the loaded benchmark.
        model: the net-generation model.
        seed: the seed for the controller's init and the story order.
        n_steps: the number of optimizer steps.
        learning_rate: Adam's learning rate, held constant.
        on_check: called every ``check_every`` steps with the step and the
            current parameters, for validation; returning True stops training
            after that step (the budget rule).
        check_every: steps between checks.

    Returns:
        The trained parameters and the per-step loss history.
    """
    n_bins = model.relation_codes.shape[-1]
    n_offsets = model.offset_codes.shape[0]
    zero = total_span_of(model)
    params = fhm.init_controller(n_options=n_offsets, n_bins=n_bins, seed=seed)
    optimizer = optax.adam(learning_rate)
    opt_state: OptimizerState = optimizer.init(params)

    def loss_fn(
        p: fhm.ControllerParams,
        story: ClutrrTensors,
        filed: Int[Array, "max_facts"],
        filed_mask: Float[Array, "max_facts"],
        answer_index: Int[Array, ""],
    ) -> Float[Array, ""]:
        weights = fhm.select_option(p, model.relation_codes[story.relations], hard=False)
        scores = SHARPNESS * soft_count_scan_scores(weights, model, story, filed, filed_mask)
        return -jax.nn.log_softmax(scores)[answer_index]

    def step(
        p: fhm.ControllerParams,
        state: OptimizerState,
        story: ClutrrTensors,
        filed: Int[Array, "max_facts"],
        filed_mask: Float[Array, "max_facts"],
        answer_index: Int[Array, ""],
    ) -> tuple[fhm.ControllerParams, OptimizerState, Float[Array, ""]]:
        loss, grads = jax.value_and_grad(loss_fn)(  # pyright: ignore[reportUnknownMemberType]
            p, story, filed, filed_mask, answer_index
        )
        updates, new_state = optimizer.update(grads, state, p)
        new_params = cast("fhm.ControllerParams", optax.apply_updates(p, updates))
        return new_params, new_state, loss

    compiled_step = jax.jit(step)  # pyright: ignore[reportUnknownMemberType]
    order = random.Random(seed)
    losses: list[float] = []
    stories = list(data.train)
    cursor = len(stories)
    for index in range(1, n_steps + 1):
        if cursor >= len(stories):
            order.shuffle(stories)
            cursor = 0
        story = stories[cursor]
        cursor += 1
        filed, filed_mask = _filed_arrays(story)
        result = cast(
            "tuple[fhm.ControllerParams, OptimizerState, Float[Array, '']]",
            compiled_step(
                params,
                opt_state,
                clutrr_tensors(tasks.clutrr.clutrr_event_view(story)),
                fhm.device_array(filed),
                fhm.device_array(filed_mask),
                fhm.device_array(np.asarray(story.answer_count + zero, dtype=np.int32)),
            ),
        )
        params, opt_state, loss = result
        losses.append(float(loss))
        if on_check is not None and index % check_every == 0 and on_check(index, params):
            break
    return params, losses


# --- The label: shared pieces ---

# The label vocabulary size. Relations are a subset of the labels, so both
# share one value code space.
CLUTRR_N_LABELS = len(tasks.clutrr.CLUTRR_LABELS)


def label_sequences(
    data: tasks.clutrr.ClutrrData,
) -> tuple[dict[tuple[int, ...], set[int]], set[tuple[int, ...]], list[int]]:
    """The answers evidenced per label sequence, the ambiguous sequences, and the relation map.

    Each training and test story's path is mapped to its label
    sequence, and the story's answer joins that sequence's set. A sequence
    is ambiguous when its set holds more than one answer. The labels erase
    context (which side of a marriage a path crossed) that the underlying
    family graph distinguishes.

    Returns:
        The answers evidenced per label sequence, the set of ambiguous
        sequences, and the map from relation index to label index.
    """
    label_of_relation = [tasks.clutrr.CLUTRR_LABELS.index(name) for name in data.relations]
    answers: dict[tuple[int, ...], set[int]] = {}
    for story in data.train + data.test:
        sequence = tuple(label_of_relation[r] for r in path_relations(story))
        answers.setdefault(sequence, set()).add(story.answer_label)
    ambiguous = {s for s, a in answers.items() if len(a) > 1}
    return answers, ambiguous, label_of_relation


# --- REINFORCE through a dictionary, on the count (Section 3.4, Appendix C.3) ---
#
# The conditions are the count scan's: offsets -9 to +9 and no path given. Every
# fact :func:`filing_order` lists samples its own offset, the dictionary
# carries the samples over the filed facts, and the reward is whether the
# total at the question's value is the answer. The eligibility sums over every filed fact,
# on the path or not, since nothing tells the learner which facts matter.


def reinforce_filed_total(
    story: tasks.clutrr.ClutrrStory,
    filed: tuple[int, ...],
    offsets: "np.ndarray[tuple[int], np.dtype[np.int64]]",
) -> int | None:
    """The total at the question's value when each filed fact adds its own sampled offset."""
    totals = {story.question_subject: 0}
    for position, fact in enumerate(filed):
        totals[story.values[fact]] = totals[story.subjects[fact]] + int(offsets[position])
    return totals.get(story.question_value)


def train_reinforce_count_scan(
    data: tasks.clutrr.ClutrrData,
    model: ClutrrModel,
    seed: int,
    n_steps: int,
    learning_rate: float,
    on_check: Callable[[int, fhm.ControllerParams], bool | None] | None = None,
    check_every: int = 250,
) -> fhm.ControllerParams:
    """Train the offset controller by episodic REINFORCE over the filed facts.

    The controller and the story order are :func:`train_count_scan_controller`'s.
    One offset is sampled for every filed fact, and the update is Williams (1992),
    eqs. 10 and 11, through Adam. The baseline is an exponential moving average
    of the reward.

    Args:
        data: the loaded benchmark.
        model: the count-scan model, for the relation codes and the offset options.
        seed: the seed for the initialization, the story order, and the samples.
        n_steps: the number of stories, one per step.
        learning_rate: Adam's learning rate.
        on_check: called every ``check_every`` steps; returning True stops training.
        check_every: steps between checks.

    Returns:
        The trained parameters.
    """
    n_bins = model.relation_codes.shape[-1]
    n_offsets = model.offset_codes.shape[0]
    span = offset_span_of(model)
    params = fhm.init_controller(n_options=n_offsets, n_bins=n_bins, seed=seed)
    optimizer = optax.adam(learning_rate)
    opt_state: OptimizerState = optimizer.init(params)

    def probabilities(
        p: fhm.ControllerParams, relation_sequence: Int[Array, "max_facts"]
    ) -> Float[Array, "max_facts n_offsets"]:
        return fhm.select_option(p, model.relation_codes[relation_sequence], hard=False)

    def surrogate(
        p: fhm.ControllerParams,
        relation_sequence: Int[Array, "max_facts"],
        choices: Int[Array, "max_facts"],
        mask: Float[Array, "max_facts"],
        advantage: Float[Array, ""],
    ) -> Float[Array, ""]:
        log_pi = fhm.option_log_probabilities(p, model.relation_codes[relation_sequence])
        picked = jnp.take_along_axis(log_pi, choices[:, None], axis=-1)[:, 0]
        return -advantage * jnp.sum(mask * picked)

    def step(
        p: fhm.ControllerParams,
        state: OptimizerState,
        relation_sequence: Int[Array, "max_facts"],
        choices: Int[Array, "max_facts"],
        mask: Float[Array, "max_facts"],
        advantage: Float[Array, ""],
    ) -> tuple[fhm.ControllerParams, OptimizerState]:
        grads = cast(
            "fhm.ControllerParams",
            jax.grad(surrogate)(p, relation_sequence, choices, mask, advantage),  # pyright: ignore[reportUnknownMemberType]
        )
        updates, new_state = optimizer.update(grads, state, p)
        return cast("fhm.ControllerParams", optax.apply_updates(p, updates)), new_state

    compiled_probabilities = jax.jit(probabilities)  # pyright: ignore[reportUnknownMemberType]
    compiled_step = jax.jit(step)  # pyright: ignore[reportUnknownMemberType]
    order = random.Random(seed)
    sampler = np.random.default_rng(seed)
    stories = list(data.train)
    cursor = len(stories)
    baseline = 0.0
    for index in range(1, n_steps + 1):
        if cursor >= len(stories):
            order.shuffle(stories)
            cursor = 0
        story = stories[cursor]
        cursor += 1
        filed = filing_order(story)
        padded = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.int32)
        mask = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.float32)
        padded[: len(filed)] = [story.relations[fact] for fact in filed]
        mask[: len(filed)] = 1.0
        rows: "np.ndarray[tuple[int, int], np.dtype[np.float64]]" = np.asarray(
            cast(
                "Float[Array, 'max_facts n_offsets']",
                compiled_probabilities(params, fhm.device_array(padded)),
            ),
            dtype=np.float64,
        )
        choices = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.int32)
        for position in range(len(filed)):
            row = rows[position]
            choices[position] = int(sampler.choice(n_offsets, p=row / row.sum()))
        offsets = choices[: len(filed)].astype(np.int64) - span
        reward = float(reinforce_filed_total(story, filed, offsets) == story.answer_count)
        params, opt_state = cast(
            "tuple[fhm.ControllerParams, OptimizerState]",
            compiled_step(
                params,
                opt_state,
                fhm.device_array(padded),
                fhm.device_array(choices),
                fhm.device_array(mask),
                fhm.device_array(np.asarray(reward - baseline, dtype=np.float32)),
            ),
        )
        baseline = REINFORCE_BASELINE_RATE * reward + (1.0 - REINFORCE_BASELINE_RATE) * baseline
        if on_check is not None and index % check_every == 0 and on_check(index, params):
            break
    return params


# --- The relation scan (Section 2.4, Appendix B.2) ---
#
# Each person's state is a label code in a store over the story's people, and
# the product controller decides each composition. For a fact, the subject's
# label and the relation form the pair key: the subject's label code under the
# left side code and the relation's code under the right. The controller reads
# the key and picks one of the twenty labels, which the scan writes under the
# value's subject code. A fact from the question's subject, which holds a drawn start code,
# writes its relation's own label, and the controller decides every product
# after. Training runs the scan softly over the facts :func:`filing_order`
# lists. The subject's read is a soft read over the state codes: a softmax of
# its cosines at :data:`SHARPNESS` mixes the exact codes, rescaled by
# ``fhm.unit_magnitude``, so no read carries crosstalk forward. The test snaps
# every read.


class RelationScanModel(NamedTuple):
    """The relation scan's codes: people, labels, relations, side codes, and the start code."""

    subject_codes: Complex[Array, "n_concepts nb"]
    relation_codes: Complex[Array, "n_relations nb"]
    relation_labels: Int[Array, "n_relations"]
    label_codes: Complex[Array, "n_labels nb"]
    side_codes: Complex[Array, "two nb"]
    start_code: Complex[Array, "nb"]
    capacity: int


def build_relation_scan_model(
    seed: int, relations: tuple[str, ...], n_bins: int = N_BINS
) -> RelationScanModel:
    """Draw the relation scan's codes, each codebook from its own offset of the seed.

    Concept subject codes and relation codes are drawn at the count scan's offsets
    (:func:`build_count_scan_model`, 21 and 22), the label codes at 30, the two
    side codes at 31, and the start code at 33. Each relation maps to its own label.

    Args:
        seed: the base seed.
        relations: the closed relation vocabulary.
        n_bins: the number of frequency bins.

    Returns:
        The model.
    """
    return RelationScanModel(
        subject_codes=fhm.random_unitary_codes(tasks.clutrr.CLUTRR_MAX_CONCEPTS, n_bins, seed + 21),
        relation_codes=fhm.random_unitary_codes(len(relations), n_bins, seed + 22),
        relation_labels=fhm.device_array(
            np.asarray(
                [tasks.clutrr.CLUTRR_LABELS.index(name) for name in relations], dtype=np.int32
            )
        ),
        label_codes=fhm.random_unitary_codes(CLUTRR_N_LABELS, n_bins, seed + 30),
        side_codes=fhm.random_unitary_codes(2, n_bins, seed + 31),
        start_code=fhm.random_unitary_codes(1, n_bins, seed + 33)[0],
        capacity=fhm.presence_capacity(n_bins=n_bins, floor=PRESENCE_FLOOR),
    )


def label_state_codes(model: RelationScanModel) -> Complex[Array, "n_states nb"]:
    """The codes a person's state can hold: the twenty labels, then the start code."""
    return jnp.concatenate([model.label_codes, model.start_code[None]], axis=0)


# The start code's index among the state codes.
LABEL_START_STATE = CLUTRR_N_LABELS


def label_pair_key(
    model: RelationScanModel, state: Complex[Array, "nb"], relation: Int[Array, ""] | int
) -> Complex[Array, "nb"]:
    """The product controller's key for a state's label and a relation (Equation 4).

    The state's label is bound with the left side code and the relation's code with
    the right. The relation enters as its own code, as the offset controller reads it, in
    place of its label's code. Binding commutes, so two label codes would give the
    same key in either order; a label code and a relation code come from different
    codebooks, so the two orders of a pair keep different keys.
    """
    return fhm.bind(state, model.side_codes[0], model.relation_codes[relation], model.side_codes[1])


def relation_scan_answer(
    params: fhm.ControllerParams,
    model: RelationScanModel,
    story: ClutrrTensors,
    n_passes: int = tasks.clutrr.CLUTRR_MAX_FACTS,
) -> Int[Array, ""]:
    """The hard relation scan: :func:`count_scan_answer`'s procedure with labels for totals.

    The question's subject is written with the start code. Passes visit the facts in
    stream order. A fact whose subject's read clears the presence floor snaps it
    to the nearest state code. When that code is the start code, the value's
    label is the relation's own; otherwise it is the controller's hard choice on
    the pair key of that label and the relation's. It is written unless the
    value already holds a state. The read at the question's value is snapped to the
    twenty labels.

    Args:
        params: the controller's parameters.
        model: the relation-scan model.
        story: the story tensors.
        n_passes: the number of passes; a story needs at most as many as it has
            facts, and a pass past the last change writes nothing.

    Returns:
        The predicted label's index.
    """
    capacity = model.capacity
    n_bundles = -(-tasks.clutrr.CLUTRR_MAX_CONCEPTS // capacity)
    n_bins = model.subject_codes.shape[-1]
    states = label_state_codes(model)

    state = jnp.zeros((n_bundles, n_bins), dtype=jnp.complex64)  # pyright: ignore[reportUnknownMemberType]
    origin = fhm.bind(model.subject_codes[story.question_subject], model.start_code)
    state = state.at[story.question_subject // capacity].add(origin)  # pyright: ignore[reportUnknownMemberType]

    def apply_fact(
        carried: Complex[Array, "n_bundles nb"], fact: Int[Array, ""]
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        subject = story.subjects[fact]
        target = story.values[fact]
        source_read = fhm.unbind(carried[subject // capacity], model.subject_codes[subject])
        source_scores = fhm.cosine_scores(source_read[None], states)[0]
        source_present = (source_scores.max() > PRESENCE_FLOOR).astype(jnp.float32)
        snapped_index = source_scores.argmax()
        snapped = states[snapped_index]
        target_read = fhm.unbind(carried[target // capacity], model.subject_codes[target])
        target_scores = fhm.cosine_scores(target_read[None], states)[0]
        target_present = (target_scores.max() > PRESENCE_FLOOR).astype(jnp.float32)
        gate = story.fact_mask[fact] * source_present * (1.0 - target_present)
        relation = story.relations[fact]
        key = label_pair_key(model, snapped, relation)
        choice = fhm.select_option(params, key, hard=True)
        product = choice.astype(jnp.complex64) @ model.label_codes
        own = model.label_codes[model.relation_labels[relation]]
        value = jnp.where(snapped_index == LABEL_START_STATE, own, product)
        written = fhm.bind(model.subject_codes[target], value)
        return carried.at[target // capacity].add(gate * written), None  # pyright: ignore[reportUnknownMemberType]

    schedule = jnp.tile(jnp.arange(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=jnp.int32), n_passes)  # pyright: ignore[reportUnknownMemberType]
    state, _ = jax.lax.scan(apply_fact, state, schedule)  # pyright: ignore[reportUnknownMemberType]
    answer_read = fhm.unbind(
        state[story.question_value // capacity], model.subject_codes[story.question_value]
    )
    return fhm.cosine_scores(answer_read[None], model.label_codes)[0].argmax().astype(jnp.int32)


def soft_relation_scan_scores(
    params: fhm.ControllerParams,
    model: RelationScanModel,
    story: ClutrrTensors,
    filed: Int[Array, "max_facts"],
    filed_mask: Float[Array, "max_facts"],
    logit_shift: Float[Array, "max_facts n_labels"] | None = None,
) -> Float[Array, "n_labels"]:
    """The relation scan in training: the cosines at the question's value against the labels.

    The question's subject is written with the start code. Each filed fact, in filing
    order, writes its value's state. A fact from the question's subject writes its
    relation's own label, as the hard scan does when it reads the start code: the
    start code is written at the question's subject and nowhere else, so which facts
    those are is known exactly, as :func:`filing_order` knows which facts are filed.
    Any other fact reads its subject softly: a softmax of the read's cosines
    against the state codes at :data:`SHARPNESS` mixes those codes,
    rescaled by ``fhm.unit_magnitude``, as the state. The controller's soft
    weights on that state's pair key mix the label codes, rescaled the same way,
    and the mixture is written under the value's subject code. No gate is read: the
    facts that write are the filed ones.

    Args:
        params: the controller's parameters.
        model: the relation-scan model.
        story: the story tensors.
        filed: the filed facts in filing order, zero-padded.
        filed_mask: one for a filed fact, zero for padding.
        logit_shift: per filed fact, added to the controller's logits by
            the gradient test; zero otherwise.

    Returns:
        The cosine scores at the question's value against the twenty labels.
    """
    capacity = model.capacity
    n_bundles = -(-tasks.clutrr.CLUTRR_MAX_CONCEPTS // capacity)
    n_bins = model.subject_codes.shape[-1]
    shift = (
        jnp.zeros((tasks.clutrr.CLUTRR_MAX_FACTS, CLUTRR_N_LABELS), dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]
        if logit_shift is None
        else logit_shift
    )

    states = label_state_codes(model)
    state = jnp.zeros((n_bundles, n_bins), dtype=jnp.complex64)  # pyright: ignore[reportUnknownMemberType]
    origin = fhm.bind(model.subject_codes[story.question_subject], model.start_code)
    state = state.at[story.question_subject // capacity].add(origin)  # pyright: ignore[reportUnknownMemberType]

    def apply_fact(
        carried: Complex[Array, "n_bundles nb"],
        step: tuple[Int[Array, ""], Float[Array, ""], Float[Array, "n_labels"]],
    ) -> tuple[Complex[Array, "n_bundles nb"], None]:
        fact, live, offset = step
        subject = story.subjects[fact]
        target = story.values[fact]
        read = fhm.unbind(carried[subject // capacity], model.subject_codes[subject])
        read_weights = jax.nn.softmax(SHARPNESS * fhm.cosine_scores(read[None], states)[0])
        soft_state = fhm.unit_magnitude(read_weights.astype(jnp.complex64) @ states)
        relation = story.relations[fact]
        key = label_pair_key(model, soft_state, relation)
        logits = fhm.option_log_probabilities(params, key) + offset
        weights = jax.nn.softmax(logits)
        product = fhm.unit_magnitude(weights.astype(jnp.complex64) @ model.label_codes)
        own = model.label_codes[model.relation_labels[relation]]
        value = jnp.where(subject == story.question_subject, own, product)
        written = fhm.bind(model.subject_codes[target], value)
        return carried.at[target // capacity].add(live * written), None  # pyright: ignore[reportUnknownMemberType]

    state, _ = jax.lax.scan(apply_fact, state, (filed, filed_mask, shift))  # pyright: ignore[reportUnknownMemberType]
    answer_read = fhm.unbind(
        state[story.question_value // capacity], model.subject_codes[story.question_value]
    )
    return fhm.cosine_scores(answer_read[None], model.label_codes)[0]


def relation_scan_predictions(
    params: fhm.ControllerParams, model: RelationScanModel, stories: list[tasks.clutrr.ClutrrStory]
) -> "np.ndarray[tuple[int], np.dtype[np.int32]]":
    """The hard relation scan's predicted label for every story."""
    batch = _stack_tensors(stories)

    def one_story(story: ClutrrTensors) -> Int[Array, ""]:
        return relation_scan_answer(params, model, story)

    return np.asarray(jax.vmap(one_story)(batch), dtype=np.int32)


def _by_length(stories: list[tasks.clutrr.ClutrrStory], correct: list[bool]) -> dict[int, float]:
    totals: dict[int, list[int]] = {}
    for story, hit in zip(stories, correct, strict=True):
        n_hit, seen = totals.setdefault(story.length, [0, 0])
        totals[story.length] = [n_hit + int(hit), seen + 1]
    return {length: n_hit / seen for length, (n_hit, seen) in sorted(totals.items())}


def evaluate_relation_scan_by_length(
    params: fhm.ControllerParams, model: RelationScanModel, stories: list[tasks.clutrr.ClutrrStory]
) -> dict[int, float]:
    """Full-label accuracy of the hard relation scan, per story length."""
    predicted = relation_scan_predictions(params, model, stories)
    return _by_length(
        stories, [int(p) == s.answer_label for p, s in zip(predicted, stories, strict=True)]
    )


def relation_scan_table(
    params: fhm.ControllerParams, model: RelationScanModel, n_relations: int
) -> "np.ndarray[tuple[int, int], np.dtype[np.int32]]":
    """The dictionary's table of the controller's hard choices.

    It holds the choice for every label and relation and, in the start state's row, each
    relation's own label.
    """
    keys = label_pair_key(
        model,
        model.label_codes[:, None, :],
        jnp.arange(n_relations)[None, :],  # pyright: ignore[reportUnknownMemberType]
    )
    weights = fhm.select_option(params, keys, hard=True)
    products = np.asarray(weights.argmax(axis=-1), dtype=np.int32)
    own = np.asarray(model.relation_labels, dtype=np.int32)[None, :]
    return np.concatenate([products, own], axis=0)


def label_dictionary_answer(
    table: "np.ndarray[tuple[int, int], np.dtype[np.int32]]", story: tasks.clutrr.ClutrrStory
) -> int | None:
    """The label at the question's value, carried by a dictionary from the controller's table.

    :func:`dictionary_total`'s procedure with labels: the question's subject holds the
    start state, passes visit the facts in stream order, and a fact gives its
    value the table's label for its subject's state and its relation when the
    subject holds a state and the value does not.
    """
    states = {story.question_subject: LABEL_START_STATE}
    for _ in range(len(story.subjects)):
        changed = False
        for subject, relation, target in zip(
            story.subjects, story.relations, story.values, strict=True
        ):
            if subject in states and target not in states:
                states[target] = int(table[states[subject], relation])
                changed = True
        if not changed:
            break
    return states.get(story.question_value)


def evaluate_label_dictionary_by_length(
    params: fhm.ControllerParams,
    model: RelationScanModel,
    stories: list[tasks.clutrr.ClutrrStory],
    n_relations: int,
) -> dict[int, float]:
    """The controller's hard choices executed by a dictionary, per story length."""
    table = relation_scan_table(params, model, n_relations)
    return _by_length(
        stories, [label_dictionary_answer(table, s) == s.answer_label for s in stories]
    )


def label_test_groups(data: tasks.clutrr.ClutrrData) -> list[str]:
    """Each test story's group, for the breakdown of Section 4.2.

    ``ambiguous``: its label sequence has two or more answers in the corpus
    (:func:`label_sequences`), so no table of products answers every such story.
    ``unseen-pair``: otherwise, every intermediate label on its path is one the
    corpus states, and some step pairs a label with a relation that no training
    path pairs. ``rest``: every other story. Reporting only; nothing here
    reaches training.
    """
    _, ambiguous, label_of_relation = label_sequences(data)

    def sequence(story: tasks.clutrr.ClutrrStory) -> tuple[int, ...]:
        return tuple(label_of_relation[r] for r in path_relations(story))

    observed = {
        sequence(s): s.answer_label for s in data.train + data.test if sequence(s) not in ambiguous
    }

    def steps(labels: tuple[int, ...]) -> list[tuple[int | None, int]]:
        return [
            (labels[0] if i == 1 else observed.get(labels[:i]), labels[i])
            for i in range(1, len(labels))
        ]

    trained = {p for s in data.train for p in steps(sequence(s)) if p[0] is not None}
    groups: list[str] = []
    for story in data.test:
        labels = sequence(story)
        pairs = steps(labels)
        if labels in ambiguous:
            groups.append("ambiguous")
        elif all(p[0] is not None for p in pairs) and any(p not in trained for p in pairs):
            groups.append("unseen-pair")
        else:
            groups.append("rest")
    return groups


def train_relation_scan_controller(
    data: tasks.clutrr.ClutrrData,
    model: RelationScanModel,
    seed: int,
    n_steps: int = CLUTRR_SCAN_STEPS,
    learning_rate: float = CLUTRR_LEARNING_RATE,
    on_check: Callable[[int, fhm.ControllerParams], bool | None] | None = None,
    check_every: int = 250,
) -> tuple[fhm.ControllerParams, list[float]]:
    """Train the label controller through the relation scan, by the answer label's cross-entropy.

    :func:`train_count_scan_controller`'s stories, story order, optimizer, and
    constant rate, with :func:`soft_relation_scan_scores` as the gradient path and
    the answer label's cross-entropy at :data:`SHARPNESS`.

    Args:
        data: the loaded benchmark.
        model: the relation-scan model.
        seed: the seed for the controller's init and the story order.
        n_steps: the number of optimizer steps.
        learning_rate: Adam's learning rate, held constant.
        on_check: called every ``check_every`` steps; returning True stops
            training (the budget rule).
        check_every: steps between checks.

    Returns:
        The trained parameters and the per-step loss history.
    """
    n_bins = model.label_codes.shape[-1]
    params = fhm.init_controller(n_options=CLUTRR_N_LABELS, n_bins=n_bins, seed=seed)
    optimizer = optax.adam(learning_rate)
    opt_state: OptimizerState = optimizer.init(params)

    def loss_fn(
        p: fhm.ControllerParams,
        story: ClutrrTensors,
        filed: Int[Array, "max_facts"],
        filed_mask: Float[Array, "max_facts"],
        answer: Int[Array, ""],
    ) -> Float[Array, ""]:
        scores = SHARPNESS * soft_relation_scan_scores(p, model, story, filed, filed_mask)
        return -jax.nn.log_softmax(scores)[answer]

    def step(
        p: fhm.ControllerParams,
        state: OptimizerState,
        story: ClutrrTensors,
        filed: Int[Array, "max_facts"],
        filed_mask: Float[Array, "max_facts"],
        answer: Int[Array, ""],
    ) -> tuple[fhm.ControllerParams, OptimizerState, Float[Array, ""]]:
        loss, grads = jax.value_and_grad(loss_fn)(p, story, filed, filed_mask, answer)  # pyright: ignore[reportUnknownMemberType]
        updates, new_state = optimizer.update(grads, state, p)
        new_params = cast("fhm.ControllerParams", optax.apply_updates(p, updates))
        return new_params, new_state, loss

    compiled_step = jax.jit(step)  # pyright: ignore[reportUnknownMemberType]
    order = random.Random(seed)
    losses: list[float] = []
    stories = list(data.train)
    cursor = len(stories)
    for index in range(1, n_steps + 1):
        if cursor >= len(stories):
            order.shuffle(stories)
            cursor = 0
        story = stories[cursor]
        cursor += 1
        filed, filed_mask = _filed_arrays(story)
        result = cast(
            "tuple[fhm.ControllerParams, OptimizerState, Float[Array, '']]",
            compiled_step(
                params,
                opt_state,
                clutrr_tensors(tasks.clutrr.clutrr_event_view(story)),
                fhm.device_array(filed),
                fhm.device_array(filed_mask),
                fhm.device_array(np.asarray(story.answer_label, dtype=np.int32)),
            ),
        )
        params, opt_state, loss = result
        losses.append(float(loss))
        if on_check is not None and index % check_every == 0 and on_check(index, params):
            break
    return params, losses
