"""Tests for the CLUTRR training and evaluation code.

The tests check that the count scan and the relation scan are exact with correct offsets
and products, that each scan answers as its dictionary does, that the training scan at
one-hot choices answers as the test scan, that the gradient reaches the first fact on the
path, and that a short training run lowers the answer loss. Every test that needs the
corpus skips without it.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fhm
import tasks.clutrr
from experiments import registry
from train_eval import clutrr

CLUTRR_AVAILABLE = tasks.clutrr.clutrr_data_dir() is not None
requires_clutrr = pytest.mark.skipif(
    not CLUTRR_AVAILABLE, reason="CLUTRR data directory not present"
)


@functools.cache
def _clutrr() -> tasks.clutrr.ClutrrData:
    directory = tasks.clutrr.clutrr_data_dir()
    assert directory is not None
    return tasks.clutrr.load_clutrr(directory)


@requires_clutrr
def test_the_path_relations_reach_the_answer() -> None:
    """The parameter-free fact extraction composes to every row's answer.

    The training path folds offsets over the facts the scan files
    on the way to the question's value. Composing the true generation offsets
    over that sequence must give the answer's count on every row checked,
    including rows whose stories branch off the query path.
    """
    data = _clutrr()
    for story in list(data.train[:300]) + list(data.test[:300]):
        sequence = clutrr.path_relations(story)
        assert 0 < len(sequence) <= tasks.clutrr.CLUTRR_MAX_FACTS
        total = sum(tasks.clutrr.CLUTRR_GENERATION[data.relations[r]] for r in sequence)
        assert total == story.answer_count


def test_the_dictionary_carries_exact_integer_totals() -> None:
    """Totals add along the path, the first write to a concept stands, and order counts.

    Concept 0 is the question's subject; relation 0 has offset +1 and relation 1 offset -1.
    Facts 0 -> 1 (r0), 1 -> 2 (r1), 0 -> 2 (r0) in that order give 2 the total 0 through
    1, and the later direct fact does not overwrite it. With the direct fact first in
    stream order, it reaches 2 in the first pass, before the path through 1, giving 1.
    An unreached question's value gives None.
    """
    offsets = np.asarray([1, -1], dtype=np.int64)
    story = tasks.clutrr.ClutrrStory(
        subjects=(0, 1, 0),
        relations=(0, 1, 0),
        values=(1, 2, 2),
        question_subject=0,
        question_value=2,
        answer_count=0,
        answer_label=0,
        length=2,
    )
    assert clutrr.dictionary_total(offsets, story) == 0
    assert clutrr.dictionary_total(offsets, story._replace(question_value=1)) == 1
    assert clutrr.dictionary_total(offsets, story._replace(question_value=5)) is None
    direct_first = story._replace(subjects=(0, 0, 1), relations=(0, 0, 1), values=(2, 1, 2))
    assert clutrr.dictionary_total(offsets, direct_first) == 1


# --- The count scan ---


def _oracle_controller_at_span(
    model: clutrr.ClutrrModel, relations: tuple[str, ...]
) -> fhm.ControllerParams:
    """A controller mapping every relation to its true offset without training.

    Least squares from the relation codes' normalized features onto saturated logits
    over the model's offset options, -span to +span. With fourteen relations and
    hundreds of feature dimensions the fit is exact.
    """
    span = clutrr.offset_span_of(model)
    features = jnp.concatenate([model.relation_codes.real, model.relation_codes.imag], axis=-1)
    features = features / jnp.linalg.norm(features, axis=-1, keepdims=True)
    n_slots = 2 * span + 1
    targets = np.full((len(relations), n_slots), -10.0, dtype=np.float32)
    for index, name in enumerate(relations):
        targets[index, tasks.clutrr.CLUTRR_GENERATION[name] + span] = 10.0
    solution, _, _, _ = jnp.linalg.lstsq(features, jnp.asarray(targets))
    return fhm.ControllerParams(weight=solution.T, bias=jnp.zeros(n_slots, dtype=jnp.float32))


@requires_clutrr
def test_the_filing_order_writes_every_total_the_dictionary_writes() -> None:
    """Propagating true offsets over the filed facts, in order, gives the dictionary's answer."""
    data = _clutrr()
    offsets = np.asarray(
        [tasks.clutrr.CLUTRR_GENERATION[name] for name in data.relations], dtype=np.int64
    )
    for story in list(data.train[:300]) + list(data.test):
        totals = {story.question_subject: 0}
        for fact in clutrr.filing_order(story):
            subject, target = story.subjects[fact], story.values[fact]
            assert subject in totals
            assert target not in totals
            totals[target] = totals[subject] + int(offsets[story.relations[fact]])
        assert totals.get(story.question_value) == clutrr.dictionary_total(offsets, story)


@requires_clutrr
def test_with_oracle_offsets_the_wide_count_scan_answers_every_test_story() -> None:
    """With true offsets, the count scan answers every test story, as the dictionary does."""
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    oracle = _oracle_controller_at_span(model, data.relations)
    store = clutrr.evaluate_count_scan_by_length(oracle, model, list(data.test))
    dictionary = clutrr.evaluate_count_scan_dictionary_by_length(oracle, model, list(data.test))
    assert sorted(store) == list(range(2, 11))
    assert all(accuracy == 1.0 for accuracy in store.values()), store
    assert dictionary == store


@requires_clutrr
def test_at_one_hot_offsets_the_training_scan_answers_as_the_hard_scan() -> None:
    """The training scan at hard choices gives the test scan's answer.

    The true offsets, with logits saturated to one-hot, over the first 300 training
    stories: the training scan's best total is the answer on every one.
    """
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    oracle = _oracle_controller_at_span(model, data.relations)
    stories = list(data.train[:300])
    filed = np.zeros((len(stories), tasks.clutrr.CLUTRR_MAX_FACTS), dtype=np.int32)
    mask = np.zeros((len(stories), tasks.clutrr.CLUTRR_MAX_FACTS), dtype=np.float32)
    for row, story in enumerate(stories):
        order = clutrr.filing_order(story)
        filed[row, : len(order)] = order
        mask[row, : len(order)] = 1.0
    tensors = [clutrr.clutrr_tensors(tasks.clutrr.clutrr_event_view(story)) for story in stories]
    batch = clutrr.ClutrrTensors(*(jnp.stack(field) for field in zip(*tensors, strict=True)))

    def best_total(story: clutrr.ClutrrTensors, order: jax.Array, live: jax.Array) -> jax.Array:
        weights = fhm.select_option(oracle, model.relation_codes[story.relations], hard=False)
        return clutrr.soft_count_scan_scores(weights, model, story, order, live).argmax()

    best = jax.vmap(best_total)(batch, jnp.asarray(filed), jnp.asarray(mask))
    totals = np.asarray(best) - clutrr.total_span_of(model)
    assert totals.tolist() == [story.answer_count for story in stories]


def _padded_filing(filed: tuple[int, ...]) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The filed facts padded to the largest story, and the mask of the real ones."""
    padded = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.int32)
    mask = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.float32)
    padded[: len(filed)] = filed
    mask[: len(filed)] = 1.0
    return jnp.asarray(padded), jnp.asarray(mask)


def _count_scan_gradient(
    model: clutrr.ClutrrModel, story: tasks.clutrr.ClutrrStory, filed: tuple[int, ...]
) -> jnp.ndarray:
    """The answer loss's gradient in the count scan's choice weights, at uniform weights."""
    tensors = clutrr.clutrr_tensors(tasks.clutrr.clutrr_event_view(story))
    padded, mask = _padded_filing(filed)
    answer = story.answer_count + clutrr.total_span_of(model)

    def loss(weights: jnp.ndarray) -> jnp.ndarray:
        scores = clutrr.SHARPNESS * clutrr.soft_count_scan_scores(
            weights, model, tensors, padded, mask
        )
        return -jax.nn.log_softmax(scores)[answer]

    n_offsets = model.offset_codes.shape[0]
    uniform = jnp.full((tasks.clutrr.CLUTRR_MAX_FACTS, n_offsets), 1.0 / n_offsets)
    return jax.grad(loss)(uniform)


def _relation_scan_gradient(
    params: fhm.ControllerParams,
    model: clutrr.RelationScanModel,
    story: tasks.clutrr.ClutrrStory,
    filed: tuple[int, ...],
) -> jnp.ndarray:
    """The answer loss's gradient in a shift added to the relation scan's choices, at zero."""
    tensors = clutrr.clutrr_tensors(tasks.clutrr.clutrr_event_view(story))
    padded, mask = _padded_filing(filed)

    def loss(shift: jnp.ndarray) -> jnp.ndarray:
        scores = clutrr.SHARPNESS * clutrr.soft_relation_scan_scores(
            params, model, tensors, padded, mask, shift
        )
        return -jax.nn.log_softmax(scores)[story.answer_label]

    zero = jnp.zeros((tasks.clutrr.CLUTRR_MAX_FACTS, clutrr.CLUTRR_N_LABELS))
    return jax.grad(loss)(zero)


@requires_clutrr
def test_the_gradient_reaches_the_first_fact_on_the_path() -> None:
    """On three-fact training stories, the loss has a gradient in the first path fact's weights."""
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    checked = 0
    for story in data.train:
        filed = clutrr.filing_order(story)
        creator = {story.values[fact]: fact for fact in filed}
        path: list[int] = []
        node = story.question_value
        while node != story.question_subject:
            path.append(creator[node])
            node = story.subjects[creator[node]]
        if len(path) != 3:
            continue
        first = path[-1]
        gradient = _count_scan_gradient(model, story, filed)
        assert float(jnp.abs(gradient[first]).max()) > 0.0
        checked += 1
        if checked == 20:
            break
    assert checked == 20


@requires_clutrr
def test_a_short_count_scan_run_reduces_the_answer_loss() -> None:
    """The answer loss moves down within 300 steps and stays finite."""
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    params, losses = clutrr.train_count_scan_controller(data, model, seed=0, n_steps=300)
    assert all(np.isfinite(loss) for loss in losses)
    assert sum(losses[-50:]) / 50 < sum(losses[:50]) / 50
    assert bool(jnp.isfinite(params.weight).all())


# --- The relation scan ---


def _evidenced_products(data: tasks.clutrr.ClutrrData) -> dict[tuple[int, int], set[int]]:
    """Every product value the training and test stories evidence.

    Ambiguous label sequences are skipped. Each remaining sequence is cut at every point.
    A part with one relation is its own label, a longer part takes the answer observed for
    that sequence, and when both parts have a label the story's answer joins that pair's set.
    """
    _, ambiguous, label_of_relation = clutrr.label_sequences(data)
    observed: dict[tuple[int, ...], int] = {}
    for story in data.train + data.test:
        sequence = tuple(label_of_relation[r] for r in clutrr.path_relations(story))
        if sequence not in ambiguous:
            observed[sequence] = story.answer_label
    products: dict[tuple[int, int], set[int]] = {}
    for sequence, answer in observed.items():
        for cut in range(1, len(sequence)):
            left, right = sequence[:cut], sequence[cut:]
            left_label = left[0] if len(left) == 1 else observed.get(left)
            right_label = right[0] if len(right) == 1 else observed.get(right)
            if left_label is not None and right_label is not None:
                products.setdefault((left_label, right_label), set()).add(answer)
    return products


def _fixed_label_table(data: tasks.clutrr.ClutrrData) -> np.ndarray:
    """A fixed table over (state, relation).

    The start state gives each relation's own label, a pair the corpus evidences gives its
    smallest evidenced product, and any other pair gives label 0.
    """
    products = _evidenced_products(data)
    label_of = [tasks.clutrr.CLUTRR_LABELS.index(name) for name in data.relations]
    table = np.zeros((clutrr.CLUTRR_N_LABELS + 1, len(data.relations)), dtype=np.int32)
    for relation, label in enumerate(label_of):
        table[clutrr.LABEL_START_STATE, relation] = label
        for state in range(clutrr.CLUTRR_N_LABELS):
            evidenced = products.get((state, label))
            if evidenced:
                table[state, relation] = min(evidenced)
    return table


def _table_controller(model: clutrr.RelationScanModel, table: np.ndarray) -> fhm.ControllerParams:
    """A controller whose hard choice on every (label, relation) key is the table's.

    The start state's row is the relations' own labels, which no controller chooses.
    """
    n_relations = table.shape[1]
    keys = clutrr.label_pair_key(
        model, model.label_codes[:, None, :], jnp.arange(n_relations)[None, :]
    )
    features = jnp.concatenate([keys.real, keys.imag], axis=-1).reshape(-1, 2 * keys.shape[-1])
    features = features / jnp.linalg.norm(features, axis=-1, keepdims=True)
    targets = np.full((features.shape[0], clutrr.CLUTRR_N_LABELS), -10.0, dtype=np.float32)
    targets[np.arange(features.shape[0]), table[: clutrr.CLUTRR_N_LABELS].reshape(-1)] = 10.0
    solution, _, _, _ = jnp.linalg.lstsq(features, jnp.asarray(targets))
    return fhm.ControllerParams(
        weight=solution.T, bias=jnp.zeros(clutrr.CLUTRR_N_LABELS, dtype=jnp.float32)
    )


@requires_clutrr
def test_with_a_fixed_table_the_relation_scan_answers_every_test_story_as_its_dictionary() -> None:
    """The relation scan and its dictionary give the same label on every test story.

    The controller is fit to a fixed table, its hard choices reproduce the table on all
    20 x 14 (label, relation) keys, and every test story's question's value is reached.
    """
    data = _clutrr()
    model = clutrr.build_relation_scan_model(seed=0, relations=data.relations)
    table = _fixed_label_table(data)
    params = _table_controller(model, table)
    assert np.array_equal(clutrr.relation_scan_table(params, model, len(data.relations)), table)
    stories = list(data.test)
    predicted = clutrr.relation_scan_predictions(params, model, stories)
    for story, label in zip(stories, predicted, strict=True):
        answer = clutrr.label_dictionary_answer(table, story)
        assert answer is not None
        assert int(label) == answer


@requires_clutrr
def test_at_one_hot_choices_the_label_training_scan_answers_as_the_hard_scan() -> None:
    """The relation scan in training, at near one-hot choices, gives the test scan's label."""
    data = _clutrr()
    model = clutrr.build_relation_scan_model(seed=0, relations=data.relations)
    params = _table_controller(model, _fixed_label_table(data))
    stories = list(data.train[:300])
    hard = clutrr.relation_scan_predictions(params, model, stories)
    for story, label in zip(stories, hard, strict=True):
        filed = clutrr.filing_order(story)
        padded = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.int32)
        mask = np.zeros(tasks.clutrr.CLUTRR_MAX_FACTS, dtype=np.float32)
        padded[: len(filed)] = filed
        mask[: len(filed)] = 1.0
        tensors = clutrr.clutrr_tensors(tasks.clutrr.clutrr_event_view(story))
        scores = clutrr.soft_relation_scan_scores(
            params, model, tensors, jnp.asarray(padded), jnp.asarray(mask)
        )
        assert int(jax.numpy.argmax(scores)) == int(label)


@requires_clutrr
def test_the_label_gradient_reaches_the_first_fact_on_the_path() -> None:
    """On three-fact training stories, the loss has a gradient in the first choice on the path.

    The first fact writes its relation's own label, so the first choice is the second fact's.
    """
    data = _clutrr()
    model = clutrr.build_relation_scan_model(seed=0, relations=data.relations)
    params = fhm.init_controller(
        n_options=clutrr.CLUTRR_N_LABELS, n_bins=model.label_codes.shape[-1], seed=0
    )
    checked = 0
    for story in data.train:
        filed = clutrr.filing_order(story)
        creator = {story.values[fact]: fact for fact in filed}
        path: list[int] = []
        node = story.question_value
        while node != story.question_subject:
            path.append(creator[node])
            node = story.subjects[creator[node]]
        if len(path) != 3:
            continue
        position = filed.index(path[-2])
        gradient = _relation_scan_gradient(params, model, story, filed)
        assert float(jnp.abs(gradient[position]).max()) > 0.0
        checked += 1
        if checked == 20:
            break
    assert checked == 20


@requires_clutrr
def test_a_short_relation_scan_run_reduces_the_answer_loss() -> None:
    """The answer loss moves down within 300 steps and stays finite."""
    data = _clutrr()
    model = clutrr.build_relation_scan_model(seed=0, relations=data.relations)
    params, losses = clutrr.train_relation_scan_controller(data, model, seed=0, n_steps=300)
    assert all(np.isfinite(loss) for loss in losses)
    assert sum(losses[-50:]) / 50 < sum(losses[:50]) / 50
    assert bool(jnp.isfinite(params.weight).all())


@requires_clutrr
def test_the_label_test_groups_cover_the_split_with_sixteen_ambiguous() -> None:
    """Every test story falls in one group, and 16 are ambiguous (Section 4.2)."""
    data = _clutrr()
    groups = clutrr.label_test_groups(data)
    assert len(groups) == len(data.test)
    assert set(groups) <= {"ambiguous", "unseen-pair", "rest"}
    assert groups.count("ambiguous") == 16


# --- REINFORCE through a dictionary, on the count ---


@requires_clutrr
def test_with_true_offsets_on_every_filed_fact_the_reward_is_one_on_every_training_story() -> None:
    """The filed facts' sampled offsets, set to the true ones, reach every answer."""
    data = _clutrr()
    for story in data.train:
        filed = clutrr.filing_order(story)
        offsets = np.asarray(
            [tasks.clutrr.CLUTRR_GENERATION[data.relations[story.relations[f]]] for f in filed],
            dtype=np.int64,
        )
        assert clutrr.reinforce_filed_total(story, filed, offsets) == story.answer_count


@requires_clutrr
def test_a_short_filed_fact_reinforce_run_stays_finite() -> None:
    """Three hundred REINFORCE steps over the filed facts leave finite parameters."""
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    params = clutrr.train_reinforce_count_scan(data, model, seed=0, n_steps=300, learning_rate=2e-2)
    assert bool(jnp.isfinite(params.weight).all())
    assert bool(jnp.isfinite(params.bias).all())


@requires_clutrr
def test_filed_fact_reinforce_stays_finite_at_every_sweep_rate_for_the_full_budget() -> None:
    """At each rate the sweep tries, the whole 30,000-step budget leaves finite parameters.

    The sweep's highest rate drove the controller's weights to underflow when its
    log-probabilities were the log of a softmax; they are a log-softmax.
    """
    data = _clutrr()
    model = clutrr.build_count_scan_model(seed=0, n_relations=len(data.relations))
    spec = next(s for s in registry.EXPERIMENTS if s.name == "clutrr-count/reinforce")
    for rate in registry.COMPARISON_RATES:
        params = clutrr.train_reinforce_count_scan(
            data, model, seed=0, n_steps=spec.envelope_steps, learning_rate=rate
        )
        assert bool(jnp.isfinite(params.weight).all()), rate
        assert bool(jnp.isfinite(params.bias).all()), rate
