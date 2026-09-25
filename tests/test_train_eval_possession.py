"""Tests for the possession training and evaluation code.

The tests check that an oracle controller scores 100% through the restricted and
unrestricted evaluation paths, that the fast unrestricted evaluator matches the slow one,
and that a short training run separates the verb types.
"""

import jax
import jax.numpy as jnp
import numpy as np
import possession_support
import pytest

import fhm
import tasks.possession
from train_eval import possession

# The code width of the hand-built story and content-store fixtures below.
FIXTURE_BINS = 128


def _oracle_controller(model: possession.PossessionModel) -> fhm.ControllerParams:
    """A controller that classifies every verb correctly without training.

    Solves the linear system mapping each verb's signature features to
    saturated option logits by least squares. With twelve verbs and
    hundreds of feature dimensions the solution is exact, so every write
    verb selects the write option and every observe verb the null
    option.
    """
    verbs = tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
    words = jnp.asarray(
        [tasks.possession.encode_word(verb, tasks.possession.WORD_SPAN) for verb in verbs]
    )
    signatures = fhm.word_signature(model.char_codes, model.position_codes, words)
    features = jnp.concatenate([signatures.real, signatures.imag], axis=-1)
    features = features / jnp.linalg.norm(features, axis=-1, keepdims=True)
    targets = jnp.asarray(
        [[10.0, -10.0]] * len(tasks.possession.WRITE_VERBS)
        + [[-10.0, 10.0]] * len(tasks.possession.OBSERVE_VERBS)
    )
    solution, _, _, _ = jnp.linalg.lstsq(features, targets)
    return fhm.ControllerParams(weight=solution.T, bias=jnp.zeros(2, dtype=jnp.float32))


def test_oracle_controller_is_exact_through_the_full_harness() -> None:
    """With oracle verb knowledge, a deep cell reads 100%.

    Runs the real evaluation path (word signatures, the gated event
    scan, the restricted readout) over 100 held-out stories at depth ten.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    oracle = _oracle_controller(model)
    cell = tasks.possession.EvalCell(
        name="harness-check", depth=10, n_distract=4, n_stories=100, seed=77
    )

    accuracy = possession.evaluate_possession_stories(
        oracle,
        model,
        tasks.possession.eval_stories(cell, pools),
        tasks.possession.max_events_for(cell.depth, cell.n_distract),
    )

    assert accuracy == 1.0


def test_unrestricted_answering_spells_names_without_a_candidate_list() -> None:
    """Check that unrestricted answering spells the holder's name from every name.

    The readout scores every person and item name, and the item names, which are never
    written, score below the winner. With an oracle controller, the spelled names are exact
    on 100 held-out stories at depth ten.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    oracle = _oracle_controller(model)
    cell = tasks.possession.EvalCell(
        name="spell-check", depth=10, n_distract=4, n_stories=100, seed=79
    )

    # The candidate set is the whole universe, and the codes actually
    # written are its leading block, so widening cannot change the writes
    assert model.concept_codes.shape[0] == tasks.possession.N_PEOPLE + tasks.possession.N_ITEMS
    np.testing.assert_array_equal(
        np.asarray(model.concept_codes[: tasks.possession.N_PEOPLE]), np.asarray(model.person_codes)
    )

    stories = tasks.possession.eval_stories(cell, pools)

    # The readout itself must rank over every name, not just be handed a
    # wide codebook. Score one story and check the candidate set is the
    # whole universe and that item names were really scored and rejected
    budget = max(len(story.events) for story in stories)
    first = possession.story_tensors(tasks.possession.event_view(stories[0], budget))
    scores = possession.unrestricted_scores(oracle, model, first)
    assert scores.shape == (tasks.possession.N_PEOPLE + tasks.possession.N_ITEMS,)
    winner = int(scores.argmax())
    assert winner == stories[0].answer_person
    best_item = float(scores[tasks.possession.N_PEOPLE :].max())
    assert float(scores[winner]) > best_item  # distractors ranked and beaten

    spelled = possession_support.spell_answers(oracle, model, stories, pools)

    assert spelled[:3] == [pools.people[story.answer_person] for story in stories[:3]]
    accuracy = possession_support.exact_match_accuracy(spelled, stories, pools)
    assert accuracy == 1.0


def test_short_training_run_separates_the_verb_types() -> None:
    """Two hundred steps of answer loss already separate the verbs.

    The write gate's mean over write verbs exceeds its mean over observe verbs by more than
    0.1, and the losses and weights stay finite.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)

    params, losses = possession.train_possession_controller(pools, model, seed=0, n_steps=200)

    verbs = tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
    words = jnp.asarray(
        [tasks.possession.encode_word(verb, tasks.possession.WORD_SPAN) for verb in verbs]
    )
    signatures = fhm.word_signature(model.char_codes, model.position_codes, words)
    gates = fhm.select_option(params, signatures, hard=False)[:, possession.WRITE_OPTION]
    set_gate = float(gates[: len(tasks.possession.WRITE_VERBS)].mean())
    observe_gate = float(gates[len(tasks.possession.WRITE_VERBS) :].mean())

    assert set_gate > observe_gate + 0.1
    assert all(np.isfinite(loss) for loss in losses)
    assert bool(jnp.isfinite(params.weight).all())


def test_vmapped_unrestricted_evaluation_matches_the_slow_path() -> None:
    """The fast unrestricted evaluator must agree with the slow spelling loop.

    On 50 held-out stories at depth ten, it must produce exactly the slow
    loop's exact-match accuracy, and with the oracle controller both must
    be perfect.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    oracle = _oracle_controller(model)
    cell = tasks.possession.EvalCell(
        name="spell-fast", depth=10, n_distract=4, n_stories=50, seed=81
    )
    stories = tasks.possession.eval_stories(cell, pools)

    slow = possession_support.exact_match_accuracy(
        possession_support.spell_answers(oracle, model, stories, pools), stories, pools
    )
    fast = possession.evaluate_cell_unrestricted(oracle, model, cell, pools)

    assert fast == slow
    assert fast == 1.0


def test_content_store_spells_every_slot_back_exactly() -> None:
    """Stored character spans read back byte for byte at full bundle load.

    Words of differing lengths, including ones sharing prefixes and a
    repeated word, fill every bundle to the probed capacity. Each slot
    must spell back exactly, padding included, so a retrieved slot can
    be written out without consulting a list of candidate strings.
    """
    vocab, span = 128, 6
    capacity = fhm.probe_argmax_capacity(n_bins=FIXTURE_BINS, n_codes=vocab, seed=0)
    words = ["ab", "abc", "abcd", "abcd", "zy", "q", "mnopqr", "abce"]
    while len(words) % capacity:
        words.append("pad")
    n_slots = len(words)

    subject_codes = fhm.random_unitary_codes(n_codes=n_slots, n_bins=FIXTURE_BINS, seed=90)
    char_codes = fhm.random_unitary_codes(n_codes=vocab, n_bins=FIXTURE_BINS, seed=91)
    position_codes = fhm.random_unitary_codes(n_codes=span, n_bins=FIXTURE_BINS, seed=92)
    padded = jnp.asarray([list(word.encode("ascii")) + [0] * (span - len(word)) for word in words])

    store = possession.store_words(subject_codes, padded, char_codes, position_codes, capacity)

    assert store.shape == (n_slots // capacity, span, FIXTURE_BINS)
    for slot, word in enumerate(words):
        chars = np.asarray(
            possession.read_word(
                store, jnp.asarray(slot), subject_codes, char_codes, position_codes, capacity
            )
        )
        spelled = bytes(chars[chars > 0].astype(np.uint8)).decode("ascii")
        assert spelled == word, f"slot {slot} spelled {spelled!r}, expected {word!r}"


def _controller_fixture() -> tuple[
    fhm.ControllerParams, jax.Array, jax.Array, tuple[jax.Array, jax.Array], jax.Array, int, float
]:
    """An oracle controller over two verbs, and the store it writes to.

    The controller weights are set by hand from the two verb signatures'
    own features, so the write verb opens the gate and the null verb
    closes it without any training.
    """
    floor = 0.5
    char_codes = fhm.random_unitary_codes(n_codes=128, n_bins=FIXTURE_BINS, seed=80)
    position_codes = fhm.random_unitary_codes(n_codes=8, n_bins=FIXTURE_BINS, seed=81)

    def signature(word: str) -> jax.Array:
        padded = list(word.encode("ascii")) + [0] * (8 - len(word))
        return fhm.word_signature(char_codes, position_codes, jnp.array([padded]))[0]

    write_sig = signature("gives")
    null_sig = signature("sees")

    def features(sig: jax.Array) -> jax.Array:
        flat = jnp.concatenate([sig.real, sig.imag], axis=-1)
        return flat / jnp.linalg.norm(flat)

    # Rows scaled so the matched verb saturates its own option through the
    # controller's unit-norm features
    weight = 100.0 * jnp.stack([features(write_sig), features(null_sig)])
    params = fhm.ControllerParams(weight=weight, bias=jnp.zeros(2, dtype=jnp.float32))

    subject_codes = fhm.random_unitary_codes(n_codes=8, n_bins=FIXTURE_BINS, seed=82)
    relation = fhm.random_unitary_codes(n_codes=1, n_bins=FIXTURE_BINS, seed=83)[0]
    values = fhm.random_unitary_codes(n_codes=12, n_bins=FIXTURE_BINS, seed=84)
    capacity = fhm.probe_presence_capacity(n_bins=FIXTURE_BINS, n_codes=12, floor=floor, seed=0)
    return params, write_sig, null_sig, (subject_codes, values), relation, capacity, floor


def test_oracle_controller_tracks_a_scripted_story() -> None:
    """The full event scan reproduces a scripted story's ground truth.

    Two creates, a decoy (null verb naming a wrong value), a replace, and
    a masked padding event. The query must read the replace's value, not
    the decoy's and not the superseded one. The untouched item must keep its
    value, and the padded item must remain absent.
    """
    params, write_sig, null_sig, books, relation, capacity, floor = _controller_fixture()
    subject_codes, values = books[0], books[1]

    verb_signatures = jnp.stack([write_sig, write_sig, null_sig, write_sig, write_sig])
    event_items = jnp.array([2, 3, 2, 2, 5])
    event_values = jnp.array([5, 7, 9, 4, 11])
    event_mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])

    def answer(query_item: int) -> jax.Array:
        return possession.track_story(
            params,
            verb_signatures,
            event_items,
            event_values,
            event_mask,
            jnp.asarray(query_item),
            subject_codes,
            relation,
            values,
            capacity,
            floor,
            hard=True,
        )

    replaced = answer(2)
    untouched = answer(3)
    padded = answer(5)

    assert int(replaced.argmax()) == 4
    assert float(replaced[4]) > floor
    assert float(replaced[9]) < floor  # the decoy never wrote
    assert float(replaced[5]) < floor  # the superseded value is gone
    assert int(untouched.argmax()) == 7
    assert float(padded.max()) < floor  # the padding event never wrote


def test_soft_story_gradient_reaches_the_controller() -> None:
    """Answer loss through the soft scan produces nonzero controller gradients.

    The soft path is the training path. The gate mixes into every write,
    the read is differentiable in the state, and the cross-entropy at the answer
    must therefore reach the selection weights.
    """
    _, write_sig, null_sig, books, relation, capacity, floor = _controller_fixture()
    subject_codes, values = books[0], books[1]
    trainable = fhm.init_controller(n_options=2, n_bins=FIXTURE_BINS, seed=1)

    verb_signatures = jnp.stack([write_sig, null_sig, write_sig])
    event_items = jnp.array([2, 2, 2])
    event_values = jnp.array([5, 9, 4])
    event_mask = jnp.array([1.0, 1.0, 1.0])

    def loss(p: fhm.ControllerParams) -> jax.Array:
        scores = possession.track_story(
            p,
            verb_signatures,
            event_items,
            event_values,
            event_mask,
            jnp.asarray(2),
            subject_codes,
            relation,
            values,
            capacity,
            floor,
            hard=False,
        )
        return -jax.nn.log_softmax(8.0 * scores)[4]

    grads = jax.grad(loss)(trainable)
    assert float(jnp.abs(grads.weight).max()) > 0.0
    assert float(jnp.abs(grads.bias).max()) > 0.0


def test_the_dictionary_executes_write_decisions_and_misses_unwritten_items() -> None:
    """A dictionary sets an item's holder on a write and ignores everything else."""
    events = (
        tasks.possession.PossessionEvent("has", 0, 7),
        tasks.possession.PossessionEvent("sees", 1, 7),
        tasks.possession.PossessionEvent("gives", 2, 7),
        tasks.possession.PossessionEvent("owns", 3, 8),
    )
    story = tasks.possession.PossessionStory(events, (0, 1, 2, 3), 7, 2)
    assert possession.dictionary_answer(story, [True, False, True, True]) == 2
    assert possession.dictionary_answer(story, [True, True, False, True]) == 1
    assert possession.dictionary_answer(story, [False, False, False, True]) is None


def test_with_the_oracle_gate_the_dictionary_answers_every_question() -> None:
    """FHM's oracle decisions, executed on a dictionary, are exact."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    oracle = _oracle_controller(model)
    cell = tasks.possession.EvalCell(name="d-check", depth=10, n_distract=9, n_stories=60, seed=85)
    stories = tasks.possession.eval_stories(cell, pools)
    budget = tasks.possession.max_events_for(cell.depth, cell.n_distract)
    assert possession.evaluate_dictionary(oracle, model, stories, budget) == 1.0


def test_reinforce_moves_the_gate_toward_writing_on_write_verbs() -> None:
    """A short REINFORCE run raises the write probability of write verbs above observe verbs."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    params = possession.train_reinforce_controller(
        pools, model, seed=0, n_steps=600, learning_rate=2e-2
    )
    verbs = tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
    words = jnp.asarray(
        [tasks.possession.encode_word(verb, tasks.possession.WORD_SPAN) for verb in verbs]
    )
    signatures = fhm.word_signature(model.char_codes, model.position_codes, words)
    gates = fhm.select_option(params, signatures, hard=False)[:, possession.WRITE_OPTION]
    write_mean = float(gates[: len(tasks.possession.WRITE_VERBS)].mean())
    observe_mean = float(gates[len(tasks.possession.WRITE_VERBS) :].mean())
    assert write_mean > observe_mean
    assert bool(jnp.isfinite(params.weight).all())


# --- Possession read against every person ---


def test_person_scores_at_the_story_people_are_the_story_people_scores() -> None:
    """The every-person readout is the restricted readout with nobody ruled out.

    On 20 training-regime stories, under the oracle gate and an untrained one, soft and hard,
    the scores at the story's people equal :func:`possession.story_people_scores` exactly.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    untrained = fhm.init_controller(n_options=2, n_bins=model.person_codes.shape[-1], seed=5)
    stream = tasks.possession.train_story_stream(pools, 3)
    for _ in range(20):
        story = possession.story_tensors(
            tasks.possession.event_view(next(stream), possession.TRAIN_EVENT_BUDGET)
        )
        for params in (_oracle_controller(model), untrained):
            for hard in (False, True):
                everyone = possession.person_scores(params, model, story, hard)
                assert everyone.shape == (tasks.possession.N_PEOPLE,)
                assert bool(
                    jnp.array_equal(
                        everyone[story.people],
                        possession.story_people_scores(params, model, story, hard),
                    )
                )


def test_with_the_oracle_gate_the_every_person_readout_answers_every_story() -> None:
    """Choosing among all twelve people, an oracle gate answers a deep held-out cell exactly."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    cell = tasks.possession.EvalCell(
        name="every-person-check", depth=10, n_distract=4, n_stories=100, seed=77
    )
    accuracy = possession.evaluate_possession_stories(
        _oracle_controller(model),
        model,
        tasks.possession.eval_stories(cell, pools),
        tasks.possession.max_events_for(cell.depth, cell.n_distract),
        every_person=True,
    )
    assert accuracy == 1.0


def test_a_short_every_person_run_separates_the_verb_types() -> None:
    """Two hundred steps of the every-person answer loss already separate the verbs."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)

    params, losses = possession.train_possession_controller(
        pools, model, seed=0, n_steps=200, every_person=True
    )

    verbs = tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
    words = jnp.asarray(
        [tasks.possession.encode_word(verb, tasks.possession.WORD_SPAN) for verb in verbs]
    )
    signatures = fhm.word_signature(model.char_codes, model.position_codes, words)
    gates = fhm.select_option(params, signatures, hard=False)[:, possession.WRITE_OPTION]
    set_gate = float(gates[: len(tasks.possession.WRITE_VERBS)].mean())
    observe_gate = float(gates[len(tasks.possession.WRITE_VERBS) :].mean())

    assert set_gate > observe_gate + 0.1
    assert all(np.isfinite(loss) for loss in losses)
    assert bool(jnp.isfinite(params.weight).all())


def test_the_every_person_readout_rejects_a_path_that_scores_only_the_story_people() -> None:
    """A scoring path that returns only four scores cannot serve the every-person readout."""
    pools = tasks.possession.build_concept_pools(seed=0)
    model = possession.build_possession_model(seed=0)
    with pytest.raises(ValueError, match="every person"):
        possession.train_possession_controller(
            pools,
            model,
            seed=0,
            n_steps=1,
            scores_fn=possession.story_people_scores,
            every_person=True,
        )
