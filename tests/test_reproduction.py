"""An end-to-end training test for the possession result.

The test trains from scratch on short stories and checks longer held-out ones: the
possession controller's verb split and its accuracy on the six reproduction cells.
"""

import jax.numpy as jnp
import pytest

import fhm
import tasks.possession
import train_eval.possession

# Six cells of the reported grid, from the shallowest and smallest to the deepest and largest.
REPRODUCTION_CELLS = ("d2-i5", "d10-i5", "d40-i5", "d2-i60", "d20-i60", "d40-i100")


@pytest.mark.slow
def test_trained_controller_reproduces_the_gated_grid() -> None:
    """Check that the trained controller splits the verbs and is exact on the reproduction cells.

    Every write verb selects the write option and no observe verb does, and each of the
    six cells scores 100%.
    """
    pools = tasks.possession.build_concept_pools(seed=0)
    model = train_eval.possession.build_possession_model(seed=0)
    params, _ = train_eval.possession.train_possession_controller(pools, model, seed=0)

    words = jnp.asarray(
        [
            tasks.possession.encode_word(verb, tasks.possession.WORD_SPAN)
            for verb in tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS
        ]
    )
    signatures = fhm.word_signature(model.char_codes, model.position_codes, words)
    chosen = fhm.select_option(params, signatures, hard=True).argmax(axis=-1)
    learned = {
        verb: int(option)
        for verb, option in zip(
            tasks.possession.WRITE_VERBS + tasks.possession.OBSERVE_VERBS, chosen, strict=True
        )
    }
    for verb in tasks.possession.WRITE_VERBS:
        assert learned[verb] == train_eval.possession.WRITE_OPTION, (
            f"set verb {verb!r} mapped to {learned[verb]}"
        )
    for verb in tasks.possession.OBSERVE_VERBS:
        assert learned[verb] != train_eval.possession.WRITE_OPTION, (
            f"observe verb {verb!r} mapped to {learned[verb]}"
        )

    report: dict[str, float] = {}
    for cell in tasks.possession.POSSESSION_GRID_CELLS:
        if cell.name in REPRODUCTION_CELLS:
            report[cell.name] = train_eval.possession.evaluate_possession_stories(
                params,
                model,
                tasks.possession.eval_stories(cell, pools),
                tasks.possession.max_events_for(cell.depth, cell.n_distract),
            )
    assert len(report) == len(REPRODUCTION_CELLS)
    assert all(accuracy == 1.0 for accuracy in report.values()), report
