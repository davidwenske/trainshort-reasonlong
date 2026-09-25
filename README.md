# Train Short, Reason Long

Code and results for *Train Short, Reason Long: Compositional Generalization via Frozen
Holographic Memory*. Every result the paper reports, except the Edge Transformer's published
scores, is written into `results/` by a command in this repository. The code uses the paper's
words for the same things: a story, a fact, a concept, a relation, a controller and its options.

## Setup

Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync                # CPU only
uv sync --extra cuda   # adds the CUDA build of JAX
```

FHM's runs on possession and CLUTRR, the capacity test, and NoRA's scoring run on a CPU. The
sequence models and NoRA's rule and constraint controllers were trained on one NVIDIA GPU, and
are slow without one.

## Data

Neither dataset is redistributed here. Each is fetched into `data/`, which git ignores, from
where its authors publish it.

```
uv run python src/run.py fetch-clutrr
uv run python src/run.py fetch-nora
```

- **CLUTRR** (Sinha, Sodhani, Dong, Pineau, and Hamilton, EMNLP-IJCNLP 2019), configuration
  `gen_train23_test2to10`: 9,074 training stories of two or three facts, 2,020 validation
  stories, and 1,146 test stories of two to ten facts. The fetch reads the three split files
  that the Hugging Face dataset `CLUTRR/v1` loads. Licensed CC BY-NC 4.0 by its authors
  ([github.com/facebookresearch/clutrr](https://github.com/facebookresearch/clutrr)).
- **NoRA** (Das, Khalid, Peñaloza, and Schockaert, NeurIPS 2025): the training split and the
  four held-out splits with ambiguous facts, Test-D, Test-W, Test-BL, and Test-OPEC. The paper
  compares against the Edge Transformer's published scores, so every command uses the rows the
  Edge Transformer's authors used: each file shuffled with seed 100 and cut to its first 12,000
  rows, which changes only the training split and Test-BL. Licensed CC BY-NC 2.0 by its authors
  ([huggingface.co/datasets/axd353/NoRA](https://huggingface.co/datasets/axd353/NoRA)).

## Reproduction

One command regenerates every file in `results/` except `timing.csv`. It runs every experiment
of the matrix, then NoRA's rules, constraints and scores at each of five seeds, then the guess
by recency and the capacity test. A full run takes many hours, so run it in the background with
a log:

```
PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 nohup uv run python src/run.py reproduce > reproduce.log 2>&1 &
```

Each part can also be run on its own:

| results file | written by | contents | in the paper |
|---|---|---|---|
| `training.csv` | `matrix --all` | one row per training run: experiment, stage, seed, learning rate, steps, best validation accuracy, parameter count, and whether the run fit its training regime | Sections 4.1, 4.2, 4.4; Appendix C |
| `runs.csv` | `matrix --all` | one row per evaluated cell and metric for every run | Figures 2 and 3; Tables 2 and 5; Sections 4.1, 4.2, 4.4, 4.5 |
| `nora/seed-<n>/rules.txt`, `round-<k>.txt` | `nora-rules <n>` | the rules the seed's controllers keep, after the last round and after each round | Section 4.3 |
| `nora/seed-<n>/constraints.txt` | `nora-constraints <n>` | the constraints the seed's controller keeps | Section 4.3 |
| `nora_scores.csv` | `nora-score <n>` | per seed and split: questions, exact matches, wrong answers with an extra or a missing relation, the hard questions and their exact matches, and the numbers of rules and constraints | Table 1 |
| `nora_scores_sets.csv` | `nora-score <n> --store sets` | the same scores with a Python set holding each story's facts in the store's place | Section 4.5 |
| `reference.csv` | `reference` | the guess by recency on every possession cell and on the validation stories | Section 4.1 |
| `capacity.csv` | `capacity` | each codebook's computed capacity beside the capacity a probe finds at three seeds | Appendix B.1 |
| `timing.csv` | `timing` | each sequence model's time per training step over 500 steps | Appendix C.4 |

`matrix` names each experiment `task/model`, for example `possession/fhm` or
`clutrr-label/transformer`. `matrix --list` prints the names, `matrix --dry-run --all` shows the
plan, and `matrix --status` reports progress. A run already recorded in `training.csv` is
skipped, so an interrupted run continues where it stopped.

In `runs.csv`, the metric `restricted` is the restricted readout and `unrestricted` the
unrestricted one. The metric `dictionary` is a dictionary executing the trained controller's
decisions in the store's place. REINFORCE's rows hold its validation accuracy under the metric
`validation`.

**Figures.** `tools/figures.py` draws Figures 2 and 3 from `results/runs.csv`:

```
PYTHONPATH=src uv run --group figures python tools/figures.py
```

**Checking a reproduction.** A rerun on a GPU does not repeat the recorded numbers bit for bit.
Two GPU runs at the same seed can differ in the last digits of their parameters, and on CLUTRR's
count that difference grows over training. On a CPU, FHM's runs at the same seed repeat exactly.
The NoRA results were recorded with `PYTHONHASHSEED=0`, with the controllers trained on the GPU
and the splits scored on the CPU (`JAX_PLATFORMS=cpu`). `timing.csv` holds the times measured on
the reference machine, and a rerun measures the machine it runs on.

**Run times.** On the reference machine, an 8-core CPU with one NVIDIA RTX 5080, an FHM run on
possession takes about 3 minutes with its evaluation, a run on CLUTRR's count takes 24 seconds,
and NoRA's rules take 58 to 80 minutes per seed. At the measured time per step, the text
transformer's 40,000 steps take about 90 minutes, and every other reported sequence-model run
takes between 6 and 29 minutes.

## Tests and checks

```
uv run pytest -m "not slow"    # the fast tests
uv run pytest                  # adds the slow end-to-end tests
```

Tests that need a dataset are skipped until it has been fetched. The suite runs on a CPU. The
fused-attention test runs only on a GPU, with the CUDA extra installed:
`JAX_PLATFORMS=cuda uv run pytest tests/test_baselines.py`.

The code is held to four checks:

```
uv run ruff check .                  # lint
uv run ruff format --check .         # formatting
uv run basedpyright                  # types, in strict mode
uv run vulture src tools/figures.py  # unused code
```

## Layout

| path | contents |
|---|---|
| `src/fhm.py` | binding, powers, cosine scores, capacity, the store's edit, and the controller |
| `src/tasks/` | the possession story generator and the CLUTRR loader, each giving FHM's view and the sequence models' views |
| `src/train_eval/` | FHM's training and evaluation on possession and CLUTRR, the dictionary that stands in for the store, and REINFORCE |
| `src/baselines/` | the transformer, DeltaNet, and the LSTM |
| `src/experiments/` | the registry of experiments, their runners, the results files' reader and writer, `matrix`, the guess by recency, the capacity test, and the timing |
| `src/nora/` | NoRA: the loader, the fact store, the if-part lister, the rule and constraint controllers, the solver, and the scoring |
| `src/run.py` | the command-line entry point for every command above |
| `tools/` | the figure script, and the script that wrote the baseline tests' reference outputs |
| `tests/` | the tests |

## Mappings

| In the paper | Section | Built in |
|---|---|---|
| Binding, superposition, and powers | 2.1 | `src/fhm.py` |
| The store and its edit | 2.2 | `src/fhm.py` (`write_value`) |
| The controllers | 2.3 | `src/fhm.py` (`select_option`) |
| The count scan and the relation scan | 2.4, Appendix B.2 | `src/train_eval/clutrr.py` |
| Rules, constraints, and versions of a story | 2.5 | `src/nora/rule_controllers.py`, `src/nora/constraint_controller.py`, `src/nora/solve.py` |
| Possession | 3.1, 4.1 | `src/tasks/possession.py`, `src/train_eval/possession.py` |
| CLUTRR | 3.2, 4.2 | `src/tasks/clutrr.py`, `src/train_eval/clutrr.py` |
| NoRA | 3.3, 4.3 | `src/nora/` |
| Symbolic execution: the dictionary, the Python set, REINFORCE | 3.4, 4.5, Appendix C.3 | `src/train_eval/`, `src/nora/store.py` |
| The sequence models and their protocol | 3.5, Appendix C.2 | `src/baselines/`, `src/experiments/baseline_runners.py`, `src/experiments/registry.py` |
| Invariant ablations | 4.4 | `src/experiments/ablation_runners.py` |
| Capacity | Appendix B.1 | `src/fhm.py`, `src/experiments/capacity.py` |
| Two-ended filing and the if-part's key | Appendix B.3 | `src/nora/fact_store.py`, `src/nora/rule_controllers.py` |

NoRA's codes are drawn from seeds fixed by the names in `src/nora/codes.py`. Those names are
kept as the reported runs had them, since changing one would change every code drawn under it.

## License and citation

The code and results are released under the Apache License 2.0; see `LICENSE` and `NOTICE`. The
datasets are licensed separately by their authors, as stated above.

```bibtex
@misc{trainshort2026,
  title  = {Train Short, Reason Long: Compositional Generalization via Frozen Holographic Memory},
  author = {Wenske, David},
  year   = {2026},
  note   = {Preprint},
  url    = {https://openreview.net/forum?id=VrvIHCHtRw}
}
```
