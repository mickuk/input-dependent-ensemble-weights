# Input-Dependent Ensemble Weights

Research code for **When should ensemble weights depend on the input?**

For fixed base models, the best convex combination with input-dependent weights is the true regression function clipped to the range of the model predictions. This splits the advantage of a meta-model over global stacking into a gain from **local weights** (reweighting) and a gain from **extrapolation**. A cross-fitted **gate** decides, using the training data only, whether local weights should be switched on.

> Work in progress. Implemented: steps 1-9 of the pipeline with k-NN-QP as the explicit local method, simulation G1, the real-data experiment on 24 OpenML tasks and the RQ1 analysis. Planned: the competence forest with its controls, simulation G2 and the RQ2-RQ3 tests (functions that still raise `NotImplementedError`).

## Installation

Requires Python 3.10 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

or, in an existing environment:

```bash
python -m pip install -e ".[dev]"
```

Tests:

```bash
uv run python -m pytest -q
```

## Pipeline

One outer split runs steps 1-9 of the plan (Section 3.1). Steps 1-7 are the practical recipe and use the training part only; steps 8-9 are the study.

| Step | What | Code |
|---|---|---|
| 1 | Five base models, OOF and test predictions | `base_models.py` |
| 2 | Model range `[f_min, f_max]`, spread `D` | `combine.model_range` |
| 3 | Global stacking `w0`, `a(x)` | `combine.fit_global_stacking` |
| 4 | Meta-model `g_hat` on `[x, f]` | `combine.fit_meta_model` |
| 5 | Clipping `c_hat = clip(g_hat; f_min, f_max)` | `combine.clip_to_range` |
| 6-7 | Gate and decision | `gate.py` |
| 8 | Explicit local weights (k-NN-QP, competence forest) | `qp.py`, `competence.py`, `local_weights.py` |
| 9 | Evaluation: losses, `G_rew`, `G_ext` | `metrics.py` |

`pipeline.run_split()` runs these steps in order. All constants from the plan are in `config.py`.

## Repository layout

```text
src/idew/
  config.py         All constants from the plan (folds, seeds, grids, levels)
  data.py           OpenML tasks, subsampling, preprocessing, outer splits
  simulations.py    Generators G1 and G2, true gains
  base_models.py    Step 1: base models and stored predictions
  qp.py             Exact QP on the simplex (support enumeration + KKT)
  combine.py        Steps 2-5: range, global stacking, meta-model, clipping
  gate.py           Steps 6-7: cross-fitted gate, A/A test
  competence.py     Competence space z = (D, a, nu)
  local_weights.py  Step 8: k-NN-QP, competence forest, controls
  metrics.py        Step 9: losses and gains
  pipeline.py       run_split(): steps 1-9 for one split
tests/              QP vs cvxpy, lemma checks, rho vectors, no-leakage test
experiments/        exp_g1.py, exp_g2.py, exp_real.py, analysis.py
examples/           visual_demo.py: figures of the lemma and of simulation G1
report_build/       Tables and figures for the report, built from saved CSV files
report/             Final report and slides (PDF only)
docs/               Plan-to-code map, reproduction guide
```

## Visual demo

```bash
uv run python examples/visual_demo.py
```

Saves three figures to `outputs/figures/`: the lemma in 1D (model range, `c = clip(m)`, stacking `a`), the regions of simulation G1 (who is right where, and where local weights can gain), and true vs measured gains in G1.

## Experiments

| Script | What it does | Output |
|---|---|---|
| `experiments/exp_g1.py` | simulation G1: gains, gate and A/A test on the full grid of the plan | `outputs/final/g1/` |
| `experiments/exp_real.py` | 24 OpenML tasks x 10 outer splits: base models, steps 2-9 | `outputs/final/real/` |
| `experiments/analysis.py` | RQ1 tests and the "do no harm" check of the gate | `outputs/final/analysis/` |
| `report_build/make_figures.py` | figures for the report from the saved CSV files | `report_build/figures/` |

Implementation choices that the plan does not fix are listed in [`docs/implementation_notes.md`](docs/implementation_notes.md).

## Reproducing

`bash run_all.sh` runs everything and writes results to `outputs/final/`. See [`docs/reproduce.md`](docs/reproduce.md).
