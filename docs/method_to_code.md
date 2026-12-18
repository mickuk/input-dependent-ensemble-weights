# Plan to code

Where each part of the plan (`proposal_en.tex`) is implemented.

| Plan | Content | Code |
|---|---|---|
| 1.1 | Global stacking `w0` | `combine.fit_global_stacking` |
| 1.2 | Lemma: `c = clip(m; f_min, f_max)` | `combine.clip_to_range`, `tests/test_lemma.py` |
| 1.2 | Corollary (spread bound) | `tests/test_lemma.py` |
| 3.1 | Pipeline, steps 1-9 | `pipeline.run_split` |
| 3.1 step 1 | Base models, OOF predictions | `base_models.py` |
| 3.2 | `G_rew`, `G_ext`, normalized gain | `metrics.py` |
| 3.3 | Gate: `d_i`, t-test, `p = min(1, 2 median p_s)`, A/A test | `gate.py` |
| 3.4 | Competence space `z` | `competence.py` |
| 3.5 | QP on the simplex, k-NN-QP | `qp.py`, `local_weights.py` |
| 3.6, App. A | Competence forest, `rho_i` | `local_weights.py`, `tests/test_rho.py` |
| 3.7 | Tests | `tests/` |
| 4.1 | Methods, tuning grids, controls | `config.py`, `local_weights.py` |
| 4.2, App. A | Simulations G1, G2 | `simulations.py`, `experiments/exp_g1.py`, `experiments/exp_g2.py` |
| 4.3, App. B | Datasets, preprocessing | `data.py`, `config.py` |
| 4.4 | Validation protocol | `data.outer_splits`, `experiments/exp_real.py` |
| 4.5 | Metrics | `metrics.py` |
| 4.6 | Statistical analysis | `experiments/analysis.py` |
