# Plan to code

Where each part of the plan (`proposal_en.tex`) is implemented. Status: done, or planned after the checkpoint.

| Plan | Content | Code | Status |
|---|---|---|---|
| 1.1 | Global stacking `w0` | `combine.fit_global_stacking` | done |
| 1.2 | Lemma: `c = clip(m; f_min, f_max)` | `combine.clip_to_range`, `tests/test_lemma.py` | done |
| 1.2 | Corollary (spread bound) | `tests/test_lemma.py` | done |
| 3.1 | Pipeline, steps 1-9 | `pipeline.run_split` | done |
| 3.1 step 1 | Base models, OOF predictions | `base_models.py` | done |
| 3.2 | `G_rew`, `G_ext`, normalized gain | `metrics.py`, `pipeline.run_split` (step 9) | done |
| 3.3 | Gate: `d_i`, t-test, `p = min(1, 2 median p_s)`, A/A test | `gate.py` | done |
| 3.4 | Competence space `z` | `competence.competence_space` | done |
| 3.5 | QP on the simplex | `qp.simplex_qp`, `tests/test_qp.py` | done |
| 3.5 | k-NN-QP in `x` and `z`, tuning of `k` and `lambda` | `local_weights.fit_predict_knn_qp` | done |
| 3.6, App. A | Competence forest, `rho_i` | `local_weights.py` (stubs), `tests/test_rho.py` | planned |
| 3.7 | Tests: QP vs cvxpy, lemma, no leakage | `tests/` | done (`rho` planned) |
| 4.1 | Methods, tuning grids | `config.py`, `pipeline.run_split` | done except the forest |
| 4.1 | Controls: shuffled errors, diagonal only | `local_weights.py` (stubs) | planned |
| 4.2, App. A | Simulation G1 | `simulations.py`, `experiments/exp_g1.py` | done |
| 4.2 | Simulation G2 | `simulations.generate_g2`, `experiments/exp_g2.py` | generator done, experiment planned |
| 4.3, App. B | Datasets, subsampling, preprocessing | `data.py`, `config.py` | done |
| 4.4 | Validation protocol (2 x 5-fold outer CV) | `data.outer_splits`, `experiments/exp_real.py` | done |
| 4.5 | Metrics | `metrics.py`, `pipeline.run_split` | done (log loss, AUC planned) |
| 4.6 | RQ1 tests, gate check (P4) | `experiments/analysis.py` | done |
| 4.6 | RQ2-RQ3 tests, Friedman, CD diagram | `experiments/analysis.py` | planned |
