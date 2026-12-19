# Implementation notes

Choices that the plan does not fix, and simplifications. Each should be mentioned in the report.

## Data and base models

- **Preprocessing** is fitted once on each outer training part (`data.prepare_split`). The out-of-fold predictions inside that part reuse it. It uses only label-free statistics (medians, means, standard deviations, categories), so no labels leak into the OOF predictions.
- **Columns:** OpenML's `ignore` attributes are dropped by `get_data`, so some datasets have fewer features than the OpenML metadata in Appendix B (e.g. `wave_energy`: 36 instead of 48).
- **Classes:** in classification, class 1 is the second class label in sorted order. The Brier score is symmetric, so this choice does not change any result.
- **Base models:** settings that the plan does not name are scikit-learn defaults (e.g. the random forest uses all features at each split in regression). k-NN and the logistic model choose their hyperparameter by Brier score (classification) or MSE (regression). Technical limits: MLP `max_iter = 500` (early stopping ends sooner), logistic `max_iter = 2000`.
- **Known deprecation:** scikit-learn 1.10 deprecates `Cs` in `LogisticRegressionCV` in favour of `alphas`; it is kept so that the code matches the computed results.

## Meta-model and gate

- **Meta-model:** histogram gradient boosting with early stopping (10% validation split). Its seed is the outer split id.
- **Gate:** K = 5 folds, S = 3 fold splits with seeds `seed`, `seed + 1`, `seed + 2`. Every single p-value is stored (`p_gate_1..3`) next to the combined one.
- **A/A test:** the second meta-model differs only in its seed (`+ 10000`), which changes the early-stopping split.

## k-NN-QP

- **Tuning:** grid `k in {50, 100, 200}` x `lambda in {0.01, 0.1, 1}`, plus `lambda = inf` (global stacking) as one configuration, i.e. 10 configurations, tuned by 3-fold CV on the OOF predictions. Ties go to `lambda = inf`.
- **Inside the tuning folds:** `w0` and the scale of `lambda` come from the fold's training points. The space `z` is computed once on the whole training part, so its coordinate `a(x)` uses `w0` fitted on all training points (a negligible shortcut).
- **Neighbourhoods:** `k` is capped at the number of available training points.

## Metrics and analysis

- **Concentration of the gain:** each row stores `G_rew_top_spread`, the part of `G_rew` from the 20% of test points with the largest spread. The share `G_rew_top_spread / G_rew` is computed per dataset, from means over splits, and only where `G_rew > 0`; a share of a negative gain has no meaning.
- **Nadeau-Bengio test:** J = 10 outer splits, `n_test / n_train` from the data (0.25 for 5-fold CV).

## Speed

- **QP:** `qp.simplex_qp` tries supports from the largest to the smallest. Optimal local weights usually use most models, so this is about 35 times faster than the opposite order; the result is the same, because any KKT point of this convex problem is optimal.
