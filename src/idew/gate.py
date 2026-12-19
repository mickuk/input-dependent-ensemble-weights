"""Steps 6-7: the cross-fitted gate (plan 3.3).

On the training part only: K-fold split; on each fold fit global stacking a and
the clipped meta-model c_hat on the other folds and record on the held-out fold

    d_i = (y_i - a(x_i))^2 - (y_i - c_hat(x_i))^2      (d_i > 0: c_hat was better)

One-sided t-test of H0: E[d] <= 0; S fold splits combined by p = min(1, 2 median p_s).
"""
import numpy as np
from scipy import stats
from sklearn.model_selection import KFold, StratifiedKFold

from idew.combine import clip_to_range, fit_global_stacking, fit_meta_model, predict_meta_model


def make_folds(y, is_classification, n_folds, seed):
    """List of (train_idx, test_idx); stratified in classification."""
    if is_classification:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def cross_fitted_predictions(X, F, y, is_classification, folds, meta_seed):
    """Held-out predictions a^(-k)(x_i) and c_hat^(-k)(x_i) for every training point."""
    a = np.zeros(len(y))
    c_hat = np.zeros(len(y))
    for train, test in folds:
        w0 = fit_global_stacking(F[train], y[train])
        a[test] = F[test] @ w0
        model = fit_meta_model(X[train], F[train], y[train], is_classification, meta_seed)
        g_hat = predict_meta_model(model, X[test], F[test], is_classification)
        c_hat[test] = clip_to_range(g_hat, F[test])
    return a, c_hat


def loss_differences(X, F, y, is_classification, n_folds, seed):
    """d_i = (y_i - a^(-k)(x_i))^2 - (y_i - c_hat^(-k)(x_i))^2 for one K-fold split."""
    folds = make_folds(y, is_classification, n_folds, seed)
    a, c_hat = cross_fitted_predictions(X, F, y, is_classification, folds, meta_seed=seed)
    return (y - a) ** 2 - (y - c_hat) ** 2


def one_sided_t_test(d):
    """p-value of H0: E[d] <= 0 against E[d] > 0."""
    if np.allclose(d, d[0]):  # constant differences: the t statistic is undefined
        return 0.0 if d[0] > 0 else 1.0
    return float(stats.ttest_1samp(d, 0.0, alternative="greater").pvalue)


def combine_p_values(p_values):
    """p = min(1, 2 * median(p_s)) (Meinshausen et al. 2009)."""
    return float(min(1.0, 2.0 * np.median(p_values)))


def run_gate(X, F, y, is_classification, n_folds, n_repeats, level, seed):
    """Steps 6-7: return (use_local, p, p_values).

    use_local = True means the final method outputs c_hat (7a), otherwise a (7b).
    p_values are the p-values of the single fold splits, p is their combination.
    """
    p_values = [
        one_sided_t_test(loss_differences(X, F, y, is_classification, n_folds, seed + s))
        for s in range(n_repeats)
    ]
    p = combine_p_values(p_values)
    return p < level, p, p_values


def aa_test(X, F, y, is_classification, n_folds, n_repeats, seed):
    """A/A test: a is replaced by a second c_hat that differs only in the meta-model seed.

    Here E[d] = 0 exactly, so H0 is true and the rejection rate estimates the level
    of the gate (plan 3.3). Returns the combined p-value and the single p-values.
    """
    p_values = []
    for s in range(n_repeats):
        folds = make_folds(y, is_classification, n_folds, seed + s)
        _, c_first = cross_fitted_predictions(X, F, y, is_classification, folds, seed + s)
        _, c_second = cross_fitted_predictions(X, F, y, is_classification, folds,
                                               seed + s + 10_000)
        d = (y - c_second) ** 2 - (y - c_first) ** 2
        p_values.append(one_sided_t_test(d))
    return combine_p_values(p_values), p_values
