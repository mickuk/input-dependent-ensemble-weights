"""Steps 6-7: the cross-fitted gate (plan 3.3)."""


def loss_differences(X, F, y, is_classification, n_folds, seed):
    """d_i = (y_i - a^(-k)(x_i))^2 - (y_i - c_hat^(-k)(x_i))^2 for one K-fold split."""
    raise NotImplementedError


def one_sided_t_test(d):
    """p-value of H0: E[d] <= 0 (one-sided t-test)."""
    raise NotImplementedError


def combine_p_values(p_values):
    """p = min(1, 2 * median(p_s)) (Meinshausen et al. 2009)."""
    raise NotImplementedError


def run_gate(X, F, y, is_classification, n_folds, n_repeats, level, seed):
    """Steps 6-7: return (use_local, p). use_local=True means output c_hat, else a."""
    raise NotImplementedError


def aa_test(X, F, y, is_classification, n_folds, n_repeats, seed):
    """A/A test: a replaced by a second c_hat with a different early-stopping seed.

    Here E[d] = 0 exactly; checks the level of the gate (plan 3.3).
    """
    raise NotImplementedError
