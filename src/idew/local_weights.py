"""Step 8: explicit local weights (plan 3.5-3.6, 4.1, Appendix A).

All methods solve the same QP at a query point x:

    w_hat(x) = argmin_{w in simplex} w^T Q_hat(x) w + lam ||w - w0||^2,
    Q_hat(x) = sum_i alpha_i(x) e_i e_i^T,   e_i = y_i 1 - f_i,

where alpha_i(x) >= 0 are neighbourhood weights that sum to one. k-NN-QP uses
alpha_i = 1/k on the k nearest training points (in the feature space x or in the
competence space z). The competence forest (planned after the checkpoint) will
take alpha_i(x) from shared leaves.
"""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

from idew.combine import fit_global_stacking
from idew.config import KNN_QP_NEIGHBORS, LAMBDAS, TUNE_FOLDS
from idew.qp import simplex_qp


def error_vectors(F, y):
    """e_i = y_i 1 - f_i: errors of all models at point i, shape (n, M)."""
    return np.asarray(y, dtype=float)[:, None] - np.asarray(F, dtype=float)


def local_Q(E, alpha):
    """Q_hat(x) = sum_i alpha_i(x) e_i e_i^T for one query point (alpha sums to one)."""
    return (E * alpha[:, None]).T @ E


def lambda_scale(E):
    """Mean of the diagonal of Q_hat on all training points: the mean MSE of the models.

    lambda in the tuning grid is relative to this number (plan 4.1).
    """
    return float(np.mean(E ** 2))


# --- k-NN-QP ------------------------------------------------------------------

def knn_neighbours(S_train, S_query, k):
    """Indices (n_query, k) of the k nearest training points in the space S (x or z)."""
    k = min(k, len(S_train))
    _, neighbours = NearestNeighbors(n_neighbors=k).fit(S_train).kneighbors(S_query)
    return neighbours


def knn_qp_weights(E_train, neighbours, w0, lam):
    """Local weights at each query point: the simplex QP on its neighbourhood.

    With alpha_i = 1/k on the k neighbours, Q_hat(x) is the mean of e_i e_i^T over
    them. `lam` is absolute (already multiplied by lambda_scale); lam = inf gives w0.
    """
    W = np.empty((len(neighbours), E_train.shape[1]))
    for t, rows in enumerate(neighbours):
        E = E_train[rows]
        W[t] = simplex_qp(E.T @ E / len(rows), w0, lam)
    return W


def tune_knn_qp(S, F, y, ks, lambdas, n_folds, seed):
    """Choose (k, lambda) by n_folds-fold CV on the OOF predictions (plan 4.1).

    lambda is relative to lambda_scale. lambda = inf (global stacking) is a single
    configuration whatever k is and wins ties, so tuning can switch locality off.
    Returns the best (k, lambda) and a dict configuration -> mean CV loss.
    """
    configs = [(max(ks), np.inf)] + [(k, lam) for k in ks for lam in lambdas
                                     if np.isfinite(lam)]
    squared_errors = {config: np.zeros(len(y)) for config in configs}
    for train, test in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(S):
        w0 = fit_global_stacking(F[train], y[train])
        E = error_vectors(F[train], y[train])
        scale = lambda_scale(E)
        neighbours = knn_neighbours(S[train], S[test], max(ks))
        for k, lam in configs:
            W = knn_qp_weights(E, neighbours[:, :k], w0, lam * scale)
            prediction = np.sum(W * F[test], axis=1)
            squared_errors[(k, lam)][test] = (y[test] - prediction) ** 2
    losses = {config: float(np.mean(errors)) for config, errors in squared_errors.items()}
    best = min(configs, key=lambda config: losses[config])
    return best, losses


def fit_predict_knn_qp(S_train, F_train, y_train, S_test, F_test, seed,
                       ks=KNN_QP_NEIGHBORS, lambdas=LAMBDAS, n_folds=TUNE_FOLDS):
    """k-NN-QP: tune (k, lambda) on the training part, then predict the test part.

    Returns the predictions, the weights W (n_test, M) and the chosen (k, lambda).
    """
    (k, lam), _ = tune_knn_qp(S_train, F_train, y_train, ks, lambdas, n_folds, seed)
    w0 = fit_global_stacking(F_train, y_train)
    E = error_vectors(F_train, y_train)
    W = knn_qp_weights(E, knn_neighbours(S_train, S_test, k), w0, lam * lambda_scale(E))
    return np.sum(W * F_test, axis=1), W, (k, lam)


# --- competence forest (after the checkpoint) ----------------------------------

def orthonormal_sum_zero_basis(M):
    """B in R^{M x (M-1)}: orthonormal columns whose entries sum to zero."""
    raise NotImplementedError


def rho_vectors(F, y, w0, lambda_s_factor):
    """rho_i = A^{-1}(t_i (r_i - theta^T t_i) - lambda_s theta) (Appendix A)."""
    raise NotImplementedError


def fit_competence_forest(S_train, rho, min_leaf, n_trees, sample_fraction, seed):
    """Multi-output regression forest on rho (sklearn), split variables x or [x, z]."""
    raise NotImplementedError


def forest_alphas(forest, S_train, S_query):
    """alpha_i(x) = mean over trees of 1{x_i in L_b(x)} / |L_b(x)|."""
    raise NotImplementedError


# --- controls (plan 4.1, after the checkpoint) -----------------------------------

def shuffled_errors(E, seed):
    """Control: permute e_i among training points before computing Q_hat."""
    raise NotImplementedError


def diagonal_only(Q):
    """Control: keep only the diagonal of Q_hat."""
    raise NotImplementedError
