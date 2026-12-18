"""Step 8: explicit local weights (plan 3.5-3.6, 4.1, Appendix A)."""


def error_vectors(F, y):
    """e_i = y_i 1 - f_i, shape (n, M)."""
    raise NotImplementedError


def local_Q(E, alpha):
    """Q_hat(x) = sum_i alpha_i(x) e_i e_i^T."""
    raise NotImplementedError


def lambda_scale(E):
    """Mean of the diagonal of Q_hat on all training points; lambda is relative to it."""
    raise NotImplementedError


def predict_local_weights(alphas, E, F_query, w0, lam):
    """For each query point solve the QP and return (weights, predictions w^T f)."""
    raise NotImplementedError


# --- k-NN-QP ------------------------------------------------------------------

def knn_alphas(S_train, S_query, k):
    """alpha_i(x) = 1/k for the k nearest neighbours in the space S (x or z)."""
    raise NotImplementedError


# --- competence forest ----------------------------------------------------------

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


# --- controls (plan 4.1) -----------------------------------------------------

def shuffled_errors(E, seed):
    """Control: permute e_i among training points before computing Q_hat."""
    raise NotImplementedError


def diagonal_only(Q):
    """Control: keep only the diagonal of Q_hat."""
    raise NotImplementedError


def tune_local_method(fit_predict, grid, F_oof, y, n_folds, seed):
    """Choose a configuration by 3-fold CV on the OOF predictions (plan 4.1)."""
    raise NotImplementedError
