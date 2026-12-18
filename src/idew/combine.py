"""Steps 2-5: model range, global stacking, meta-model, clipping (plan 3.1-3.2)."""
import numpy as np


def model_range(F):
    """Return f_min, f_max and spread D = f_max - f_min per row (step 2).

    F has shape (n, M): one column per base model.
    """
    F = np.asarray(F, dtype=float)
    f_min = F.min(axis=1)
    f_max = F.max(axis=1)
    return f_min, f_max, f_max - f_min


def fit_global_stacking(F_oof, y):
    """Step 3: w0 = argmin over simplex of mean (y - F w)^2 (plan 1.1). Uses qp.simplex_qp."""
    raise NotImplementedError


def fit_meta_model(X, F, y, is_classification, seed):
    """Step 4: gradient boosting g_hat on [x, f] (squared loss / log loss)."""
    raise NotImplementedError


def predict_meta_model(model, X, F, is_classification):
    """g_hat(x): value in regression, probability in classification."""
    raise NotImplementedError


def clip_to_range(g, F):
    """Step 5: c_hat = clip(g; f_min, f_max).

    Inside the range g is kept; outside it is replaced by the nearer end.
    """
    f_min, f_max, _ = model_range(F)
    return np.clip(np.asarray(g, dtype=float), f_min, f_max)


def best_single_model(F_oof, y):
    """Index of the base model with the lowest OOF loss (baseline, plan 4.1)."""
    raise NotImplementedError
