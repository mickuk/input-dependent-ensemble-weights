"""Steps 2-5: model range, global stacking, meta-model, clipping (plan 3.1-3.2)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from idew.config import HGB_LEARNING_RATE, HGB_MAX_ITER
from idew.metrics import squared_loss
from idew.qp import simplex_qp


def model_range(F):
    """Return f_min, f_max and spread D = f_max - f_min per row (step 2).

    F has shape (n, M): one column per base model.
    """
    F = np.asarray(F, dtype=float)
    f_min = F.min(axis=1)
    f_max = F.max(axis=1)
    return f_min, f_max, f_max - f_min


def fit_global_stacking(F_oof, y):
    """Step 3: w0 = argmin over simplex of mean (y - F w)^2 (plan 1.1).

    On the simplex y - w^T f = w^T e with e = y 1 - f, so the loss equals
    w^T Q w with Q = mean(e e^T): the same QP as for local weights, with lam = 0.
    """
    F_oof = np.asarray(F_oof, dtype=float)
    y = np.asarray(y, dtype=float)
    E = y[:, None] - F_oof
    Q = E.T @ E / len(y)
    return simplex_qp(Q)


def fit_meta_model(X, F, y, is_classification, seed):
    """Step 4: gradient boosting g_hat on [x, f] (squared loss / log loss).

    This is stacking with passthrough: the meta-model sees the features and the
    base-model predictions. `seed` fixes the early-stopping validation split.
    """
    if is_classification:
        model = HistGradientBoostingClassifier(
            learning_rate=HGB_LEARNING_RATE, max_iter=HGB_MAX_ITER,
            early_stopping=True, random_state=seed,
        )
    else:
        model = HistGradientBoostingRegressor(
            learning_rate=HGB_LEARNING_RATE, max_iter=HGB_MAX_ITER,
            early_stopping=True, random_state=seed,
        )
    return model.fit(np.hstack([X, F]), y)


def predict_meta_model(model, X, F, is_classification):
    """g_hat(x): value in regression, probability of class 1 in classification."""
    Z = np.hstack([X, F])
    if is_classification:
        return model.predict_proba(Z)[:, 1]
    return model.predict(Z)


def clip_to_range(g, F):
    """Step 5: c_hat = clip(g; f_min, f_max).

    Inside the range g is kept; outside it is replaced by the nearer end.
    """
    f_min, f_max, _ = model_range(F)
    return np.clip(np.asarray(g, dtype=float), f_min, f_max)


def best_single_model(F_oof, y):
    """Index of the base model with the lowest OOF loss (baseline, plan 4.1)."""
    losses = [squared_loss(y, F_oof[:, j]) for j in range(F_oof.shape[1])]
    return int(np.argmin(losses))
