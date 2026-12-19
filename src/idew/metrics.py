"""Step 9: losses and gains (plan 3.2, 4.5)."""
import numpy as np


def squared_loss(y, pred):
    """Mean squared error (regression) or Brier score (classification, pred = P(y=1))."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return float(np.mean((y - pred) ** 2))


def gains(y, a, c_hat, g_hat):
    """G_rew = L(a) - L(c_hat), G_ext = L(c_hat) - L(g_hat) (plan 3.2).

    By construction G_rew + G_ext = L(a) - L(g_hat).
    """
    loss_a = squared_loss(y, a)
    loss_c = squared_loss(y, c_hat)
    loss_g = squared_loss(y, g_hat)
    return {"G_rew": loss_a - loss_c, "G_ext": loss_c - loss_g}


def baseline_loss(y_train, y_test):
    """L0: loss of the constant prediction mean(y_train) on the test points."""
    constant = np.mean(y_train)
    return squared_loss(y_test, np.full(len(y_test), constant))


def normalized_gain(gain, L0):
    """G / L0: increase in R^2 (regression) or in the Brier skill score (classification)."""
    return gain / L0


def top_spread_gain(y, a, c_hat, D, fraction):
    """Part of G_rew that comes from the `fraction` of points with the largest D(x).

    Same units as G_rew (sum of the pointwise gains on those points divided by the
    number of all points), so top_spread_gain / G_rew is the share of plan 4.5.
    """
    y, a, c_hat, D = (np.asarray(v, dtype=float) for v in (y, a, c_hat, D))
    pointwise_gain = (y - a) ** 2 - (y - c_hat) ** 2
    n_top = int(np.ceil(fraction * len(D)))
    top = np.argsort(-D, kind="stable")[:n_top]
    return float(pointwise_gain[top].sum() / len(D))


def top_spread_share(y, a, c_hat, D, fraction):
    """Share of G_rew that falls on the `fraction` of points with the largest D(x) (plan 4.5).

    Meaningful only when G_rew > 0; returns nan when the total gain is zero.
    """
    y, a, c_hat = (np.asarray(v, dtype=float) for v in (y, a, c_hat))
    total = np.mean((y - a) ** 2 - (y - c_hat) ** 2)
    if total == 0:
        return float("nan")
    return top_spread_gain(y, a, c_hat, D, fraction) / total


def effective_number_of_models(W):
    """1 / sum_j w_j^2 for each row of the weight matrix W (n, M)."""
    W = np.asarray(W, dtype=float)
    return 1.0 / np.sum(W ** 2, axis=1)
