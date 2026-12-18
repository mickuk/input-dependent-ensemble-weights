"""Step 9: losses and gains (plan 3.2, 4.5)."""


def squared_loss(y, pred):
    """Mean squared error (regression) or Brier score (classification)."""
    raise NotImplementedError


def gains(y, a, c_hat, g_hat):
    """G_rew = L(a) - L(c_hat), G_ext = L(c_hat) - L(g_hat); they sum to L(a) - L(g_hat)."""
    raise NotImplementedError


def baseline_loss(y_train, y_test):
    """L0: loss of the constant prediction mean(y_train) on the test points."""
    raise NotImplementedError


def normalized_gain(gain, L0):
    """G / L0: increase in R^2 or in the Brier skill score."""
    raise NotImplementedError


def top_spread_share(y, a, c_hat, D, fraction):
    """Share of G_rew that falls on the `fraction` of points with the largest D(x)."""
    raise NotImplementedError


def effective_number_of_models(W):
    """1 / sum_j w_j^2 per row of W."""
    raise NotImplementedError
