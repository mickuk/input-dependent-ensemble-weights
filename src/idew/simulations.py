"""Simulation generators G1 and G2 with true gains (plan 4.2, Appendix A)."""
import numpy as np

from idew.combine import clip_to_range
from idew.config import G1_DELTA, NOISE_SD

# Var(Y) in G1: Var(sin(pi x1)) + Var(x2) + noise variance = 1/2 + 1/3 + 1/4 (Appendix A)
G1_VAR_Y = 0.5 + 1.0 / 3.0 + NOISE_SD ** 2


# --- G1: simulated experts --------------------------------------------------

def g1_true_m(X):
    """m(x) = sin(pi x1) + x2."""
    return np.sin(np.pi * X[:, 0]) + X[:, 1]


def g1_experts(X, h, tau, delta=G1_DELTA):
    """Three experts with prescribed errors: f_j = m + (1 - u) b_j + tau u.

    s = sign(x1), u = 1{x2 > 0}, b1 = delta (1 + h s), b2 = -delta (1 - h s), b3 = 1.5 delta.
    Where u = 1 all experts agree (all off by tau); where u = 0 they disagree.
    Returns F of shape (n, 3).
    """
    m = g1_true_m(X)
    s = np.sign(X[:, 0])
    u = (X[:, 1] > 0).astype(float)
    biases = [delta * (1 + h * s), -delta * (1 - h * s), np.full(len(X), 1.5 * delta)]
    return np.column_stack([m + (1 - u) * b + tau * u for b in biases])


def generate_g1(n, d_noise, h, tau, seed):
    """x ~ U[-1, 1]^(2 + d_noise), y = m(x) + N(0, 0.5^2). Returns X, y, F, m."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2 + d_noise))
    m = g1_true_m(X)
    y = m + rng.normal(0.0, NOISE_SD, size=n)
    F = g1_experts(X, h, tau)
    return X, y, F, m


def g1_delta_rew_closed_form(h, delta=G1_DELTA):
    """Delta_rew for the best fixed weights, in R^2 points (Appendix A).

    Delta_rew = 1/2 delta^2 * 2.25 h^2 / ((6.25 + h^2) Var(Y)).
    """
    return 0.5 * delta ** 2 * 2.25 * h ** 2 / ((6.25 + h ** 2) * G1_VAR_Y)


def g1_delta_ext_closed_form(tau):
    """Delta_ext in R^2 points: half of the points are off by tau (Appendix A)."""
    return 0.5 * tau ** 2 / G1_VAR_Y


# --- G2: trained models -------------------------------------------------------

def g2_true_m(X, h):
    """m(x) = x1 + x2 + h 1{x1 > 0} 3 sin(2 x1) x2."""
    x1, x2 = X[:, 0], X[:, 1]
    return x1 + x2 + h * (x1 > 0) * 3.0 * np.sin(2.0 * x1) * x2


def generate_g2(n, d_noise, h, seed):
    """x ~ N(0, I_(2 + d_noise)), y = m(x) + N(0, 0.5^2). Returns X, y, m.

    Base models are fitted on these data as on real data (base_models.py).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2 + d_noise))
    m = g2_true_m(X, h)
    y = m + rng.normal(0.0, NOISE_SD, size=n)
    return X, y, m


# --- true gains ---------------------------------------------------------------

def true_gains(m, F, a):
    """True gains on test points, where m(x) is known (plan 1.2).

    c = clip(m; f_min, f_max) is the best local weighting.
    gamma(x) = (m - a)^2 - (m - c)^2 is the pointwise gain from local weights,
    Delta_rew = mean(gamma) = R(a) - R(c) and Delta_ext = mean((m - c)^2) = R(c) - R(m).
    Values are in the units of the loss; divide by Var(Y) for R^2 points.
    """
    c = clip_to_range(m, F)
    gamma = (m - a) ** 2 - (m - c) ** 2
    return {
        "Delta_rew": float(np.mean(gamma)),
        "Delta_ext": float(np.mean((m - c) ** 2)),
        "gamma": gamma,
        "c": c,
    }
