"""Numerical checks of the lemma, the corollary and the gain identity (plan 1.2, 3.2)."""
import numpy as np

from idew.combine import clip_to_range, model_range
from idew.metrics import gains, squared_loss


def random_setting(seed, n=300, M=4):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, M))
    m = rng.normal(scale=2.0, size=n)  # often outside the model range
    return rng, F, m


def lemma_weights(F, c):
    """Weights from the proof of the lemma: argmax model gets (c - f_min) / D, argmin the rest."""
    n, M = F.shape
    f_min, _, D = model_range(F)
    W = np.zeros((n, M))
    rows = np.arange(n)
    share_max = np.divide(c - f_min, D, out=np.zeros(n), where=D > 0)
    W[rows, F.argmin(axis=1)] += 1.0 - share_max
    W[rows, F.argmax(axis=1)] += share_max
    return W


def test_model_range():
    F = np.array([[1.0, 3.0, 2.0], [5.0, 5.0, 5.0]])
    f_min, f_max, D = model_range(F)
    np.testing.assert_array_equal(f_min, [1.0, 5.0])
    np.testing.assert_array_equal(f_max, [3.0, 5.0])
    np.testing.assert_array_equal(D, [2.0, 0.0])


def test_clip_is_best_convex_combination():
    """For every point no simplex weights get closer to m than clip(m; f_min, f_max)."""
    rng, F, m = random_setting(0)
    c = clip_to_range(m, F)
    best_distance = np.abs(m - c)
    for _ in range(2000):
        W = rng.dirichlet(np.ones(F.shape[1]), size=F.shape[0])
        combination = np.sum(W * F, axis=1)
        assert np.all(np.abs(m - combination) >= best_distance - 1e-12)


def test_clip_is_attained_by_simplex_weights():
    """The lemma's two-model weights lie on the simplex and give exactly c."""
    _, F, m = random_setting(1)
    c = clip_to_range(m, F)
    W = lemma_weights(F, c)
    assert np.all(W >= 0)
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.sum(W * F, axis=1), c)


def test_spread_bound():
    """0 <= gamma(x) <= D (D + 2 dist(m, range)) (Corollary 1), for any fixed weights."""
    rng, F, m = random_setting(2)
    w0 = rng.dirichlet(np.ones(F.shape[1]))
    a = F @ w0
    c = clip_to_range(m, F)
    _, _, D = model_range(F)
    gamma = (m - a) ** 2 - (m - c) ** 2
    distance = np.abs(m - c)
    assert np.all(gamma >= -1e-12)
    assert np.all(gamma <= D * (D + 2 * distance) + 1e-12)


def test_gain_identity():
    """G_rew + G_ext = L(a) - L(g_hat)."""
    rng = np.random.default_rng(3)
    y, a, c_hat, g_hat = rng.normal(size=(4, 500))
    result = gains(y, a, c_hat, g_hat)
    expected = squared_loss(y, a) - squared_loss(y, g_hat)
    assert np.isclose(result["G_rew"] + result["G_ext"], expected)
