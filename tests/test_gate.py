"""The gate (plan 3.3): p-value combination, t-test direction, clear-cut G1 cases."""
import numpy as np

from idew.gate import combine_p_values, loss_differences, one_sided_t_test, run_gate
from idew.simulations import generate_g1


def test_combine_p_values():
    assert combine_p_values([0.01, 0.02, 0.03]) == 0.04
    assert combine_p_values([0.4, 0.8, 0.9]) == 1.0


def test_t_test_direction():
    rng = np.random.default_rng(0)
    assert one_sided_t_test(rng.normal(1.0, 1.0, 200)) < 0.001   # c_hat clearly better
    assert one_sided_t_test(rng.normal(-1.0, 1.0, 200)) > 0.999  # c_hat clearly worse


def test_loss_differences_cover_every_point():
    X, y, F, _ = generate_g1(300, 0, h=1.0, tau=0.0, seed=1)
    d = loss_differences(X, F, y, False, n_folds=5, seed=0)
    assert d.shape == y.shape and np.all(np.isfinite(d))


def test_gate_switches_on_with_large_gain():
    """G1 with h = 1 and n = 2000: local weights gain 3.6 R^2 points, the gate must see it."""
    X, y, F, _ = generate_g1(2000, 0, h=1.0, tau=0.0, seed=2)
    use_local, p, p_values = run_gate(X, F, y, False, n_folds=5, n_repeats=3, level=0.05,
                                      seed=0)
    assert use_local and p < 0.05
    assert len(p_values) == 3 and p == min(1.0, 2 * sorted(p_values)[1])


def test_gate_is_reproducible():
    X, y, F, _ = generate_g1(500, 0, h=0.5, tau=0.0, seed=3)
    first = run_gate(X, F, y, False, 5, 3, 0.05, seed=7)
    second = run_gate(X, F, y, False, 5, 3, 0.05, seed=7)
    assert first == second
