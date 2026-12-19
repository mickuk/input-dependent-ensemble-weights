"""Permuting the outer test labels changes no fitted object (plan 3.7).

y_test may only enter the losses of step 9. If any step used it, the predictions
or the gate decision would change after the labels of the test part are shuffled.
"""
import numpy as np

from idew.pipeline import run_split
from idew.simulations import generate_g2


def test_test_labels_do_not_affect_any_prediction():
    X, y, _ = generate_g2(260, d_noise=2, h=1.0, seed=0)
    X_train, y_train, X_test, y_test = X[:200], y[:200], X[200:], y[200:]
    shuffled = np.random.default_rng(1).permutation(y_test)

    results, predictions = run_split(X_train, y_train, X_test, y_test, False, seed=0)
    results_shuffled, predictions_shuffled = run_split(X_train, y_train, X_test, shuffled,
                                                       False, seed=0)

    assert predictions.keys() == predictions_shuffled.keys()
    for method, prediction in predictions.items():
        np.testing.assert_array_equal(prediction, predictions_shuffled[method], err_msg=method)
    for key in ["gate_on", "p_gate", "p_aa", "knn_qp_x_k", "knn_qp_x_lambda", "w0_linear"]:
        assert results[key] == results_shuffled[key], key
    assert results["loss_stacking"] != results_shuffled["loss_stacking"]  # losses do change
