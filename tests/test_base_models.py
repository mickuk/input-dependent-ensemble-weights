"""Step 1: shapes and ranges of the base-model predictions, and their storage."""
import numpy as np
import pytest

from idew.base_models import (
    MODEL_NAMES,
    load_predictions,
    make_base_models,
    oof_and_test_predictions,
    save_predictions,
)


@pytest.mark.parametrize("is_classification", [False, True])
def test_predictions_have_one_column_per_model(is_classification):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(250, 4))
    signal = X[:, 0] - X[:, 1] ** 2
    y = (signal > np.median(signal)).astype(int) if is_classification else signal
    models = make_base_models(is_classification, seed=0)
    assert tuple(models) == MODEL_NAMES
    F_oof, F_test = oof_and_test_predictions(models, X[:200], y[:200], X[200:],
                                             is_classification, seed=0)
    assert F_oof.shape == (200, 5) and F_test.shape == (50, 5)
    assert np.isfinite(F_oof).all() and np.isfinite(F_test).all()
    if is_classification:
        assert F_oof.min() >= 0 and F_oof.max() <= 1


def test_save_and_load_predictions(tmp_path):
    rng = np.random.default_rng(1)
    F_oof, F_test, y_train, y_test = rng.normal(size=(10, 5)), rng.normal(size=(4, 5)), \
        rng.normal(size=10), rng.normal(size=4)
    path = tmp_path / "preds" / "task1_split0.npz"
    save_predictions(path, F_oof, F_test, y_train, y_test)
    stored = load_predictions(path)
    np.testing.assert_array_equal(stored["F_oof"], F_oof)
    np.testing.assert_array_equal(stored["F_test"], F_test)
    assert tuple(stored["names"]) == MODEL_NAMES
