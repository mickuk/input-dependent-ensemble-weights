"""Preprocessing, subsampling and outer splits (plan 4.3-4.4), on a small synthetic table."""
import numpy as np
import pandas as pd

from idew.data import make_preprocessor, outer_splits, prepare_split, subsample


def messy_table(n=300, seed=0):
    """Numeric and categorical columns with missing values, a constant and an empty column."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "number": rng.normal(size=n),
        "constant": np.ones(n),
        "empty": np.full(n, np.nan),
        "colour": rng.choice([f"c{i}" for i in range(30)], size=n).astype(object),
    })
    X.loc[::7, "number"] = np.nan
    X.loc[::5, "colour"] = np.nan
    y = X["number"].fillna(0).to_numpy() + rng.normal(size=n)
    return X, y


def test_preprocessing_output_is_clean():
    X, _ = messy_table()
    Z = make_preprocessor(X).fit_transform(X)
    assert np.isfinite(Z).all()
    assert np.all(Z.std(axis=0) > 0)       # constant and empty columns are gone
    assert Z.shape[1] == 1 + 20            # one numeric column + at most 20 one-hot columns


def test_prepare_split_standardizes_y_on_the_training_part():
    X, y = messy_table()
    train, test = np.arange(200), np.arange(200, 300)
    X_train, y_train, X_test, y_test = prepare_split(X, y, train, test, False)
    assert X_train.shape[1] == X_test.shape[1]
    assert np.isclose(y_train.mean(), 0) and np.isclose(y_train.std(), 1)
    assert not np.isclose(y_test.mean(), 0)  # test part uses the training statistics


def test_outer_splits_cover_every_point_once_per_seed():
    y = np.arange(103) % 2
    splits = list(outer_splits(y, True, n_folds=5, seeds=(0, 1)))
    assert [split_id for split_id, _, _ in splits] == list(range(10))
    for seed in range(2):
        tests = np.concatenate([test for _, _, test in splits[5 * seed:5 * seed + 5]])
        assert np.array_equal(np.sort(tests), np.arange(103))
    for _, train, test in splits:
        assert len(np.intersect1d(train, test)) == 0


def test_subsample_keeps_class_proportions():
    X = pd.DataFrame({"a": np.arange(5000)})
    y = (np.arange(5000) < 500).astype(int)  # 10% positives
    X_small, y_small = subsample(X, y, True, max_rows=1000, seed=0)
    assert len(y_small) == 1000 and y_small.mean() == 0.1
    assert np.array_equal(X_small["a"].to_numpy() < 500, y_small == 1)
