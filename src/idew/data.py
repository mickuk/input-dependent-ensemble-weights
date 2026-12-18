"""Real datasets: download, subsample, preprocess, outer splits (plan 4.3-4.4)."""


def load_task(task_id):
    """Download an OpenML task and return (X, y, is_classification).

    X is a DataFrame (may contain categorical columns and missing values).
    """
    raise NotImplementedError


def subsample(X, y, is_classification, max_rows, seed):
    """Subsample to at most `max_rows` rows; stratified in classification (plan 4.3)."""
    raise NotImplementedError


def make_preprocessor(X):
    """Preprocessing fitted inside each training part (plan 4.3).

    Median / most-frequent imputation, standardization of numeric features,
    one-hot encoding with rare categories merged (max 20 per feature),
    removal of empty and constant columns.
    """
    raise NotImplementedError


def outer_splits(y, is_classification, n_folds, seeds):
    """Yield (split_id, train_idx, test_idx) for 5-fold CV repeated with each seed."""
    raise NotImplementedError
