"""Real datasets: download, subsample, preprocess, outer splits (plan 4.3-4.4)."""
import numpy as np
import openml
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from idew.config import CLASSIFICATION_TASKS, MAX_CATEGORIES, OPENML_CACHE


def load_task(task_id):
    """Download an OpenML task (or read it from openml_cache/).

    Returns X (DataFrame), y (array), is_classification and the dataset name.
    In classification y is 0/1: class 1 is the second class in sorted order.
    Categorical columns hold strings, with NaN for missing values.
    """
    openml.config.set_root_cache_directory(str(OPENML_CACHE))
    task = openml.tasks.get_task(task_id, download_splits=False)
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(target=task.target_name)

    keep = y.notna().to_numpy()  # drop rows without a label
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    is_classification = task_id in CLASSIFICATION_TASKS
    if is_classification:
        classes = sorted(str(c) for c in y.unique())
        if len(classes) != 2:
            raise ValueError(f"task {task_id}: expected two classes, got {classes}")
        y = (y.astype(str) == classes[1]).to_numpy(dtype=int)
    else:
        y = y.to_numpy(dtype=float)

    for column in categorical_columns(X):
        values = X[column].astype(object)
        X[column] = values.where(values.isna(), values.astype(str)).astype(object)
    return X, y, is_classification, dataset.name


def categorical_columns(X):
    """All non-numeric columns (category, string, bool)."""
    numeric = set(X.select_dtypes(include="number").columns)
    return [column for column in X.columns if column not in numeric]


def subsample(X, y, is_classification, max_rows, seed):
    """Subsample to at most `max_rows` rows; stratified in classification (plan 4.3)."""
    if len(y) <= max_rows:
        return X, y
    rows = np.arange(len(y))
    if is_classification:
        rows, _ = train_test_split(rows, train_size=max_rows, stratify=y, random_state=seed)
    else:
        rows = np.random.default_rng(seed).choice(rows, size=max_rows, replace=False)
    rows = np.sort(rows)
    return X.iloc[rows].reset_index(drop=True), y[rows]


def make_preprocessor(X):
    """Preprocessing that is fitted inside each training part (plan 4.3).

    Numeric: median imputation and standardization. Categorical: most frequent
    value and one-hot encoding with rare categories merged (at most 20 columns per
    feature). Empty columns are dropped by the imputers, constant columns at the end.
    """
    categorical = categorical_columns(X)
    numeric = [column for column in X.columns if column not in categorical]
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(max_categories=MAX_CATEGORIES, handle_unknown="infrequent_if_exist",
                      sparse_output=False),
    )
    columns = ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])
    return make_pipeline(columns, VarianceThreshold(threshold=0.0))


def outer_splits(y, is_classification, n_folds, seeds):
    """Yield (split_id, train_idx, test_idx): n_folds-fold CV repeated once per seed (plan 4.4).

    Stratified in classification. split_id runs 0, 1, ..., n_folds * len(seeds) - 1.
    """
    for seed in seeds:
        if is_classification:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        else:
            splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y)):
            yield seed * n_folds + fold, train, test


def prepare_split(X, y, train, test, is_classification):
    """Fit the preprocessing on the training part and apply it to both parts.

    In regression y is standardized with the mean and sd of the training part.
    Returns X_train, y_train, X_test, y_test as NumPy arrays.
    """
    preprocessor = make_preprocessor(X).fit(X.iloc[train])
    X_train = preprocessor.transform(X.iloc[train])
    X_test = preprocessor.transform(X.iloc[test])
    y_train, y_test = y[train], y[test]
    if not is_classification:
        mean, sd = y_train.mean(), y_train.std()
        y_train, y_test = (y_train - mean) / sd, (y_test - mean) / sd
    return X_train, y_train, X_test, y_test
