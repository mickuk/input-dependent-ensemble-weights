"""Step 1: five base models, OOF predictions and test predictions (plan 3.1, 4.4).

Predictions are computed once per outer split, stored as .npz files and reused
by every combination method. The inputs are preprocessed matrices (data.py).
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from idew import config

MODEL_NAMES = ("linear", "knn", "random_forest", "boosting", "mlp")


def make_base_models(is_classification, seed):
    """Return a dict name -> unfitted estimator, in the order of MODEL_NAMES (plan 4.4).

    The linear model and k-NN choose their hyperparameter inside each fit; the forest,
    boosting and the perceptron have fixed settings (the last two with early stopping).
    """
    k_grid = {"n_neighbors": list(config.KNN_NEIGHBORS)}
    if is_classification:
        return {
            "linear": LogisticRegressionCV(Cs=config.LOGREG_CS, scoring="neg_brier_score",
                                           max_iter=config.LOGREG_MAX_ITER),
            "knn": GridSearchCV(KNeighborsClassifier(), k_grid, cv=3, scoring="neg_brier_score"),
            "random_forest": RandomForestClassifier(n_estimators=config.RF_N_TREES,
                                                    random_state=seed, n_jobs=1),
            "boosting": HistGradientBoostingClassifier(
                learning_rate=config.HGB_LEARNING_RATE, max_iter=config.HGB_MAX_ITER,
                early_stopping=True, random_state=seed),
            "mlp": MLPClassifier(hidden_layer_sizes=config.MLP_HIDDEN, early_stopping=True,
                                 max_iter=config.MLP_MAX_ITER, random_state=seed),
        }
    return {
        "linear": RidgeCV(alphas=config.RIDGE_ALPHAS),
        "knn": GridSearchCV(KNeighborsRegressor(), k_grid, cv=3,
                            scoring="neg_mean_squared_error"),
        "random_forest": RandomForestRegressor(n_estimators=config.RF_N_TREES,
                                               random_state=seed, n_jobs=1),
        "boosting": HistGradientBoostingRegressor(
            learning_rate=config.HGB_LEARNING_RATE, max_iter=config.HGB_MAX_ITER,
            early_stopping=True, random_state=seed),
        "mlp": MLPRegressor(hidden_layer_sizes=config.MLP_HIDDEN, early_stopping=True,
                            max_iter=config.MLP_MAX_ITER, random_state=seed),
    }


def predict_column(model, X, is_classification):
    """Prediction of one fitted model: value in regression, P(class 1) in classification."""
    if is_classification:
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def oof_and_test_predictions(models, X_train, y_train, X_test, is_classification, seed):
    """F_oof (n_train, M) from 5-fold CV and F_test (n_test, M) from models refit on all train.

    All models use the same folds, so every OOF prediction comes from a model that
    has not seen the point.
    """
    if is_classification:
        folds = StratifiedKFold(n_splits=config.OOF_FOLDS, shuffle=True, random_state=seed)
    else:
        folds = KFold(n_splits=config.OOF_FOLDS, shuffle=True, random_state=seed)
    method = "predict_proba" if is_classification else "predict"

    F_oof = np.zeros((len(y_train), len(models)))
    F_test = np.zeros((len(X_test), len(models)))
    for j, model in enumerate(models.values()):
        oof = cross_val_predict(model, X_train, y_train, cv=folds, method=method)
        F_oof[:, j] = oof[:, 1] if is_classification else oof
        refit = clone(model).fit(X_train, y_train)
        F_test[:, j] = predict_column(refit, X_test, is_classification)
    return F_oof, F_test


def save_predictions(path, F_oof, F_test, y_train, y_test):
    """Store the predictions of one outer split as .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, F_oof=F_oof, F_test=F_test, y_train=y_train, y_test=y_test,
                        names=np.array(MODEL_NAMES))


def load_predictions(path):
    """Load what save_predictions stored, as a dict of arrays."""
    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files}
