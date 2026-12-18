"""Step 1: five base models, OOF predictions and test predictions (plan 3.1, 4.4).

Predictions are computed once per outer split and saved to outputs/preds/*.npz,
then reused by every combination method.
"""


def make_base_models(is_classification, seed):
    """Return a dict name -> unfitted estimator (in a pipeline with the preprocessor).

    ridge / logistic, k-NN, random forest, histogram gradient boosting, MLP.
    Settings from config.py.
    """
    raise NotImplementedError


def predict_column(model, X, is_classification):
    """Prediction of one model: value in regression, P(class 1) in classification."""
    raise NotImplementedError


def oof_and_test_predictions(models, X_train, y_train, X_test, is_classification, seed):
    """F_oof (n_train, M) from 5-fold CV and F_test (n_test, M) from models refit on all train."""
    raise NotImplementedError


def save_predictions(path, F_oof, F_test, y_train, y_test, train_idx, test_idx):
    """Store predictions of one outer split as .npz."""
    raise NotImplementedError


def load_predictions(path):
    """Load what save_predictions stored, as a dict."""
    raise NotImplementedError
