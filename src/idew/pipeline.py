"""run_split(): steps 1-9 of the plan (Section 3.1) for one outer split, in order."""
import numpy as np

from idew import config
from idew.base_models import MODEL_NAMES, make_base_models, oof_and_test_predictions
from idew.combine import (
    best_single_model,
    clip_to_range,
    fit_global_stacking,
    fit_meta_model,
    model_range,
    predict_meta_model,
)
from idew.competence import competence_space
from idew.gate import aa_test, run_gate
from idew.local_weights import fit_predict_knn_qp
from idew.metrics import (
    baseline_loss,
    effective_number_of_models,
    gains,
    squared_loss,
    top_spread_gain,
)


def run_split(X_train, y_train, X_test, y_test, is_classification, seed, predictions=None,
              local=True):
    """Run the whole pipeline on one outer split.

    X_train and X_test are preprocessed matrices (data.prepare_split). `predictions`
    = (F_oof, F_test) reuses stored base-model predictions instead of step 1.
    `local=False` skips step 8 (explicit local weights).

    Returns (results, test_predictions): a dict of numbers for one CSV row and a
    dict method -> predictions on the test points. Losses and gains on the test
    part are the only place where y_test is used.
    """
    results = {}

    # 1. base models: OOF predictions on the training part, test predictions from refits
    if predictions is None:
        models = make_base_models(is_classification, seed)
        F_oof, F_test = oof_and_test_predictions(models, X_train, y_train, X_test,
                                                 is_classification, seed)
    else:
        F_oof, F_test = predictions

    # 2. model range and spread D(x)
    _, _, D_test = model_range(F_test)

    # 3. global stacking: one weight vector w0 for all points
    w0 = fit_global_stacking(F_oof, y_train)
    a_train, a_test = F_oof @ w0, F_test @ w0
    results |= {f"w0_{name}": weight for name, weight in zip(MODEL_NAMES, w0, strict=True)}

    # 4. meta-model g_hat on [x, f]: may leave the model range
    meta_model = fit_meta_model(X_train, F_oof, y_train, is_classification, seed)
    g_test = predict_meta_model(meta_model, X_test, F_test, is_classification)

    # 5. clipping: c_hat = clip(g_hat; f_min, f_max)
    c_test = clip_to_range(g_test, F_test)

    # 6. gate on the training part only, plus the A/A test of its level
    use_local, p_gate, p_gate_splits = run_gate(
        X_train, F_oof, y_train, is_classification, config.GATE_K, config.GATE_S,
        config.GATE_LEVEL, seed)
    p_aa, p_aa_splits = aa_test(X_train, F_oof, y_train, is_classification, config.GATE_K,
                                config.GATE_S, seed)
    results |= {"gate_on": bool(use_local), "p_gate": p_gate, "p_aa": p_aa,
                "aa_reject": bool(p_aa < config.GATE_LEVEL)}
    results |= {f"p_gate_{s + 1}": p for s, p in enumerate(p_gate_splits)}
    results |= {f"p_aa_{s + 1}": p for s, p in enumerate(p_aa_splits)}

    # 7. decision: c_hat if the gate shows a gain, otherwise global stacking
    gate_test = c_test if use_local else a_test

    test_predictions = {
        "best_single": F_test[:, best_single_model(F_oof, y_train)],
        "equal_weights": F_test.mean(axis=1),
        "stacking": a_test,
        "meta_model": g_test,
        "clipped": c_test,
        "gate": gate_test,
    }

    # 8. explicit local weights: k-NN-QP in the feature space x and in the space z
    if local:
        Z_train, Z_test = competence_space(X_train, F_oof, a_train, X_test, F_test, a_test)
        spaces = {"x": (X_train, X_test), "z": (Z_train, Z_test)}
        for space, (S_train, S_test) in spaces.items():
            prediction, W, (k, lam) = fit_predict_knn_qp(S_train, F_oof, y_train, S_test,
                                                         F_test, seed)
            test_predictions[f"knn_qp_{space}"] = prediction
            results |= {f"knn_qp_{space}_k": k, f"knn_qp_{space}_lambda": lam,
                        f"knn_qp_{space}_models": float(np.mean(effective_number_of_models(W)))}

    # 9. evaluation on the test part: losses, normalized gains over global stacking
    L0 = baseline_loss(y_train, y_test)
    results["L0"] = L0
    for j, name in enumerate(MODEL_NAMES):
        results[f"loss_model_{name}"] = squared_loss(y_test, F_test[:, j])
    loss_stacking = squared_loss(y_test, a_test)
    for name, prediction in test_predictions.items():
        results[f"loss_{name}"] = squared_loss(y_test, prediction)
        results[f"gain_{name}"] = (loss_stacking - results[f"loss_{name}"]) / L0
    measured = gains(y_test, a_test, c_test, g_test)
    results["G_rew"] = measured["G_rew"] / L0
    results["G_ext"] = measured["G_ext"] / L0
    # part of G_rew from the 20% of points with the largest spread (share = this / G_rew)
    results["G_rew_top_spread"] = top_spread_gain(y_test, a_test, c_test, D_test,
                                                  config.TOP_SPREAD_FRACTION) / L0
    return results, test_predictions
