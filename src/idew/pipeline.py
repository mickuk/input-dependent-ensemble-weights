"""run_split(): steps 1-9 of the plan (Section 3.1) for one outer split, in order."""


def run_split(X_train, y_train, X_test, y_test, is_classification, seed, F_oof=None, F_test=None):
    """Run the whole pipeline on one split and return a dict of results.

    F_oof / F_test can be passed in (saved base predictions, or the G1 experts).
    """
    # 1. base models: OOF and test predictions           (base_models.py)
    # 2. model range f_min, f_max, spread D               (combine.model_range)
    # 3. global stacking w0 -> a(x)                       (combine.fit_global_stacking)
    # 4. meta-model g_hat on [x, f]                       (combine.fit_meta_model)
    # 5. clipping c_hat = clip(g_hat; f_min, f_max)       (combine.clip_to_range)
    # 6. gate on the training part                        (gate.run_gate)
    # 7. decision: c_hat if gate passes, else a
    # 8. explicit local weights: k-NN-QP in x/z, forest-x/xz, controls (local_weights.py)
    # 9. evaluation on test: losses, G_rew, G_ext, ...    (metrics.py)
    raise NotImplementedError
