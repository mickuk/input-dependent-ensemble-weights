"""All constants from the plan in one place.

Every number used by the code should come from here, so that the code can be
checked against the plan line by line. Section numbers refer to proposal_en.tex.
Settings marked "technical" are not in the plan; they only make the fits run.
"""
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Validation protocol (plan 4.4) -----------------------------------------
OUTER_FOLDS = 5                 # 5-fold outer CV ...
OUTER_SEEDS = (0, 1)            # ... repeated twice -> 10 outer splits
OOF_FOLDS = 5                   # step 1: out-of-fold predictions on the training part
TUNE_FOLDS = 3                  # tuning of combination methods (plan 4.1)

# --- Data (plan 4.3, Appendix B) --------------------------------------------
MAX_ROWS = 10_000               # subsample larger datasets (stratified in classification)
MAX_CATEGORIES = 20             # one-hot: rare categories merged above this
DATA_SEED = 0
OPENML_CACHE = REPO_ROOT / "openml_cache"            # downloaded datasets (not in git)
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "preds"    # stored base-model predictions

REGRESSION_TASKS = (            # OpenML-CTR23
    361234, 361235, 361236, 361237, 361241, 361242,
    361244, 361247, 361249, 361251, 361252, 361253,
)
CLASSIFICATION_TASKS = (        # OpenML-CC18, binary
    3, 31, 43, 219, 3021, 3902, 7592, 9952, 9957, 9978, 10093, 14952,
)

# --- Base models (plan 3.1 step 1, 4.4) -------------------------------------
RIDGE_ALPHAS = np.logspace(-3, 3, 13)   # RidgeCV
LOGREG_CS = 10                          # LogisticRegressionCV
KNN_NEIGHBORS = (5, 15, 50)             # chosen by 3-fold CV inside each fit
RF_N_TREES = 300
HGB_LEARNING_RATE = 0.1
HGB_MAX_ITER = 500                      # with early stopping
MLP_HIDDEN = (64, 64)                   # with early stopping
MLP_MAX_ITER = 500                      # technical: upper bound, early stopping ends sooner
LOGREG_MAX_ITER = 2000                  # technical: lbfgs iterations

# --- Gate (plan 3.3) --------------------------------------------------------
GATE_K = 5                      # folds
GATE_S = 3                      # repetitions of the fold split
GATE_LEVEL = 0.05               # p = min(1, 2 * median_s p_s) < 0.05 -> output c_hat

# --- Competence space z (plan 3.4) ------------------------------------------
NU_NEIGHBORS = 10               # atypicality: mean distance to 10 nearest training points

# --- Local weights: QP, k-NN-QP, competence forest (plan 3.5, 3.6, 4.1) -----
LAMBDAS = (0.01, 0.1, 1.0, np.inf)      # relative to mean diag of Q_hat; inf = global stacking
KNN_QP_NEIGHBORS = (50, 100, 200)
FOREST_MIN_LEAF = (20, 50, 100)
FOREST_N_TREES = 200
FOREST_SAMPLE_FRACTION = 0.5            # bootstrap samples of half the data size
LAMBDA_S_FACTOR = 0.01                  # ridge penalty for rho_i (Appendix A)

# --- Metrics (plan 4.5) -----------------------------------------------------
TOP_SPREAD_FRACTION = 0.2       # share of G_rew on the 20% of points with largest D(x)

# --- Simulations (plan 4.2, Appendix A) -------------------------------------
N_TEST_SIM = 10_000
NOISE_SD = 0.5

G1_DELTA = 0.5
G1_N = (500, 2000)
G1_D_NOISE = (0, 20)
G1_H = (0.0, 0.5, 1.0)
G1_TAU = (0.0, 1.0)
G1_REPS_H0 = 500                # h = 0: false alarms of the gate and A/A test
G1_REPS = 100                   # other settings

G2_N = (1000, 4000)
G2_D_NOISE = (0, 20)
G2_H = (0.0, 1.0)
G2_REPS = 10

# --- Statistics (plan 4.6) --------------------------------------------------
TEST_LEVEL = 0.05               # Holm correction within each family
