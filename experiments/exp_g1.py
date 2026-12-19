"""Simulation G1: simulated experts (plan 4.2).

Grid from config.py: n x d_noise x h x tau. Methods: global stacking a, meta-model
g_hat, clipped meta-model c_hat and the gate; plus the A/A test. One CSV row per
repetition with true gains (for the fitted a) and measured gains, both in R^2 points.

Run (full plan: 500 reps for h = 0, 100 otherwise):
    uv run python experiments/exp_g1.py --output-dir outputs/final/g1
Quick run:
    uv run python experiments/exp_g1.py --reps 20 --output-dir outputs/quick/g1
"""
import argparse
import itertools
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from idew import config
from idew.combine import clip_to_range, fit_global_stacking, fit_meta_model, predict_meta_model
from idew.gate import aa_test, run_gate
from idew.metrics import baseline_loss, gains, squared_loss
from idew.simulations import G1_VAR_Y, generate_g1, true_gains


def run_one(setting_id, n, d_noise, h, tau, rep):
    """One repetition of one G1 setting; returns a dict (one CSV row)."""
    seed = 1_000_000 * setting_id + rep
    start = time.perf_counter()
    X, y, F, _ = generate_g1(n, d_noise, h, tau, seed=seed)
    X_test, y_test, F_test, m_test = generate_g1(config.N_TEST_SIM, d_noise, h, tau,
                                                 seed=seed + 500_000)

    # steps 3-5 on the training part, predictions on the test points
    a = F_test @ fit_global_stacking(F, y)
    meta_model = fit_meta_model(X, F, y, False, seed)
    g_hat = predict_meta_model(meta_model, X_test, F_test, False)
    c_hat = clip_to_range(g_hat, F_test)

    # steps 6-7: gate and A/A test, training part only
    use_local, p_gate, p_gate_splits = run_gate(X, F, y, False, config.GATE_K, config.GATE_S,
                                                config.GATE_LEVEL, seed)
    p_aa, p_aa_splits = aa_test(X, F, y, False, config.GATE_K, config.GATE_S, seed)
    final = c_hat if use_local else a

    # step 9: measured gains (normalized by L0) and true gains (normalized by Var(Y))
    L0 = baseline_loss(y, y_test)
    measured = gains(y_test, a, c_hat, g_hat)
    true = true_gains(m_test, F_test, a)
    single_p_values = {f"p_gate_{s + 1}": p for s, p in enumerate(p_gate_splits)}
    single_p_values |= {f"p_aa_{s + 1}": p for s, p in enumerate(p_aa_splits)}
    return {
        "n": n, "d_noise": d_noise, "h": h, "tau": tau, "rep": rep, "seed": seed,
        "Delta_rew": true["Delta_rew"] / G1_VAR_Y,
        "Delta_ext": true["Delta_ext"] / G1_VAR_Y,
        "G_rew": measured["G_rew"] / L0,
        "G_ext": measured["G_ext"] / L0,
        "G_gate": (squared_loss(y_test, a) - squared_loss(y_test, final)) / L0,
        "gate_on": bool(use_local),
        "p_gate": p_gate,
        "aa_reject": bool(p_aa < config.GATE_LEVEL),
        "p_aa": p_aa,
        **single_p_values,
        "seconds": time.perf_counter() - start,
    }


def make_jobs(reps):
    settings = itertools.product(config.G1_N, config.G1_D_NOISE, config.G1_H, config.G1_TAU)
    jobs = []
    for setting_id, (n, d_noise, h, tau) in enumerate(settings):
        n_reps = reps or (config.G1_REPS_H0 if h == 0 else config.G1_REPS)
        jobs += [(setting_id, n, d_noise, h, tau, rep) for rep in range(n_reps)]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=None, help="same number of reps everywhere")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", default="outputs/final/g1")
    args = parser.parse_args()

    jobs = make_jobs(args.reps)
    print(f"G1: {len(jobs)} runs")
    rows = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(run_one)(*job) for job in jobs)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "results.csv", index=False)
    summary = results.groupby(["n", "d_noise", "h", "tau"]).agg(
        reps=("rep", "size"),
        Delta_rew=("Delta_rew", "mean"), G_rew=("G_rew", "mean"),
        Delta_ext=("Delta_ext", "mean"), G_ext=("G_ext", "mean"),
        G_gate=("G_gate", "mean"),
        gate_on_rate=("gate_on", "mean"), aa_reject_rate=("aa_reject", "mean"),
    )
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary)
    print(f"saved {out / 'results.csv'}")


if __name__ == "__main__":
    main()
