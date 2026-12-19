"""Statistical analysis (plan 4.6). Reads CSV files only, fits no models.

Implemented for the checkpoint:
  RQ1  per dataset: one-sided t-tests with the Nadeau-Bengio correction for G_rew > 0
       and G_ext > 0, Holm over the datasets; over datasets: the median of the
       normalized G_rew with a bootstrap 95% interval and a two-sided Wilcoxon test.
  P4   "do no harm": per dataset, is the gate significantly worse than global stacking?
       Plus its worst result and the upper 95% bound for its loss increase.
  Gate the A/A rejection rate on real data.
Planned after the checkpoint: RQ2 and RQ3 tests (Wilcoxon, Friedman, CD diagram).

Run:  uv run python experiments/analysis.py --input-dir outputs/final
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LEVEL = 0.05


def nadeau_bengio_t_test(differences, n_train, n_test, alternative="greater"):
    """Corrected resampled t-test over J outer splits (Nadeau and Bengio 2003).

    The training parts of the splits overlap, so the variance of the mean is taken
    as (1/J + n_test/n_train) s^2 instead of s^2 / J. Returns (t, p).
    """
    d = np.asarray(differences, dtype=float)
    J = len(d)
    if np.all(d == 0):  # e.g. the gate never switched on: no evidence either way
        return 0.0, 1.0
    standard_error = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    if standard_error == 0:  # the same non-zero difference in every split
        t = np.inf * np.sign(d.mean())
    else:
        t = d.mean() / standard_error
    if alternative == "greater":
        p = stats.t.sf(t, df=J - 1)
    elif alternative == "less":
        p = stats.t.cdf(t, df=J - 1)
    else:
        p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def nadeau_bengio_upper_bound(differences, n_train, n_test, level=LEVEL):
    """One-sided upper (1 - level) confidence bound for the mean, with the corrected variance."""
    d = np.asarray(differences, dtype=float)
    J = len(d)
    standard_error = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    return float(d.mean() + stats.t.ppf(1 - level, df=J - 1) * standard_error)


def holm(p_values):
    """Holm-adjusted p-values: reject where the adjusted p-value is below the level."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty(len(p))
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running_max = max(running_max, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running_max
    return adjusted


def bootstrap_median_interval(values, n_boot=10_000, seed=0):
    """Percentile bootstrap 95% interval for the median (resampling datasets)."""
    values = np.asarray(values, dtype=float)
    samples = np.random.default_rng(seed).choice(values, size=(n_boot, len(values)))
    return np.percentile(np.median(samples, axis=1), [2.5, 97.5])


def per_dataset_tests(results):
    """RQ1 and P4 on every dataset. Gains are normalized; the table shows points (x100)."""
    rows = []
    for (kind, dataset), part in results.groupby(["kind", "dataset"]):
        n_train, n_test = part["n_train"].mean(), part["n_test"].mean()
        loss_increase_gate = -part["gain_gate"]
        rows.append({
            "kind": kind, "dataset": dataset, "splits": len(part),
            "G_rew": 100 * part["G_rew"].mean(), "G_rew_sd": 100 * part["G_rew"].std(),
            "p_rew": nadeau_bengio_t_test(part["G_rew"], n_train, n_test)[1],
            "G_ext": 100 * part["G_ext"].mean(), "G_ext_sd": 100 * part["G_ext"].std(),
            "p_ext": nadeau_bengio_t_test(part["G_ext"], n_train, n_test)[1],
            "gate_on": int(part["gate_on"].sum()),
            "gate_gain": 100 * part["gain_gate"].mean(),
            "gate_worst": 100 * part["gain_gate"].min(),
            "p_gate_worse": nadeau_bengio_t_test(loss_increase_gate, n_train, n_test)[1],
            "gate_harm_bound": 100 * nadeau_bengio_upper_bound(loss_increase_gate, n_train,
                                                               n_test),
        })
    table = pd.DataFrame(rows)
    for test in ["p_rew", "p_ext", "p_gate_worse"]:
        table[f"{test}_holm"] = holm(table[test])
    return table


def summary_lines(results, table):
    """Plain-text summary of RQ1, the gate and the A/A test."""
    n = len(table)
    lines = [f"{n} datasets, {len(results)} outer splits", ""]
    lines.append("RQ1: normalized gain from local weights G_rew (points, median over datasets)")
    for kind, part in [("all", table), *table.groupby("kind")]:
        values = part["G_rew"].to_numpy()
        low, high = bootstrap_median_interval(values)
        wilcoxon_p = stats.wilcoxon(values).pvalue if len(values) > 1 else float("nan")
        lines.append(f"  {kind:15s} median {np.median(values):6.2f}  95% CI [{low:5.2f}, "
                     f"{high:5.2f}]  Wilcoxon p = {wilcoxon_p:.3f}  (n = {len(values)})")

    n_rew = int((table["p_rew_holm"] < LEVEL).sum())
    n_ext = int((table["p_ext_holm"] < LEVEL).sum())
    verdict = "supported" if n_rew < n / 2 else "refuted"
    lines.append(f"  G_rew significantly > 0 (Nadeau-Bengio, Holm): {n_rew} of {n} datasets "
                 f"(P1, fewer than half: {verdict})")
    lines.append(f"  G_ext significantly > 0: {n_ext} of {n} datasets")
    lines.append("")

    n_worse = int((table["p_gate_worse_holm"] < LEVEL).sum())
    worst = table["gate_worst"].min()
    bound = table["gate_harm_bound"].max()
    on, aa = int(results["gate_on"].sum()), int(results["aa_reject"].sum())
    lines.append("Gate (P4: never significantly worse than global stacking)")
    lines.append(f"  significantly worse (Holm): {n_worse} of {n} datasets")
    lines.append(f"  worst single split: {worst:.2f} points; largest upper 95% bound for the "
                 f"loss increase: {bound:.2f} points")
    lines.append(f"  switched on in {on} of {len(results)} splits")
    lines.append(f"  A/A test rejection rate: {aa / len(results):.3f} ({aa} of {len(results)})")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="outputs/final")
    args = parser.parse_args()
    results = pd.read_csv(Path(args.input_dir) / "real" / "results.csv")
    out = Path(args.input_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    table = per_dataset_tests(results)
    table.to_csv(out / "rq1_datasets.csv", index=False)
    lines = summary_lines(results, table)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.precision", 3):
        print(table.drop(columns=["p_rew", "p_ext", "p_gate_worse"]))
    print(f"saved {out / 'rq1_datasets.csv'} and {out / 'summary.txt'}")


if __name__ == "__main__":
    main()
