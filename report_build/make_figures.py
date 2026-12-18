"""Build report figures from saved CSV files (no model fitting).

Run:  uv run python report_build/make_figures.py --input-dir outputs/final
Output: report_build/figures/*.pdf (and .png for a quick look).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

OUT = Path("report_build/figures")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}.pdf")


def rate_with_interval(flags):
    """Share of True values with a 95% Clopper-Pearson interval (plan 4.6)."""
    k, n = int(np.sum(flags)), len(flags)
    low, high = proportion_confint(k, n, alpha=0.05, method="beta")
    return k / n, low, high


def figure_g1_gate(results):
    """How often the gate switches local weights on in G1, and the A/A rejection rate."""
    groups = list(results.groupby(["n", "d_noise"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, tau in zip(axes[:2], [0.0, 1.0], strict=True):
        for i, ((n, d_noise), group) in enumerate(groups):
            part = group[group["tau"] == tau]
            hs = sorted(part["h"].unique())
            stats = [rate_with_interval(part.loc[part["h"] == h, "gate_on"]) for h in hs]
            rate = np.array([s[0] for s in stats])
            err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
            shift = (i - (len(groups) - 1) / 2) * 0.02
            ax.errorbar(np.array(hs) + shift, rate, yerr=err, marker="o", capsize=3,
                        label=f"n={n}, d_noise={d_noise}")
        ax.axhline(0.05, color="black", ls=":", lw=1, label="level 0.05")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("$h$ (0: no gain from local weights)")
        ax.set_title(f"gate switch-on rate, tau = {tau:g}")
    axes[0].set_ylabel("share of repetitions")
    axes[0].legend(fontsize=7)

    labels, stats = [], []
    for (n, d_noise), group in groups:
        labels.append(f"n={n}\nd={d_noise}")
        stats.append(rate_with_interval(group["aa_reject"]))
    rate = np.array([s[0] for s in stats])
    err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
    axes[2].errorbar(range(len(labels)), rate, yerr=err, fmt="o", capsize=3)
    axes[2].axhline(0.05, color="black", ls=":", lw=1)
    axes[2].set_xticks(range(len(labels)), labels)
    axes[2].set_ylim(-0.005, max(0.12, float(err[1].max() + rate.max()) + 0.01))
    axes[2].set_title("A/A test rejection rate (all h, tau)")
    fig.suptitle("Simulation G1: decisions of the gate (95% Clopper-Pearson intervals)", y=1.02)
    save(fig, "g1_gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="outputs/final")
    args = parser.parse_args()
    g1 = Path(args.input_dir) / "g1" / "results.csv"
    if g1.exists():
        figure_g1_gate(pd.read_csv(g1))


if __name__ == "__main__":
    main()
