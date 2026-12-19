"""Build report figures from saved CSV files (no model fitting).

Run:  uv run python report_build/make_figures.py --input-dir outputs/final
Reads <input-dir>/g1/results.csv and <input-dir>/real/results.csv, whichever exist.
Output: report_build/figures/*.pdf (and .png for a quick look).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

OUT = Path("report_build/figures")
GRAY, BLUE, GREEN, ORANGE = "0.6", "tab:blue", "tab:green", "tab:orange"
KIND_COLORS = {"regression": "tab:blue", "classification": "tab:orange"}
METHODS = {  # column suffix -> label, in the order shown
    "best_single": "best single model",
    "equal_weights": "equal weights",
    "meta_model": "meta-model $\\hat g$ (unconstrained)",
    "clipped": "clipped meta-model $\\hat c$",
    "gate": "gate: $\\hat c$ or stacking",
    "knn_qp_x": "k-NN-QP in $x$",
    "knn_qp_z": "k-NN-QP in $z$",
}
H_LABELS = {0.0: "no local gain\n(h = 0)", 0.5: "small local gain\n(h = 0.5)",
            1.0: "large local gain\n(h = 1)"}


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


def as_error_bars(stats):
    """Rates and the (2, n) array of distances to the interval ends, for errorbar()."""
    rate = np.array([s[0] for s in stats])
    return rate, np.array([rate - [s[1] for s in stats], [s[2] for s in stats] - rate])


# --- simulation G1 ------------------------------------------------------------------

def figure_g1_gate(results):
    """Gate decisions in G1: switch-on rate, test gain of three strategies, A/A level."""
    results = results.copy()
    for column in ["Delta_rew", "G_rew", "G_gate"]:
        results[column] *= 100  # R^2 points
    hs = sorted(results["h"].unique())
    positions = np.arange(len(hs))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    groups = list(results.groupby(["n", "d_noise"]))
    for i, ((n, d_noise), group) in enumerate(groups):
        rate, err = as_error_bars([rate_with_interval(group.loc[group["h"] == h, "gate_on"])
                                   for h in hs])
        shift = (i - (len(groups) - 1) / 2) * 0.06
        ax.errorbar(positions + shift, rate, yerr=err, marker="o", capsize=3,
                    label=f"n = {n}, {d_noise} noise features")
    no_gain = results[results["h"] == 0]
    ax.text(0.02, 0.97, f"h = 0: switched on in {int(no_gain['gate_on'].sum())} of "
            f"{len(no_gain)} runs, including the\n{int((no_gain['tau'] > 0).sum())} runs with "
            "a gain from extrapolation (τ = 1)", transform=ax.transAxes, fontsize=8, va="top")
    ax.axhline(0.05, color="black", ls=":", lw=1, label="5%")
    ax.set_xticks(positions, [H_LABELS.get(h, f"h = {h:g}") for h in hs])
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("share of runs with local weights switched on")
    ax.set_title("(a) How often the gate switches local weights on (τ = 0 and 1 pooled)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.88))

    strategies = [("Delta_rew", "true gain of local weights $\\Delta_{rew}$", GRAY),
                  ("G_rew", "always use $\\hat c$", BLUE),
                  ("G_gate", "gate: $\\hat c$ or stacking", GREEN)]
    for ax, n, letter in zip([axes[0, 1], axes[1, 0]], sorted(results["n"].unique()), "bc",
                             strict=True):
        part = results[results["n"] == n]
        for j, (column, label, color) in enumerate(strategies):
            means = [part.loc[part["h"] == h, column].mean() for h in hs]
            drawn = ax.bar(positions + (j - 1) * 0.27, means, width=0.27, color=color,
                           label=label)
            ax.bar_label(drawn, fmt="%.2f", padding=2, fontsize=7)
        ax.text(0.02, 0.62, f"worst single run:\nalways $\\hat c$: {part['G_rew'].min():.2f}\n"
                f"gate: {part['G_gate'].min():.2f}", transform=ax.transAxes, fontsize=8)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(positions, [H_LABELS.get(h, f"h = {h:g}") for h in hs])
        ax.set_ylabel("test gain over global stacking ($R^2$ points)")
        ax.set_title(f"({letter}) Mean test gain over global stacking, n = {n}")
        ax.legend(fontsize=8, loc="upper left")
        ax.margins(y=0.2)

    ax = axes[1, 1]
    labels, combined, single = [], [], []
    for (n, d_noise), group in groups:
        labels.append(f"n = {n}\n{d_noise} noise")
        combined.append(rate_with_interval(group["aa_reject"]))
        if "p_aa_1" in group:
            single.append(rate_with_interval(group["p_aa_1"] < 0.05))
    rate, err = as_error_bars(combined)
    ax.errorbar(np.arange(len(labels)) - 0.08, rate, yerr=err, fmt="o", capsize=3,
                label="gate test: p = min(1, 2 median of 3 p-values)")
    if single:
        rate, err = as_error_bars(single)
        ax.errorbar(np.arange(len(labels)) + 0.08, rate, yerr=err, fmt="s", capsize=3,
                    color=ORANGE, label="one t-test (single fold split)")
    ax.axhline(0.05, color="black", ls=":", lw=1, label="nominal level 5%")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(-0.005, 0.12)
    ax.set_ylabel("share of runs that reject $H_0$")
    ax.set_title("(d) A/A test: true $H_0$, so the rejection rate is the level of the test")
    ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Simulation G1: the gate switches local weights on only when they pay off "
                 "(95% Clopper-Pearson intervals)", y=1.0)
    fig.tight_layout()
    save(fig, "g1_gate")


# --- real datasets ---------------------------------------------------------------------

def per_dataset(results):
    """Mean over the outer splits for each dataset; gains in points (x100)."""
    gain_columns = ["G_rew", "G_ext", "G_rew_top_spread"] + [f"gain_{m}" for m in METHODS]
    table = results.groupby(["kind", "dataset"]).agg(
        splits=("split", "size"), gate_on=("gate_on", "sum"),
        **{c: (c, "mean") for c in gain_columns},
        **{f"{c}_sd": (c, "std") for c in ["G_rew", "G_ext"]})
    table[gain_columns + ["G_rew_sd", "G_ext_sd"]] *= 100
    return table.reset_index()


def figure_real_gains(results):
    """RQ1: gain from local weights and from extrapolation on every dataset."""
    table = per_dataset(results)
    kinds = [k for k in ["regression", "classification"] if k in set(table["kind"])]
    fig, axes = plt.subplots(1, len(kinds), figsize=(13, 0.42 * table.groupby("kind").size()
                                                     .max() + 2), squeeze=False)
    for ax, kind in zip(axes[0], kinds, strict=True):
        part = table[table["kind"] == kind].sort_values("G_rew")
        rows = np.arange(len(part))
        on = part["gate_on"] >= part["splits"] / 2
        ax.errorbar(part["G_ext"], rows + 0.15, xerr=part["G_ext_sd"], fmt="s", color=ORANGE,
                    ms=5, capsize=2, label="$\\tilde G_{ext}$: gain from extrapolation")
        ax.errorbar(part["G_rew"], rows - 0.15, xerr=part["G_rew_sd"], fmt="none", ecolor=BLUE,
                    capsize=2)
        ax.scatter(part["G_rew"][on], rows[on.to_numpy()] - 0.15, color=BLUE, s=36, zorder=3,
                   label="$\\tilde G_{rew}$: gain from local weights (gate on)")
        ax.scatter(part["G_rew"][~on], rows[~on.to_numpy()] - 0.15, facecolor="white",
                   edgecolor=BLUE, s=36, zorder=3, label="$\\tilde G_{rew}$ (gate off)")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(rows, part["dataset"])
        for row, (_, record) in zip(rows, part.iterrows(), strict=True):
            ax.annotate(f"gate {int(record['gate_on'])}/{int(record['splits'])}", xy=(1.0, row),
                        xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color="0.35")
        unit = "$R^2$" if kind == "regression" else "Brier skill"
        ax.set_xlabel(f"normalized gain over global stacking ({unit} points)")
        ax.set_title(f"{kind}: {int((part['G_rew'] > 0).sum())} of {len(part)} datasets with "
                     "$\\tilde G_{rew} > 0$")
        ax.grid(axis="x", color="0.9")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("RQ1: how much do local weights and extrapolation gain over global stacking? "
                 "(mean ± sd over outer splits)", y=1.01)
    fig.tight_layout()
    save(fig, "real_gains")


def figure_real_methods(results, limit=5.0):
    """RQ3 preview: gain of every method over global stacking, one dot per dataset."""
    table = per_dataset(results)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    rng = np.random.default_rng(0)
    for row, (method, label) in enumerate(METHODS.items()):
        values = table[f"gain_{method}"].to_numpy()
        shown = np.clip(values, -limit, limit)
        jitter = rng.uniform(-0.18, 0.18, size=len(values))
        for kind, color in KIND_COLORS.items():
            mask = (table["kind"] == kind).to_numpy()
            ax.scatter(shown[mask], row + jitter[mask], s=22, color=color, alpha=0.8,
                       label=kind if row == 0 else None)
        clipped = np.abs(values) > limit
        ax.scatter(shown[clipped], row + jitter[clipped], s=60, facecolor="none",
                   edgecolor="black", lw=0.8, label="beyond the axis" if row == 0 else None)
        ax.plot([np.median(values)] * 2, [row - 0.3, row + 0.3], color="black", lw=2.2)
        ax.annotate(f"better {int((values > 0).sum())}, worse {int((values < 0).sum())} "
                    f"of {len(values)}", xy=(1.0, row),
                    xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(METHODS)), list(METHODS.values()))
    ax.invert_yaxis()
    ax.set_xlim(-limit * 1.05, limit * 1.05)
    ax.set_xlabel("normalized gain over global stacking (points; positive = better)")
    ax.set_title("All methods vs global stacking: one dot per dataset (mean over splits), "
                 "black bar = median")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="x", color="0.9")
    fig.tight_layout()
    save(fig, "real_methods")


def figure_real_rq2(results):
    """RQ2 preview: k-NN-QP in z vs in x, and where the gain from local weights lies."""
    table = per_dataset(results)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    for kind, color in KIND_COLORS.items():
        part = table[table["kind"] == kind]
        left.scatter(part["gain_knn_qp_x"], part["gain_knn_qp_z"], color=color, label=kind)
    low = min(table["gain_knn_qp_x"].min(), table["gain_knn_qp_z"].min(), 0) - 0.2
    high = max(table["gain_knn_qp_x"].max(), table["gain_knn_qp_z"].max(), 0) + 0.2
    left.plot([low, high], [low, high], color="0.5", ls="--", lw=1, label="same gain")
    left.axhline(0, color="black", lw=0.6)
    left.axvline(0, color="black", lw=0.6)
    left.set_xlabel("k-NN-QP in the feature space $x$ (gain, points)")
    left.set_ylabel("k-NN-QP in the competence space $z$ (gain, points)")
    left.set_title("(a) Neighbourhoods in $z$ vs in $x$ (above the line: $z$ better)")
    left.legend(fontsize=8)

    positive = table[table["G_rew"] > 0].copy()
    positive["share"] = positive["G_rew_top_spread"] / positive["G_rew"]
    positive = positive.sort_values("share")
    rows = np.arange(len(positive))
    right.barh(rows, positive["share"], color=[KIND_COLORS[k] for k in positive["kind"]])
    right.axvline(0.2, color="0.4", ls=":", lw=1, label="0.2: no concentration")
    right.axvline(0.5, color="black", ls="--", lw=1, label="0.5: prediction P2")
    right.set_yticks(rows, positive["dataset"])
    right.set_xlabel("share of $G_{rew}$ from the 20% of test points with the largest spread")
    right.set_title(f"(b) Where the gain lies ({len(positive)} datasets with "
                    "$\\tilde G_{rew} > 0$)")
    right.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "real_rq2")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="outputs/final")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9})
    g1 = Path(args.input_dir) / "g1" / "results.csv"
    if g1.exists():
        figure_g1_gate(pd.read_csv(g1))
    real = Path(args.input_dir) / "real" / "results.csv"
    if real.exists():
        results = pd.read_csv(real)
        figure_real_gains(results)
        figure_real_methods(results)
        figure_real_rq2(results)


if __name__ == "__main__":
    main()
