"""Visual demo of the lemma and of simulation G1 (no real data).

Run:  uv run python examples/visual_demo.py
Saves three figures to outputs/figures/ (PDF for the report, PNG for a quick look):
  1. demo_lemma_1d   - model range, best local mix c = clip(m), global stacking a
  2. demo_g1_regions - who is right where in G1, and where local weights can gain
  3. demo_g1_gains   - true gains vs gains measured with the meta-model in G1
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from idew.combine import (
    clip_to_range,
    fit_global_stacking,
    fit_meta_model,
    model_range,
    predict_meta_model,
)
from idew.metrics import baseline_loss, gains
from idew.simulations import G1_VAR_Y, generate_g1, true_gains

OUT = Path("outputs/figures")
GRAY, BLUE, RED, ORANGE = "0.55", "tab:blue", "tab:red", "tab:orange"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}.pdf")


def figure_lemma_1d():
    """Three fixed experts on [-1, 1]; the truth leaves the model range around x = 0.5."""
    x = np.linspace(-1, 1, 801)
    m = np.sin(np.pi * x)
    F = np.column_stack([0.5 * np.sin(np.pi * x) + 0.2, 0.9 * x, np.sin(np.pi * x) - 0.5])
    f_min, f_max, _ = model_range(F)
    c = clip_to_range(m, F)
    a = F @ fit_global_stacking(F, m)  # best fixed weights

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.fill_between(x, f_min, f_max, color="0.9", label="model range: all weighted averages")
    for j in range(F.shape[1]):
        ax.plot(x, F[:, j], color="0.65", lw=0.8, label="the three models" if j == 0 else None)
    ax.fill_between(x, a, c, color=BLUE, alpha=0.25, label="gap that local weights can close")
    ax.fill_between(x, c, m, color=RED, alpha=0.25, label="gap that only extrapolation can close")
    ax.plot(x, a, color=ORANGE, lw=1.8, label="global stacking $a(x)$: one mix everywhere")
    ax.plot(x, c, color=BLUE, lw=2.2, label="best local mix $c(x)$: truth clipped to the range")
    ax.plot(x, m, color="black", lw=1.4, ls="--", label="truth $m(x)$")
    ax.annotate("truth above every model:\nno weighted average reaches it",
                xy=(0.5, 0.82), xytext=(-0.05, 1.12), fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "0.3"})
    ax.set_ylim(-1.6, 1.35)
    ax.set_xlabel("input $x$")
    ax.set_ylabel("prediction")
    ax.set_title("Lemma: the best input-dependent mix is the truth clipped to the model range")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    save(fig, "demo_lemma_1d")


def figure_g1_regions(h=1.0, tau=1.0):
    """G1 has three regions; numbers are computed from 200 000 simulated points."""
    X, _, F, m = generate_g1(200_000, 0, h, tau, seed=0)
    w0 = fit_global_stacking(F, m)  # best fixed weights
    result = true_gains(m, F, F @ w0)
    _, _, D = model_range(F)
    regions = {
        "top": X[:, 1] > 0,
        "left": (X[:, 1] <= 0) & (X[:, 0] < 0),
        "right": (X[:, 1] <= 0) & (X[:, 0] > 0),
    }
    gap = (m - result["c"]) ** 2

    fig, (ax, bars) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    boxes = {"top": (-1, 0, 2, 1, RED, 0.18), "left": (-1, -1, 1, 1, BLUE, 0.12),
             "right": (0, -1, 1, 1, BLUE, 0.4)}
    for name, (x0, y0, width, height, color, alpha) in boxes.items():
        ax.add_patch(Rectangle((x0, y0), width, height, color=color, alpha=alpha, lw=0))
    r = regions
    ax.text(0, 0.5, "$x_2 > 0$: all three models agree, all off by $\\tau$ = 1\n"
            f"spread $D$ = {D[r['top']].mean():.2f}  →  local weights gain nothing\n"
            f"only extrapolation helps: $(m - c)^2$ = {gap[r['top']].mean():.2f}",
            ha="center", va="center", fontsize=9)
    for name, label in [("left", "model 1 exact"), ("right", "model 2 exact")]:
        x_center = -0.5 if name == "left" else 0.5
        ax.text(x_center, -0.5, f"{label}\nspread $D$ = {D[r[name]].mean():.2f}\n"
                f"gain of local weights\n$\\gamma$ = {result['gamma'][r[name]].mean():.3f}",
                ha="center", va="center", fontsize=9)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.plot([0, 0], [-1, 0], color="0.3", lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(f"Global stacking uses one mix everywhere: $w_0$ = ({w0[0]:.2f}, {w0[1]:.2f}, "
                 f"{w0[2]:.2f})", fontsize=10)

    errors = {name: (F[mask] - m[mask][:, None]).mean(axis=0) for name, mask in regions.items()}
    positions = np.arange(3)
    region_labels = {"left": "$x_2 \\leq 0$, $x_1 < 0$", "right": "$x_2 \\leq 0$, $x_1 > 0$",
                     "top": "$x_2 > 0$"}
    for j, color in enumerate(["tab:purple", "tab:green", "tab:brown"]):
        values = [errors[name][j] for name in region_labels]
        drawn = bars.bar(positions + (j - 1) * 0.26, values, width=0.26, color=color,
                         label=f"model {j + 1}")
        bars.bar_label(drawn, fmt="%.2f", padding=2, fontsize=7)
    bars.axhline(0, color="black", lw=0.8)
    bars.set_xticks(positions, list(region_labels.values()))
    bars.set_ylabel("error of the model: $f_j - m$")
    bars.set_title("Who is right where (error 0 = exact)", fontsize=10)
    bars.legend(fontsize=8)
    fig.suptitle(f"Simulation G1 (h = {h:g}, $\\tau$ = {tau:g}). The spread is largest on the "
                 "left, but the gain is largest on the right:\nthe spread bounds the gain "
                 "(Corollary 1) but does not rank it.", fontsize=10, y=1.04)
    save(fig, "demo_g1_regions")


def figure_g1_gains(n_train=2000, n_test=10_000, reps=10):
    """True Delta (with the fitted a) vs measured G (with the meta-model), in R^2 points."""
    settings = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0)]
    labels = ["no local gain\n(h = 0)", "small local gain\n(h = 0.5)",
              "large local gain\n(h = 1)", "large local gain\n+ extrapolation\n(h = 1, τ = 1)"]
    means, sds = [], []
    for h, tau in settings:
        values = []
        for rep in range(reps):
            X_tr, y_tr, F_tr, _ = generate_g1(n_train, 0, h, tau, seed=rep)
            X_te, y_te, F_te, m_te = generate_g1(n_test, 0, h, tau, seed=10_000 + rep)
            a = F_te @ fit_global_stacking(F_tr, y_tr)
            meta_model = fit_meta_model(X_tr, F_tr, y_tr, False, rep)
            g_hat = predict_meta_model(meta_model, X_te, F_te, False)
            measured = gains(y_te, a, clip_to_range(g_hat, F_te), g_hat)
            L0 = baseline_loss(y_tr, y_te)
            true = true_gains(m_te, F_te, a)
            values.append([true["Delta_rew"] / G1_VAR_Y, measured["G_rew"] / L0,
                           true["Delta_ext"] / G1_VAR_Y, measured["G_ext"] / L0])
        values = 100 * np.array(values)  # R^2 points
        means.append(values.mean(axis=0))
        sds.append(values.std(axis=0))
        print(f"h={h}, tau={tau}: [D_rew, G_rew, D_ext, G_ext] =", np.round(values.mean(0), 2))
    means, sds = np.array(means), np.array(sds)

    positions = np.arange(len(settings))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    panels = [(0, 1, "rew", "gain from local weights"), (2, 3, "ext", "gain from extrapolation")]
    for ax, (true_col, measured_col, name, title) in zip(axes, panels, strict=True):
        for offset, col, label, color in [
                (-0.19, true_col, f"true $\\Delta_{{{name}}}$", GRAY),
                (0.19, measured_col, f"measured $G_{{{name}}}$ (meta-model)", BLUE)]:
            drawn = ax.bar(positions + offset, means[:, col], width=0.38, yerr=sds[:, col],
                           color=color, label=label, capsize=3)
            ax.bar_label(drawn, fmt="%.1f", padding=3, fontsize=8)
        ax.set_xticks(positions, labels, fontsize=8)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("gain in $R^2$ points")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
        ax.margins(y=0.15)
    fig.suptitle(f"Simulation G1, n = {n_train}, {reps} repetitions (mean ± sd): the measured "
                 "gains stay below the true ones (conservative)", y=1.02)
    save(fig, "demo_g1_gains")


def main():
    plt.rcParams.update({"font.size": 9})
    figure_lemma_1d()
    figure_g1_regions()
    figure_g1_gains()


if __name__ == "__main__":
    main()
