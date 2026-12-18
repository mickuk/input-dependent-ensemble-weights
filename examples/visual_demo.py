"""Visual demo of the lemma and of simulation G1 (no real data).

Run:  uv run python examples/visual_demo.py
Saves three figures to outputs/figures/ (PDF for the report, PNG for a quick look):
  1. demo_lemma_1d     - model range, best local weighting c = clip(m), stacking a
  2. demo_g1_maps      - spread D(x), pointwise gain gamma(x) and extrapolation gap in G1
  3. demo_g1_gains     - true gains vs gains measured with the meta-model in G1
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from idew.combine import (
    clip_to_range,
    fit_global_stacking,
    fit_meta_model,
    model_range,
    predict_meta_model,
)
from idew.metrics import baseline_loss, gains
from idew.simulations import G1_VAR_Y, g1_experts, g1_true_m, generate_g1, true_gains

OUT = Path("outputs/figures")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}.pdf")


def figure_lemma_1d():
    """Three fixed experts on [-1, 1]; m leaves the model range around x = 0.5."""
    x = np.linspace(-1, 1, 801)
    m = np.sin(np.pi * x)
    F = np.column_stack([0.5 * np.sin(np.pi * x) + 0.2, 0.9 * x, np.sin(np.pi * x) - 0.5])
    f_min, f_max, _ = model_range(F)
    c = clip_to_range(m, F)
    a = F @ fit_global_stacking(F, m)  # best fixed weights

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(x, f_min, f_max, color="0.88", label="model range $[f_{min}, f_{max}]$")
    for j in range(F.shape[1]):
        ax.plot(x, F[:, j], color="0.6", lw=0.8, label="experts $f_j$" if j == 0 else None)
    ax.fill_between(x, a, c, color="tab:blue", alpha=0.25, label=r"$\Delta_{rew}$: $a \to c$")
    ax.fill_between(x, c, m, color="tab:red", alpha=0.25, label=r"$\Delta_{ext}$: $c \to m$")
    ax.plot(x, a, color="tab:orange", lw=1.8, label="global stacking $a(x)$")
    ax.plot(x, c, color="tab:blue", lw=2.2, label="best local weighting $c(x)$")
    ax.plot(x, m, color="black", lw=1.4, ls="--", label="truth $m(x)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("prediction")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Lemma: the best local weighting is $m$ clipped to the model range")
    save(fig, "demo_lemma_1d")


def figure_g1_maps(h=1.0, tau=1.0, grid=300):
    """Maps on the (x1, x2) plane for G1 with d_noise = 0."""
    t = np.linspace(-1, 1, grid)
    x1, x2 = np.meshgrid(t, t)
    X = np.column_stack([x1.ravel(), x2.ravel()])
    F = g1_experts(X, h, tau)
    m = g1_true_m(X)
    _, _, F_big, m_big = generate_g1(200_000, 0, h, tau, seed=0)
    a = F @ fit_global_stacking(F_big, m_big)  # best fixed weights
    result = true_gains(m, F, a)
    _, _, D = model_range(F)

    panels = [
        (D, "spread $D(x)$", "viridis"),
        (result["gamma"], r"gain from local weights $\gamma(x)$", "magma"),
        ((m - result["c"]) ** 2, r"extrapolation gap $(m - c)^2$", "magma"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (values, title, cmap) in zip(axes, panels, strict=True):
        image = ax.imshow(values.reshape(grid, grid), origin="lower", extent=(-1, 1, -1, 1),
                          cmap=cmap, aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        fig.colorbar(image, ax=ax, shrink=0.85)
    axes[0].set_ylabel("$x_2$")
    fig.suptitle(f"G1 with h = {h}, tau = {tau}: local weights gain only where experts disagree "
                 "($x_2 \\leq 0$)", y=1.02)
    save(fig, "demo_g1_maps")


def figure_g1_gains(n_train=2000, n_test=10_000, reps=10):
    """True Delta (with the fitted a) vs measured G (with the meta-model), in R^2 points."""
    settings = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0)]
    rows = []
    for h, tau in settings:
        values = []
        for rep in range(reps):
            X_tr, y_tr, F_tr, _ = generate_g1(n_train, 0, h, tau, seed=rep)
            X_te, y_te, F_te, m_te = generate_g1(n_test, 0, h, tau, seed=10_000 + rep)
            a = F_te @ fit_global_stacking(F_tr, y_tr)
            g_hat = predict_meta_model(fit_meta_model(X_tr, F_tr, y_tr, False, rep), X_te, F_te,
                                       False)
            c_hat = clip_to_range(g_hat, F_te)
            measured = gains(y_te, a, c_hat, g_hat)
            L0 = baseline_loss(y_tr, y_te)
            true = true_gains(m_te, F_te, a)
            values.append([true["Delta_rew"] / G1_VAR_Y, measured["G_rew"] / L0,
                           true["Delta_ext"] / G1_VAR_Y, measured["G_ext"] / L0])
        values = 100 * np.array(values)  # R^2 points
        rows.append((values.mean(axis=0), values.std(axis=0)))
        print(f"h={h}, tau={tau}: mean [D_rew, G_rew, D_ext, G_ext] =",
              np.round(values.mean(axis=0), 2))

    labels = [f"h={h}\ntau={tau}" for h, tau in settings]
    positions = np.arange(len(settings))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (true_col, measured_col, name) in zip(
            axes, [(0, 1, "rew"), (2, 3, "ext")], strict=True):
        for offset, col, label, color in [(-0.18, true_col, f"true $\\Delta_{{{name}}}$", "0.6"),
                                          (0.18, measured_col, f"measured $G_{{{name}}}$",
                                           "tab:blue")]:
            ax.bar(positions + offset, [r[0][col] for r in rows], width=0.36,
                   yerr=[r[1][col] for r in rows], color=color, label=label, capsize=3)
        ax.set_xticks(positions, labels)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("$R^2$ points")
        ax.legend(fontsize=8)
    axes[0].set_title("gain from local weights")
    axes[1].set_title("gain from extrapolation")
    fig.suptitle(f"G1, n = {n_train}, {reps} repetitions (mean ± sd): measured gains are "
                 "conservative", y=1.02)
    save(fig, "demo_g1_gains")


def main():
    plt.rcParams.update({"font.size": 9})
    figure_lemma_1d()
    figure_g1_maps()
    figure_g1_gains()


if __name__ == "__main__":
    main()
