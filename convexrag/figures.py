"""Export publication-grade convergence, sensitivity, and surrogate-landscape figures."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .data import read_json

BLUE = "#145E87"
TEAL = "#1F8A70"
ORANGE = "#B85028"
GRAY = "#5C677D"
LIGHT_GRAY = "#D5DCE6"
PURPLE = "#6A4C93"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=260, bbox_inches="tight")
    plt.close(fig)


def convergence(directory):
    """3-panel convergence figure: boundary regime (lambda=1e-4) + interior regime (lambda=0.1)."""
    locked_rows = read_csv(directory / "convergence.csv")
    locked_solvers = read_csv(directory / "solver_comparison.csv")
    int_rows = read_csv(directory / "interior_convergence.csv")
    int_solvers = read_csv(directory / "interior_solver_comparison.csv")

    ref_locked = next(
        float(r["objective"]) for r in locked_solvers
        if r["solver"] == "Bisection" and r["training_size"] == "1000"
    )
    ref_int = next(
        float(r["objective"]) for r in int_solvers
        if r["solver"] == "Bisection" and r["training_size"] == "1000"
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9), layout="constrained")

    # Panel (a): Locked boundary regime (lambda=1e-4)
    ax = axes[0]
    ax.axhline(ref_locked, linestyle=":", color=GRAY, linewidth=1.0, label="Bisection ref")
    for solver, color, marker, ls in (
        ("PGD", BLUE, "o", "-"),
        ("PGD (simplex)", TEAL, "^", "--"),
    ):
        sub = [r for r in locked_rows if r["solver"] == solver and r["training_size"] == "1000"]
        if sub:
            ax.plot(
                [int(r["step"]) for r in sub],
                [float(r["objective"]) for r in sub],
                marker=marker, markersize=4, linestyle=ls, linewidth=1.5, color=color, label=solver,
            )
    ax.set(xlabel="Iteration", ylabel="Training objective")
    ax.set_title("a  Boundary optimum ($\\lambda=10^{-4}$)", loc="left", fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right")

    # Panel (b): Interior regime (lambda=0.1) log optimality gap vs iteration
    ax = axes[1]
    styles = (
        ("PGD", BLUE, "o", "-"),
        ("PGD (backtracking)", ORANGE, "s", "--"),
        ("PGD (simplex)", TEAL, "^", "-."),
        ("Bisection", GRAY, "d", ":"),
    )
    for solver, color, marker, ls in styles:
        sub = [r for r in int_rows if r["solver"] == solver and r["training_size"] == "1000"]
        if not sub:
            continue
        steps = [int(r["step"]) for r in sub]
        gaps = [max(float(r["objective"]) - ref_int, 1e-16) for r in sub]
        ax.semilogy(
            steps, gaps, marker=marker, markersize=3.5,
            markevery=max(1, len(steps) // 8),
            linestyle=ls, linewidth=1.4, color=color, label=solver,
        )
    ax.set(
        xlabel="Iteration", ylabel="Objective gap $g(\\alpha_t) - g(\\alpha^*)$",
    )
    ax.set_title("b  Interior optimum ($\\lambda=0.1$, iterations)", loc="left", fontweight="bold")
    ax.set_ylim(1e-16, 1e-1)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel (c): Interior regime (lambda=0.1) log optimality gap vs wall-clock time (ms)
    ax = axes[2]
    for solver, color, marker, ls in styles:
        sub = [r for r in int_rows if r["solver"] == solver and r["training_size"] == "1000"]
        if not sub:
            continue
        ms = [1000.0 * float(r["seconds"]) for r in sub]
        gaps = [max(float(r["objective"]) - ref_int, 1e-16) for r in sub]
        ax.semilogy(
            ms, gaps, marker=marker, markersize=3.5,
            markevery=max(1, len(ms) // 8),
            linestyle=ls, linewidth=1.4, color=color, label=solver,
        )
    ax.set(
        xlabel="Elapsed time (ms)", ylabel="Objective gap $g(\\alpha_t) - g(\\alpha^*)$",
    )
    ax.set_title("c  Interior optimum ($\\lambda=0.1$, wall-clock)", loc="left", fontweight="bold")
    ax.set_ylim(1e-16, 1e-1)
    ax.grid(axis="y", alpha=0.22)

    save(fig, directory / "figures", "convergence")


def sensitivity(directory):
    """3-panel sensitivity figure showing phase transition at lambda_crit, train size, and init."""
    rows = read_csv(directory / "sensitivity.csv")
    fine = read_csv(directory / "lambda_sweep_fine.csv")
    locked = read_json(directory / "locked_settings.json")
    reg = locked["lambda"]
    crit_lam = locked["critical_lambda_pairwise"]

    sweep = [r for r in rows if r["training_size"] == "1000" and r["initial"] == "0.5"]
    size_locked = [r for r in rows if float(r["lambda"]) == reg and r["initial"] == "0.5"]
    size_int = [r for r in rows if float(r["lambda"]) == 0.1 and r["initial"] == "0.5"]
    init_locked = [r for r in rows if float(r["lambda"]) == reg and r["training_size"] == "1000"]
    init_int = [r for r in rows if float(r["lambda"]) == 0.1 and r["training_size"] == "1000"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.95), width_ratios=(1.3, 1.0, 1.0), layout="constrained")

    # Panel (a): Fine lambda sweep for alpha* + Validation AllEvidence@6 at preset lambdas
    ax = axes[0]
    ax.plot(
        [float(r["lambda"]) for r in fine],
        [float(r["alpha"]) for r in fine],
        color=BLUE, linewidth=1.6, label="Optimal $\\alpha^*(\\lambda)$",
    )
    ax.scatter(
        [float(r["lambda"]) for r in sweep],
        [float(r["alpha"]) for r in sweep],
        color=BLUE, s=26, zorder=4,
    )
    ax.axvline(crit_lam, linestyle="--", color=ORANGE, linewidth=1.1, label=f"$\\lambda_{{\\mathrm{{crit}}}}={crit_lam:.4f}$")
    ax.set(xscale="log", xlabel="Regularization $\\lambda$", ylabel="Fitted BM25 weight $\\alpha^*$", ylim=(-0.03, 0.45))
    ax.set_title("a  Phase transition & validation", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEAL)
    ax2.plot(
        [float(r["lambda"]) for r in sweep],
        [100.0 * float(r["AllEvidence@6"]) for r in sweep],
        color=TEAL, marker="s", markersize=4.5, linestyle=":", linewidth=1.3,
        label="Val AllEvidence@6 (%)",
    )
    ax2.set_ylabel("Val AllEvidence@6 (%)", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.set_ylim(81.2, 83.2)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0)

    # Panel (b): Training size sensitivity (both lambda=1e-4 and lambda=0.1)
    ax = axes[1]
    ax.plot(
        [int(r["training_size"]) for r in size_locked],
        [float(r["alpha"]) for r in size_locked],
        marker="o", markersize=5, linewidth=1.5, color=BLUE, label="$\\lambda=10^{-4}$ (locked)",
    )
    ax.plot(
        [int(r["training_size"]) for r in size_int],
        [float(r["alpha"]) for r in size_int],
        marker="s", markersize=5, linewidth=1.5, linestyle="--", color=ORANGE, label="$\\lambda=0.1$ (interior)",
    )
    ax.set(
        xlabel="Training questions", ylabel="Fitted BM25 weight $\\alpha^*$",
        xticks=[100, 300, 1000], ylim=(-0.03, 0.45),
    )
    ax.set_title("b  Training size stability", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="center right", fontsize=7.2)

    # Panel (c): Initialization invariance & iteration count
    ax = axes[2]
    x_pos = np.arange(len(init_locked))
    width = 0.34
    steps_locked = [int(r["steps"]) for r in init_locked]
    steps_int = [int(r["steps"]) for r in init_int]
    ax.bar(x_pos - width / 2, steps_locked, width, color=BLUE, label="$\\lambda=10^{-4}$")
    ax.bar(x_pos + width / 2, steps_int, width, color=ORANGE, label="$\\lambda=0.1$")
    ax.set(
        xlabel="Initial BM25 weight $\\alpha_0$", ylabel="PGD iterations",
        xticks=x_pos, xticklabels=["0.0", "0.5", "1.0"], ylim=(0, 3.8),
    )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("c  Initialization iterations", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.2)

    save(fig, directory / "figures", "sensitivity")


def surrogate_and_types(directory):
    """2-panel analytical figure: (a) smooth surrogate vs discrete metric, (b) holdout by question type."""
    landscape = read_csv(directory / "surrogate_landscape.csv")
    by_type = read_csv(directory / "holdout_by_question_type.csv")
    locked = read_json(directory / "locked_settings.json")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.15), width_ratios=(1.1, 1.15), layout="constrained")

    # Panel (a): Surrogate losses vs Validation AllEvidence@6 across alpha in [0, 1]
    ax = axes[0]
    alphas = [float(r["alpha"]) for r in landscape]
    pw_loss = [float(r["pairwise_train_loss"]) for r in landscape]
    hard_loss = [float(r["hard_train_loss"]) for r in landscape]
    val_ae = [100.0 * float(r["val_AllEvidence@6"]) for r in landscape]

    ax.plot(alphas, pw_loss, color=BLUE, linewidth=1.6, label="Pairwise loss $g(\\alpha)$")
    ax.plot(alphas, hard_loss, color=PURPLE, linewidth=1.5, linestyle="--", label="Hardest-evidence $g_{\\mathrm{hard}}(\\alpha)$")
    ax.axvline(0.0, color=BLUE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axvline(locked["methods"]["Validation grid"], color=GRAY, linestyle=":", linewidth=1.1, label=f"Val grid ($\\alpha={locked['methods']['Validation grid']:.2f}$)")
    ax.axvline(locked["methods"]["Convex-hard"], color=PURPLE, linestyle="-.", linewidth=1.1, label=f"Convex-hard ($\\alpha={locked['methods']['Convex-hard']:.2f}$)")
    ax.set(xlabel="BM25 weight $\\alpha$", ylabel="Training convex surrogate loss")
    ax.set_title("a  Smooth surrogate vs. piecewise-constant metric", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEAL)
    ax2.step(alphas, val_ae, where="mid", color=TEAL, linewidth=1.5, alpha=0.9, label="Val AllEvidence@6 (%)")
    ax2.set_ylabel("Validation AllEvidence@6 (%)", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.set_ylim(64, 88)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax.legend(
        h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.02, 0.44),
        fontsize=6.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
    )
    leg.set_zorder(10)

    # Panel (b): Holdout AllEvidence@6 grouped by 2Wiki question type
    ax = axes[1]
    order = ["bridge_comparison", "compositional", "inference", "comparison"]
    labels = ["Bridge-Comp\n(n=104, 4-ev)", "Compositional\n(n=215, 2-ev)", "Inference\n(n=57, 2-ev)", "Comparison\n(n=124, 2-ev)"]
    methods_plot = [
        ("BM25-only", GRAY),
        ("Equal fusion", ORANGE),
        ("Convex-PGD", BLUE),
        ("Convex-hard", PURPLE),
    ]
    lookup = {(r["question_type"], r["method"]): 100.0 * float(r["AllEvidence@6"]) for r in by_type}
    x = np.arange(len(order))
    width = 0.19
    for idx, (method, color) in enumerate(methods_plot):
        vals = [lookup[(qt, method)] for qt in order]
        offset = (idx - 1.5) * width
        ax.bar(x + offset, vals, width, color=color, label=method)
    ax.set(
        xticks=x, xticklabels=labels, ylabel="Holdout AllEvidence@6 (%)",
        ylim=(0, 108),
    )
    ax.set_title("b  Holdout coverage by 2Wiki question type", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)

    save(fig, directory / "figures", "surrogate_and_types")


def extensions_ablation(directory):
    """3-panel extension figure: (a) m=4 simplex convergence, (b) normalization ablation, (c) 5-fold stability."""
    conv4 = read_csv(directory / "simplex4_convergence.csv")
    sol4 = read_csv(directory / "simplex4_solver_comparison.csv")
    norm_rows = read_csv(directory / "normalization_ablation.csv")
    fold_rows = read_csv(directory / "split_stability_5fold.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0), width_ratios=(1.15, 1.05, 1.0), layout="constrained")

    # Panel (a): m=4 simplex convergence (fixed vs backtracking for locked & interior)
    ax = axes[0]
    ref_locked = min(float(r["objective"]) for r in sol4 if r["regime"] == "locked" and r["training_size"] == "1000")
    ref_int = min(float(r["objective"]) for r in sol4 if r["regime"] == "interior" and r["training_size"] == "1000")
    series = [
        ("locked", "PGD (simplex)", ref_locked, BLUE, "-", "o", "$\\lambda=10^{-4}$ fixed"),
        ("locked", "PGD (simplex+backtracking)", ref_locked, TEAL, "--", "s", "$\\lambda=10^{-4}$ backtrack"),
        ("interior", "PGD (simplex)", ref_int, ORANGE, "-.", "^", "$\\lambda=0.1$ fixed"),
        ("interior", "PGD (simplex+backtracking)", ref_int, PURPLE, ":", "d", "$\\lambda=0.1$ backtrack"),
    ]
    for regime, solver, ref, color, ls, marker, label in series:
        sub = [r for r in conv4 if r["regime"] == regime and r["solver"] == solver]
        if not sub:
            continue
        steps = [int(r["step"]) for r in sub]
        gaps = [max(float(r["objective"]) - ref, 1e-13) for r in sub]
        ax.semilogy(
            steps, gaps, color=color, linestyle=ls, marker=marker, markersize=3.2,
            markevery=max(1, len(steps) // 7), linewidth=1.4, label=label,
        )
    ax.set(xlabel="Iteration", ylabel="Objective gap $F(\\mathbf{w}_t) - F^*$", ylim=(1e-13, 2e-1))
    ax.set_title("a  4D simplex PGD convergence", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", fontsize=6.7)

    # Panel (b): Normalization ablation (Holdout AllEvidence@6 bars + Lipschitz L_bar line)
    ax = axes[1]
    labels = ["Min-Max", "Z-Score", "Raw"]
    x = np.arange(len(labels))
    ae_pgd = [100.0 * float(r["holdout_pgd_AllEvidence@6"]) for r in norm_rows]
    ae_eq = [100.0 * float(r["holdout_eq_AllEvidence@6"]) for r in norm_rows]
    lips = [float(r["lipschitz_1d_locked"]) for r in norm_rows]
    w = 0.34
    ax.bar(x - w / 2, ae_eq, w, color=LIGHT_GRAY, edgecolor=GRAY, linewidth=0.7, label="Equal fusion")
    ax.bar(x + w / 2, ae_pgd, w, color=BLUE, label="Convex-PGD")
    ax.set(xticks=x, xticklabels=labels, ylabel="Holdout AllEvidence@6 (%)", ylim=(55, 93))
    ax.set_title("b  Normalization & conditioning", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(ORANGE)
    ax2.semilogy(x, lips, color=ORANGE, marker="D", markersize=4.8, linewidth=1.5, label="Lipschitz $\\bar{L}$")
    ax2.set_ylabel("Lipschitz bound $\\bar{L}$ (log)", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.set_ylim(1e-2, 3e1)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel (c): 5-fold cross-validation stability of learned alpha*
    ax = axes[2]
    folds = [int(r["fold"]) for r in fold_rows]
    ax.plot(folds, [float(r["pw_alpha"]) for r in fold_rows], marker="o", markersize=4.5, color=BLUE, linewidth=1.5, label="Convex-PGD")
    ax.plot(folds, [float(r["hard_alpha"]) for r in fold_rows], marker="s", markersize=4.5, linestyle="--", color=PURPLE, linewidth=1.4, label="Convex-hard")
    ax.plot(folds, [float(r["grid_alpha"]) for r in fold_rows], marker="^", markersize=4.5, linestyle=":", color=ORANGE, linewidth=1.4, label="Validation grid")
    ax.set(xlabel="CV fold (1,040 train / 260 val)", ylabel="Selected BM25 weight $\\alpha^*$", xticks=folds, ylim=(-0.02, 0.28))
    ax.set_title("c  5-fold weight stability", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=6.8)

    save(fig, directory / "figures", "extensions_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    convergence(args.results)
    sensitivity(args.results)
    surrogate_and_types(args.results)
    if (args.results / "simplex4_convergence.csv").exists():
        extensions_ablation(args.results)


if __name__ == "__main__":
    main()
