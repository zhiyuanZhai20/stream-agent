"""Generate all figures (PNG + PDF) from the CSV result files."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
FIGDIR = RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


METHOD_COLORS = {
    "absorber":     "#d62728",  # red (ours)
    "full_restart": "#1f77b4",  # blue
    "naive":        "#2ca02c",  # green
    "ignore":       "#7f7f7f",  # grey
}
METHOD_MARKERS = {
    "absorber": "o",
    "full_restart": "s",
    "naive": "^",
    "ignore": "D",
}
METHOD_LABEL = {
    "absorber": "Revision Absorber (ours)",
    "full_restart": "Full Restart",
    "naive": "Naive Absorber",
    "ignore": "Ignore",
}

mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _err(group: pd.DataFrame, metric: str) -> tuple[float, float]:
    # Allow `real_tokens` to fall back to `tokens_proxy` in CSVs that
    # only have the latter (MockLLM ablations).
    if metric == "real_tokens" and metric not in group.columns and "tokens_proxy" in group.columns:
        metric = "tokens_proxy"
    vals = group[metric].astype(float)
    return float(vals.mean()), float(vals.std(ddof=1) / max(len(vals) ** 0.5, 1))


# ---------------------------------------------------------------------------
# Figure 1: Main results — quality vs. tokens scatter (Pareto)


def fig_pareto(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for method, g in df.groupby("method"):
        q_mean, q_err = _err(g, "quality")
        t_mean, t_err = _err(g, "real_tokens")
        ax.errorbar(t_mean, q_mean, xerr=t_err, yerr=q_err,
                    fmt=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                    markersize=10, label=METHOD_LABEL[method], capsize=3,
                    elinewidth=1.2, markeredgewidth=1.2)
    ax.set_xlabel("Tokens (real API)  — lower is cheaper")
    ax.set_ylabel("Task quality  (1..5, higher is better)")
    ax.set_title("Cost–Quality trade-off (aggregated across all conditions)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=False)
    _save(fig, "fig1_pareto")


# ---------------------------------------------------------------------------
# Figure 2: ρ vs. cost curves


def fig_rho_cost(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True)
    metrics = [
        ("wasted_steps", "Wasted steps"),
        ("compensation_count", "Compensation count"),
        ("real_tokens", "Tokens (real API)"),
    ]
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    rhos_sorted = sorted(df["rho"].unique(), reverse=True)
    for ax, (metric, title) in zip(axes, metrics):
        for method, g in df.groupby("method"):
            means, errs = [], []
            for r in rhos_sorted:
                sub = g[g["rho"] == r]
                m, e = _err(sub, metric)
                means.append(m); errs.append(e)
            ax.errorbar(rhos_sorted, means, yerr=errs,
                        marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        label=METHOD_LABEL[method], capsize=3, linewidth=1.5)
        ax.set_xlabel(r"Reversibility ratio $\rho(T)$")
        ax.set_ylabel(title)
        ax.set_title(title + r" vs. $\rho$")
        ax.invert_xaxis()  # lower rho on the right (harder tasks)
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", frameon=False)
    _save(fig, "fig2_rho_cost")


# ---------------------------------------------------------------------------
# Figure 3: Timing ablation


def fig_timing(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    order = ["early", "mid", "late", "very_late"]
    width = 0.2
    x = np.arange(len(order))
    methods_order = ["absorber", "full_restart", "naive", "ignore"]

    for ax, metric, title in zip(
        axes,
        ["wasted_steps", "quality"],
        ["Wasted steps vs. injection timing", "Quality vs. injection timing"],
    ):
        for i, method in enumerate(methods_order):
            means, errs = [], []
            for t in order:
                sub = df[(df["method"] == method) & (df["timing"] == t)]
                m, e = _err(sub, metric)
                means.append(m); errs.append(e)
            ax.bar(x + (i - 1.5) * width, means, width=width,
                   yerr=errs, capsize=2,
                   color=METHOD_COLORS[method], label=METHOD_LABEL[method])
        ax.set_xticks(x); ax.set_xticklabels(order)
        ax.set_title(title)
        ax.set_xlabel("Timing")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False)
    _save(fig, "fig3_timing")


# ---------------------------------------------------------------------------
# Figure 4: Revision type × method heatmap (quality)


def fig_revision_heatmap(df: pd.DataFrame) -> None:
    methods = ["absorber", "full_restart", "naive", "ignore"]
    revs = ["additive", "restrictive", "substitutive"]
    Q = np.zeros((len(methods), len(revs)))
    W = np.zeros_like(Q)
    for i, m in enumerate(methods):
        for j, r in enumerate(revs):
            sub = df[(df["method"] == m) & (df["revision_type"] == r)]
            Q[i, j] = sub["quality"].astype(float).mean()
            W[i, j] = sub["wasted_steps"].astype(float).mean()

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, data, title, cmap in [
        (axes[0], Q, "Quality (mean)", "YlGn"),
        (axes[1], W, "Wasted steps (mean)", "OrRd"),
    ]:
        im = ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(revs))); ax.set_xticklabels(revs, rotation=0)
        ax.set_yticks(range(len(methods))); ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
        for i in range(len(methods)):
            for j in range(len(revs)):
                ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center",
                        color=("black" if data[i, j] < (data.max() + data.min()) / 2 else "white"),
                        fontsize=9)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    _save(fig, "fig4_heatmap")


# ---------------------------------------------------------------------------
# Figure 5: Multi-injection stress test


def fig_multi_injection(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, metric, title in zip(
        axes,
        ["quality", "real_tokens"],
        ["Quality", "Tokens (real API)"],
    ):
        for method, g in df.groupby("method"):
            means, errs = [], []
            ns = sorted(g["n_injections"].unique())
            for n in ns:
                sub = g[g["n_injections"] == n]
                m, e = _err(sub, metric)
                means.append(m); errs.append(e)
            ax.errorbar(ns, means, yerr=errs,
                        marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        label=METHOD_LABEL[method], capsize=3, linewidth=1.5)
        ax.set_xlabel("# sequential injections")
        ax.set_ylabel(title)
        ax.set_title(f"{title} under multi-injection")
        ax.set_xticks(sorted(df["n_injections"].unique()))
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower left", frameon=False)
    _save(fig, "fig5_multi_injection")


# ---------------------------------------------------------------------------
# Figure 6: Noise robustness


def fig_noise(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for ax, metric, title in zip(
        axes, ["quality", "wasted_steps"], ["Quality", "Wasted steps"],
    ):
        for method, g in df.groupby("method"):
            means, errs = [], []
            noises = sorted(g["noise"].astype(float).unique())
            for n in noises:
                sub = g[g["noise"].astype(float) == n]
                m, e = _err(sub, metric)
                means.append(m); errs.append(e)
            ax.errorbar(noises, means, yerr=errs,
                        marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        label=METHOD_LABEL[method], capsize=3, linewidth=1.5)
        ax.set_xlabel("Compatibility-judge error rate")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs. classifier noise")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower left", frameon=False)
    _save(fig, "fig6_noise")


# ---------------------------------------------------------------------------
# Figure 7: Scaling


def fig_scaling(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, metric, title in zip(
        axes, ["wasted_steps", "real_tokens"], ["Wasted steps", "Tokens (real API)"],
    ):
        for method, g in df.groupby("method"):
            means, errs = [], []
            lens = sorted(g["plan_length"].astype(int).unique())
            for L in lens:
                sub = g[g["plan_length"].astype(int) == L]
                m, e = _err(sub, metric)
                means.append(m); errs.append(e)
            ax.errorbar(lens, means, yerr=errs,
                        marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        label=METHOD_LABEL[method], capsize=3, linewidth=1.5)
        ax.set_xlabel("Plan length (#acts)")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs. plan length")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False)
    _save(fig, "fig7_scaling")


# ---------------------------------------------------------------------------
# Figure 8: Classifier accuracy


def fig_classifier(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for scenario, g in df.groupby("scenario"):
        means, errs = [], []
        noises = sorted(g["noise"].astype(float).unique())
        for n in noises:
            sub = g[g["noise"].astype(float) == n]["accuracy"].astype(float)
            means.append(sub.mean())
            errs.append(sub.std(ddof=1) / max(len(sub) ** 0.5, 1))
        ax.errorbar(noises, means, yerr=errs, marker="o", capsize=3,
                    linewidth=1.5, label=scenario)
    ax.axhline(0.90, color="black", linestyle=":", linewidth=1, label="90% (paper claim)")
    ax.set_xlabel("Injected judge error rate")
    ax.set_ylabel("Agreement with oracle")
    ax.set_title("Compatibility-judge agreement vs. error rate")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", frameon=False)
    _save(fig, "fig8_classifier")


# ---------------------------------------------------------------------------


def main() -> None:
    main_path = RESULTS / "main_real.csv"
    if not main_path.exists():
        main_path = RESULTS / "main.csv"
    main_df = pd.read_csv(main_path)
    rho_df = pd.read_csv(RESULTS / "rho_sweep.csv")
    timing_df = pd.read_csv(RESULTS / "timing.csv")
    multi_df = pd.read_csv(RESULTS / "multi_injection.csv")
    noise_df = pd.read_csv(RESULTS / "noise.csv")
    scaling_df = pd.read_csv(RESULTS / "scaling.csv")
    clf_df = pd.read_csv(RESULTS / "classifier_accuracy.csv")

    fig_pareto(main_df)
    fig_rho_cost(main_df)
    fig_timing(timing_df)
    fig_revision_heatmap(main_df)
    fig_multi_injection(multi_df)
    fig_noise(noise_df)
    fig_scaling(scaling_df)
    fig_classifier(clf_df)

    print(f"wrote figures to {FIGDIR.resolve()}")
    for p in sorted(FIGDIR.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
