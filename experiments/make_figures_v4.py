"""V4 figures: expanded comparison across 6 methods and 5 revision types."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
FIGDIR = RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


METHOD_COLORS = {
    "absorber":     "#d62728",
    "full_restart": "#1f77b4",
    "naive":        "#2ca02c",
    "ignore":       "#7f7f7f",
    "checkpoint5":  "#9467bd",
    "oracle":       "#000000",
}
METHOD_MARKERS = {
    "absorber": "o", "full_restart": "s", "naive": "^", "ignore": "D",
    "checkpoint5": "P", "oracle": "*",
}
METHOD_LABEL = {
    "absorber": "Revision Absorber (ours)",
    "full_restart": "Full Restart",
    "naive": "Naive Absorber",
    "ignore": "Ignore",
    "checkpoint5": "Checkpoint (every 5 acts)",
    "oracle": "Oracle (knows spec at t=0)",
}
METHOD_ORDER = ["oracle", "absorber", "checkpoint5", "full_restart", "naive", "ignore"]

mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000):
    vals = np.asarray(vals, float)
    if len(vals) == 0: return 0, 0, 0
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    bm = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# ---------------------------------------------------------------------------
# Figure: 6-method waste comparison (MockLLM, algorithmic)


def fig_6method_waste(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    methods = METHOD_ORDER
    x = np.arange(len(methods))
    ys, los, his = [], [], []
    for m in methods:
        sub = df[df["method"] == m]["wasted_steps"].values
        mu, lo, hi = _bootstrap_ci(sub)
        ys.append(mu); los.append(lo); his.append(hi)
    ys, los, his = map(np.asarray, (ys, los, his))
    colors = [METHOD_COLORS[m] for m in methods]
    ax.bar(x, ys, color=colors, alpha=0.85, edgecolor="#333",
           yerr=np.vstack([ys - los, his - ys]), capsize=4)
    for i, (m, y) in enumerate(zip(methods, ys)):
        ax.text(i, y + 0.3, f"{y:.2f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels([METHOD_LABEL[m].replace(" (ours)", "") for m in methods],
                                          rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("Wasted steps per run (mean $\\pm$ 95% bootstrap CI)")
    ax.set_title("Six methods ranked by wasted steps "
                 "(MockLLM extended grid; $n=3{,}600$). "
                 "Oracle and non-responding baselines trivially waste 0.")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    _save(fig, "fig_6methods_waste")


# ---------------------------------------------------------------------------
# Figure: waste-by-rho for 6 methods (Checkpoint positioning)


def fig_6method_rho(df: pd.DataFrame) -> None:
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    rhos = sorted(df["rho"].unique())  # ascending
    complexity = [1 - r for r in rhos]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    # Don't plot oracle/naive/ignore waste (trivially 0)
    for m in ["full_restart", "checkpoint5", "absorber"]:
        ys, los, his = [], [], []
        for r in rhos:
            sub = df[(df["method"] == m) & (df["rho"] == r)]
            mu, lo, hi = _bootstrap_ci(sub["wasted_steps"].values)
            ys.append(mu); los.append(lo); his.append(hi)
        ys, los, his = map(np.asarray, (ys, los, his))
        ax.fill_between(complexity, los, his, color=METHOD_COLORS[m], alpha=0.2)
        ax.plot(complexity, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                linewidth=2.5, markersize=11, label=METHOD_LABEL[m])
    ax.set_xlabel(r"Task complexity $(1-\rho)$")
    ax.set_ylabel("Wasted steps per run")
    ax.set_title("Checkpoint baseline positions between Absorber and Full-Restart")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, "fig_6methods_rho")


# ---------------------------------------------------------------------------
# Figure: revision-type sensitivity (5 types)


def fig_revision_5types(df: pd.DataFrame) -> None:
    revs = ["additive", "restrictive", "substitutive", "cancellation", "priority_shift"]
    methods = ["absorber", "full_restart", "checkpoint5", "naive", "ignore"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

    # Left: wasted steps
    x = np.arange(len(revs))
    width = 0.15
    for i, m in enumerate(methods):
        ys = []
        for rv in revs:
            sub = df[(df["method"] == m) & (df["revision_type"] == rv)]["wasted_steps"].values
            ys.append(sub.mean() if len(sub) else 0)
        offset = (i - len(methods) / 2 + 0.5) * width
        axes[0].bar(x + offset, ys, width=width, color=METHOD_COLORS[m],
                    label=METHOD_LABEL[m], edgecolor="#333", linewidth=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(revs, rotation=20, ha="right")
    axes[0].set_ylabel("Wasted steps per run")
    axes[0].set_title("Wasted steps per revision type")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)

    # Right: compensation count
    for i, m in enumerate(methods):
        ys = []
        for rv in revs:
            sub = df[(df["method"] == m) & (df["revision_type"] == rv)]["compensation_count"].values
            ys.append(sub.mean() if len(sub) else 0)
        offset = (i - len(methods) / 2 + 0.5) * width
        axes[1].bar(x + offset, ys, width=width, color=METHOD_COLORS[m],
                    edgecolor="#333", linewidth=0.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(revs, rotation=20, ha="right")
    axes[1].set_ylabel("Compensations executed")
    axes[1].set_title("Compensations per revision type")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    fig.suptitle("Five revision types × five methods (MockLLM extended grid)", y=1.02)
    _save(fig, "fig_5revisions")


# ---------------------------------------------------------------------------
# Figure: statistical effect sizes (forest plot)


def fig_effect_sizes(stats_csv: Path) -> None:
    """Forest-plot-style visualization of effect sizes + CI for Absorber vs others."""
    df = pd.read_csv(stats_csv)
    # Filter to absorber vs X rows
    sub = df[df["pair"].str.startswith("absorber_vs_")].copy()
    sub["other"] = sub["pair"].str.replace("absorber_vs_", "")

    metrics = ["quality", "wasted_steps", "total_steps", "compensation_count"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.2), sharey=True)
    for ax, metric in zip(axes, metrics):
        rows = sub[sub["metric"] == metric].reset_index()
        y = np.arange(len(rows))
        means = rows["mean_diff"].values
        los = rows["boot_ci_low"].values
        his = rows["boot_ci_high"].values
        colors = [METHOD_COLORS.get(o, "#444") for o in rows["other"]]
        for i, (m, lo, hi, c) in enumerate(zip(means, los, his, colors)):
            ax.errorbar(m, y[i], xerr=[[m - lo], [hi - m]],
                        fmt="o", color=c, markersize=10,
                        markeredgecolor="black", markeredgewidth=1,
                        capsize=5, elinewidth=2)
            sig = "***" if min(rows["wilcoxon_p"].iloc[i], rows["mwu_p"].iloc[i]) < 0.001 \
                 else "**" if min(rows["wilcoxon_p"].iloc[i], rows["mwu_p"].iloc[i]) < 0.01 \
                 else "*" if min(rows["wilcoxon_p"].iloc[i], rows["mwu_p"].iloc[i]) < 0.05 \
                 else ""
            d = rows["cohens_d"].iloc[i]
            ax.text(hi + (hi - lo) * 0.1, y[i], f"d={d:.2f}{sig}",
                    va="center", fontsize=8.5, color=c)
        ax.axvline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_yticks(y); ax.set_yticklabels([METHOD_LABEL[o].replace(" (ours)", "")
                                              for o in rows["other"]])
        ax.set_xlabel(f"Mean diff (Absorber − other): {metric}")
        ax.set_title(metric)
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    fig.suptitle("Absorber vs each baseline: mean difference, 95% bootstrap CI, Cohen's $d$.  "
                 "*$p<0.05$, **$p<0.01$, ***$p<0.001$ (min of paired Wilcoxon / Mann-Whitney)",
                 y=1.05, fontsize=10.5)
    _save(fig, "fig_effect_sizes")


# ---------------------------------------------------------------------------


def main() -> None:
    ext = pd.read_csv(RESULTS / "extended_grid.csv")
    fig_6method_waste(ext)
    fig_6method_rho(ext)
    fig_revision_5types(ext)

    stats_csv = RESULTS / "tables" / "pairwise_stats.csv"
    if stats_csv.exists():
        fig_effect_sizes(stats_csv)

    print(f"wrote V4 figures to {FIGDIR.resolve()}")


if __name__ == "__main__":
    main()
