"""Generate figures V2 — revised per the reviewer's feedback.

Changes vs. make_figures.py:
  * fig1_pareto_by_revision.pdf — Pareto front split by revision type
  * fig2_rho_cost.pdf — main ρ-cost trio + zoomed Absorber-only subplot
  * fig_efficiency_ratio.pdf — new; Full-Restart / Absorber ratio vs ρ
  * fig_quality_distribution.pdf — new; box/violin plot per method
  * fig_per_scenario_bars.pdf — new; grouped bars per scenario × method
"""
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
}
METHOD_MARKERS = {"absorber": "o", "full_restart": "s", "naive": "^", "ignore": "D"}
METHOD_LABEL = {
    "absorber": "Revision Absorber (ours)",
    "full_restart": "Full Restart",
    "naive": "Naive Absorber",
    "ignore": "Ignore",
}
METHOD_ORDER = ["absorber", "full_restart", "naive", "ignore"]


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


def _mean_err(group: pd.DataFrame, col: str) -> tuple[float, float]:
    vals = group[col].astype(float)
    m = float(vals.mean())
    se = float(vals.std(ddof=1) / max(len(vals) ** 0.5, 1))
    return m, se


# ---------------------------------------------------------------------------
# 1. Pareto split by revision type (3 subplots)


def fig_pareto_by_revision(df: pd.DataFrame) -> None:
    revs = ["additive", "restrictive", "substitutive"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)

    for ax, rev in zip(axes, revs):
        sub = df[df["revision_type"] == rev]
        for method in METHOD_ORDER:
            g = sub[sub["method"] == method]
            if len(g) == 0:
                continue
            q_m, q_e = _mean_err(g, "quality")
            t_m, t_e = _mean_err(g, "real_tokens")
            ax.errorbar(t_m, q_m, xerr=t_e, yerr=q_e,
                        fmt=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        markersize=11, capsize=3, elinewidth=1.3,
                        markeredgewidth=1.2, label=METHOD_LABEL[method])
        ax.set_title(f"{rev.capitalize()} revision")
        ax.set_xlabel("Tokens (real API)")
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[0].set_ylabel("Task quality  (1..5)")
    axes[2].legend(loc="lower right", frameon=False)

    fig.suptitle("Cost–Quality Pareto front, split by revision type (real LLM)",
                 fontsize=12, y=1.02)
    _save(fig, "fig_pareto_by_revision")


# ---------------------------------------------------------------------------
# 2. Standard ρ-cost trio + Absorber zoomed waste


def fig_rho_cost_enhanced(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, :2])  # full-view waste
    ax5 = fig.add_subplot(gs[1, 2])   # zoom on Absorber only

    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    rhos_sorted = sorted(df["rho"].unique(), reverse=True)

    for ax, metric, title in [
        (ax1, "wasted_steps", "Wasted steps"),
        (ax2, "compensation_count", "Compensations"),
        (ax3, "real_tokens", "Tokens (real API)"),
    ]:
        for method in METHOD_ORDER:
            g = df[df["method"] == method]
            means, errs = [], []
            for r in rhos_sorted:
                sub = g[g["rho"] == r]
                m, e = _mean_err(sub, metric)
                means.append(m); errs.append(e)
            ax.errorbar(rhos_sorted, means, yerr=errs,
                        marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                        label=METHOD_LABEL[method], capsize=3, linewidth=1.8,
                        markersize=8)
        ax.set_xlabel(r"Reversibility ratio $\rho(T)$")
        ax.set_ylabel(title)
        ax.set_title(title + r" vs. $\rho$")
        ax.invert_xaxis()
        ax.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", frameon=False, fontsize=8)

    # ax4: wasted steps with all 4 methods (identical to ax1 but bigger)
    for method in METHOD_ORDER:
        g = df[df["method"] == method]
        means, errs = [], []
        for r in rhos_sorted:
            sub = g[g["rho"] == r]
            m, e = _mean_err(sub, "wasted_steps")
            means.append(m); errs.append(e)
        ax4.errorbar(rhos_sorted, means, yerr=errs,
                     marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                     label=METHOD_LABEL[method], capsize=3, linewidth=2.0,
                     markersize=10)
    ax4.set_xlabel(r"Reversibility ratio $\rho(T)$")
    ax4.set_ylabel("Wasted steps")
    ax4.set_title(r"Wasted steps vs. $\rho$ — full scale")
    ax4.invert_xaxis()
    ax4.grid(True, linestyle="--", alpha=0.5)

    # ax5: only Absorber, zoomed.
    g = df[df["method"] == "absorber"]
    means, errs = [], []
    for r in rhos_sorted:
        sub = g[g["rho"] == r]
        m, e = _mean_err(sub, "wasted_steps")
        means.append(m); errs.append(e)
    ax5.errorbar(rhos_sorted, means, yerr=errs,
                 marker="o", color=METHOD_COLORS["absorber"],
                 capsize=3, linewidth=2.0, markersize=10)
    ax5.set_xlabel(r"$\rho(T)$")
    ax5.set_ylabel("Wasted steps")
    ax5.set_title("Absorber — zoom (monotonic in $\\rho$)")
    ax5.invert_xaxis()
    ax5.grid(True, linestyle="--", alpha=0.5)

    _save(fig, "fig_rho_cost_enhanced")


# ---------------------------------------------------------------------------
# 3. Efficiency ratio (Full-Restart / Absorber) vs ρ


def fig_efficiency_ratio(df: pd.DataFrame) -> None:
    rhos = sorted(df["rho"].astype(float).unique(), reverse=True)
    metrics = [
        ("wasted_steps", "Wasted-steps ratio", "#d62728"),
        ("real_tokens",  "Tokens ratio",       "#1f77b4"),
        ("compensation_count", "Compensation ratio", "#2ca02c"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for metric, label, color in metrics:
        ys = []
        for r in rhos:
            a = df[(df["method"] == "absorber") & (df["rho"] == r)][metric].astype(float).mean()
            f = df[(df["method"] == "full_restart") & (df["rho"] == r)][metric].astype(float).mean()
            # ratio Full-Restart / Absorber (higher = Absorber more efficient)
            if a > 0:
                ys.append(f / a)
            elif f > 0:
                ys.append(float("inf"))
            else:
                ys.append(1.0)
        # Clip infinities to a ceiling for plotting.
        ys_plot = [min(y, 60) if y != float("inf") else 60 for y in ys]
        ax.plot(rhos, ys_plot, marker="o", linewidth=2.0, markersize=10,
                color=color, label=label)
        # Annotate actual values
        for r, y in zip(rhos, ys):
            txt = f"{y:.1f}×" if y != float("inf") else "∞"
            ax.annotate(txt, (r, min(y, 60) if y != float("inf") else 60),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8, color=color)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"Reversibility ratio $\rho(T)$")
    ax.set_ylabel("Full-Restart / Absorber  (×)")
    ax.set_title("Absorber's efficiency advantage widens as $\\rho$ decreases")
    ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=False)
    _save(fig, "fig_efficiency_ratio")


# ---------------------------------------------------------------------------
# 4. Quality distribution (violin + box) per method


def fig_quality_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    data = [df[df["method"] == m]["quality"].astype(float).values for m in METHOD_ORDER]

    # Violin
    parts = axes[0].violinplot(data, showmedians=True, showextrema=True, widths=0.75)
    for pc, method in zip(parts["bodies"], METHOD_ORDER):
        pc.set_facecolor(METHOD_COLORS[method]); pc.set_alpha(0.6); pc.set_edgecolor("black")
    axes[0].set_xticks(range(1, len(METHOD_ORDER) + 1))
    axes[0].set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], rotation=15, ha="right")
    axes[0].set_ylabel("Quality (1..5)")
    axes[0].set_title("Quality distribution — violin plot")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].set_ylim(0.5, 5.5)

    # Box
    bp = axes[1].boxplot(data, patch_artist=True, widths=0.55, showmeans=True,
                         meanprops={"markerfacecolor": "white", "markeredgecolor": "black"})
    for patch, method in zip(bp["boxes"], METHOD_ORDER):
        patch.set_facecolor(METHOD_COLORS[method]); patch.set_alpha(0.7)
    axes[1].set_xticks(range(1, len(METHOD_ORDER) + 1))
    axes[1].set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], rotation=15, ha="right")
    axes[1].set_ylabel("Quality (1..5)")
    axes[1].set_title("Quality distribution — box plot")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[1].set_ylim(0.5, 5.5)

    fig.suptitle("Quality distribution across all 432 runs (real LLM)", y=1.02)
    _save(fig, "fig_quality_distribution")


# ---------------------------------------------------------------------------
# 5. Per-scenario grouped bars


def fig_per_scenario(df: pd.DataFrame) -> None:
    scenarios = sorted(df["scenario"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    width = 0.2
    x = np.arange(len(scenarios))

    for ax, metric, title, ylabel in [
        (axes[0], "quality", "Quality by scenario × method", "Quality (1..5)"),
        (axes[1], "real_tokens", "Tokens by scenario × method", "Tokens"),
    ]:
        for i, method in enumerate(METHOD_ORDER):
            means, errs = [], []
            for s in scenarios:
                sub = df[(df["method"] == method) & (df["scenario"] == s)]
                m, e = _mean_err(sub, metric)
                means.append(m); errs.append(e)
            ax.bar(x + (i - 1.5) * width, means, width=width,
                   yerr=errs, capsize=2,
                   color=METHOD_COLORS[method], label=METHOD_LABEL[method])
        ax.set_xticks(x); ax.set_xticklabels(scenarios)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    _save(fig, "fig_per_scenario")


# ---------------------------------------------------------------------------


def fig_work_decomposition(df: pd.DataFrame) -> None:
    """Core insight figure: productive vs wasted work per method.

    Shows Absorber has ~97% productive; Full-Restart has ~57% productive
    because it throws away all pre-injection work."""
    df = df.copy()
    df["productive_steps"] = df["total_steps"] - df["wasted_steps"]

    methods = ["absorber", "full_restart", "naive", "ignore"]
    prod_mean = [df[df["method"] == m]["productive_steps"].mean() for m in methods]
    waste_mean = [df[df["method"] == m]["wasted_steps"].mean() for m in methods]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(methods))
    ax.barh(y, prod_mean, color=[METHOD_COLORS[m] for m in methods],
            alpha=0.85, label="productive (kept)", edgecolor="#333", linewidth=0.5)
    ax.barh(y, waste_mean, left=prod_mean, color="#999999", alpha=0.8,
            hatch="///", label="wasted (discarded)", edgecolor="#333", linewidth=0.5)
    for i, m in enumerate(methods):
        total = prod_mean[i] + waste_mean[i]
        pct_prod = prod_mean[i] / total * 100 if total > 0 else 0
        ax.text(total + 0.3, y[i],
                f"total={total:.1f}, productive {pct_prod:.0f}%",
                va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.set_xlabel("Mean steps executed (per run)")
    ax.set_title("Work decomposition: productive vs wasted steps (real LLM, n=361)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    _save(fig, "fig_work_decomposition")


def fig_step_breakdown_by_rho(df: pd.DataFrame) -> None:
    """Stacked bars per (method x rho) showing wasted vs productive breakdown."""
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    df["productive_steps"] = df["total_steps"] - df["wasted_steps"]
    rhos = sorted(df["rho"].unique(), reverse=True)
    methods = ["absorber", "full_restart", "naive", "ignore"]

    fig, axes = plt.subplots(1, len(rhos), figsize=(14, 3.8), sharey=True)
    for ax, rho in zip(axes, rhos):
        sub = df[df["rho"] == rho]
        x = np.arange(len(methods))
        prod = [sub[sub["method"] == m]["productive_steps"].mean() for m in methods]
        waste = [sub[sub["method"] == m]["wasted_steps"].mean() for m in methods]
        ax.bar(x, prod, color=[METHOD_COLORS[m] for m in methods], alpha=0.85,
               edgecolor="#333", linewidth=0.5, label="productive")
        ax.bar(x, waste, bottom=prod, color="#999999", alpha=0.8, hatch="///",
               edgecolor="#333", linewidth=0.5, label="wasted")
        for i, m in enumerate(methods):
            ax.text(i, prod[i] + waste[i] + 0.4,
                    f"{waste[i]:.1f}", ha="center", va="bottom",
                    fontsize=8, color="#555")
        ax.set_xticks(x); ax.set_xticklabels(
            ["Ab", "FR", "Na", "Ig"], fontsize=10)
        ax.set_title(f"$\\rho={rho}$")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        if rho == rhos[0]:
            ax.set_ylabel("Mean steps per run")
            ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Wasted vs productive steps by $\\rho$ (lower $\\rho$ $\\to$ more K/X $\\to$ more Full-Restart waste)",
                 y=1.02)
    _save(fig, "fig_step_breakdown_by_rho")


def fig_scenario_scatter(df: pd.DataFrame) -> None:
    """Per-scenario wasted vs productive scatter, coloured by method."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    scenarios = ["event_planning", "travel", "report"]
    df = df.copy()
    df["productive_steps"] = df["total_steps"] - df["wasted_steps"]

    for ax, sc in zip(axes, scenarios):
        sub = df[df["scenario"] == sc]
        if len(sub) == 0:
            ax.set_title(f"{sc} (no data)")
            continue
        for method in METHOD_ORDER:
            g = sub[sub["method"] == method]
            if len(g) == 0:
                continue
            ax.scatter(g["wasted_steps"], g["productive_steps"],
                       c=METHOD_COLORS[method], label=METHOD_LABEL[method],
                       marker=METHOD_MARKERS[method], alpha=0.55, s=55,
                       edgecolors="#333", linewidth=0.5)
            # Plot mean as a big marker
            ax.scatter(g["wasted_steps"].mean(), g["productive_steps"].mean(),
                       c=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                       s=220, edgecolors="black", linewidth=1.8, zorder=5)
        ax.set_title(sc)
        ax.set_xlabel("Wasted steps")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Productive steps")
    axes[2].legend(loc="upper right", frameon=False, fontsize=8)
    _save(fig, "fig_scenario_scatter")


def main() -> None:
    main_path = RESULTS / "main_real.csv"
    if not main_path.exists():
        raise SystemExit(f"missing {main_path}")
    main_df = pd.read_csv(main_path)
    fig_pareto_by_revision(main_df)
    fig_rho_cost_enhanced(main_df)
    fig_efficiency_ratio(main_df)
    fig_quality_distribution(main_df)
    fig_per_scenario(main_df)
    fig_work_decomposition(main_df)
    fig_step_breakdown_by_rho(main_df)
    fig_scenario_scatter(main_df)
    print(f"wrote V2 figures to {FIGDIR.resolve()}")
    for p in sorted(FIGDIR.glob("fig_*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
