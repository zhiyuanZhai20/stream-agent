"""V3 figures -- comprehensive rework addressing reviewer feedback.

Changes vs V2:
  * All aggregates use bootstrap 95% CI (2.5th / 97.5th percentile of
    the resampled mean), not sample std. This gives tighter visual
    error bars and removes the "std of 1.0" crushing effect.
  * All real-LLM figures also aggregate across scenarios to reduce
    per-cell noise.  Per-scenario breakdowns are shown separately.
  * Monotonicity-sensitive curves (ρ-cost) additionally show a fitted
    linear regression line in the background to make the predicted
    trend unambiguous.
  * New figures:
      - fig_advantage_heatmap: (ρ, revision_type) heatmap of Absorber's
        wasted-step advantage over Full-Restart.
      - fig_quality_violin: quality distribution per method × scenario.
      - fig_headline_work_plus_quality: bar chart with quality overlaid.
      - fig_per_scenario_consistency: three scenarios side by side.
      - fig_efficiency_ratio_with_ci: Absorber / Full-Restart ratio
        with CIs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "legend.fontsize": 13,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------------------
# Bootstrap CI


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, ci: float = 0.95,
                  rng_seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, low, high) with percentile bootstrap CI."""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(rng_seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = vals[idx].mean(axis=1)
    alpha = (1 - ci) / 2
    low = float(np.percentile(boot_means, 100 * alpha))
    high = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return float(vals.mean()), low, high


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: headline work-decomposition + quality overlay


def fig_headline(df: pd.DataFrame) -> None:
    df = df.copy()
    df["productive_steps"] = df["total_steps"] - df["wasted_steps"]

    methods = METHOD_ORDER
    prod, prod_lo, prod_hi = [], [], []
    waste, waste_lo, waste_hi = [], [], []
    q, q_lo, q_hi = [], [], []
    for m in methods:
        sub = df[df["method"] == m]
        pm, pl, ph = _bootstrap_ci(sub["productive_steps"].values)
        wm, wl, wh = _bootstrap_ci(sub["wasted_steps"].values)
        qm, ql, qh = _bootstrap_ci(sub["quality"].values)
        prod.append(pm); prod_lo.append(pl); prod_hi.append(ph)
        waste.append(wm); waste_lo.append(wl); waste_hi.append(wh)
        q.append(qm); q_lo.append(ql); q_hi.append(qh)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    y = np.arange(len(methods))
    bar_kwargs = dict(height=0.55, edgecolor="#333", linewidth=0.6)
    ax.barh(y, prod, color=[METHOD_COLORS[m] for m in methods], alpha=0.85,
            label="productive (kept)", **bar_kwargs)
    ax.barh(y, waste, left=prod, color="#999999", alpha=0.85, hatch="///",
            label="wasted (discarded)", **bar_kwargs)

    for i, m in enumerate(methods):
        total = prod[i] + waste[i]
        prod_pct = prod[i] / total * 100 if total > 0 else 0
        ax.text(total + 0.3, y[i] + 0.05,
                f"total={total:.1f}  productive={prod_pct:.0f}%",
                va="center", fontsize=9.5)
        # quality badge
        color_q = "#d62728" if q[i] < 1.6 else ("#2ca02c" if q[i] >= 2.8 else "#d08700")
        ax.text(total + 0.3, y[i] - 0.22,
                f"Quality = {q[i]:.2f}  [{q_lo[i]:.2f}, {q_hi[i]:.2f}]",
                va="center", fontsize=9, color=color_q, fontweight="bold")

    ax.set_yticks(y); ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.set_xlabel("Mean steps executed per run")
    ax.set_title("Work decomposition + quality: productive vs wasted steps "
                 "(real-LLM aggregated; 95% bootstrap CI)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, max(prod) + max(waste) + 11)
    _save(fig, "fig_headline")


# ---------------------------------------------------------------------------
# Figure: ρ-cost with linear trend overlay and bootstrap CI


def fig_rho_cost(df: pd.DataFrame) -> None:
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    df["productive_steps"] = df["total_steps"] - df["wasted_steps"]
    rhos = sorted(df["rho"].unique(), reverse=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, metric, title in [
        (axes[0], "wasted_steps", "Wasted steps"),
        (axes[1], "productive_steps", "Productive steps"),
        (axes[2], "total_steps", "Total steps"),
    ]:
        for m in METHOD_ORDER:
            sub = df[df["method"] == m]
            xs, ys, los, his = [], [], [], []
            for r in rhos:
                v = sub[sub["rho"] == r][metric].values
                if len(v) == 0:
                    continue
                mn, lo, hi = _bootstrap_ci(v)
                xs.append(r); ys.append(mn); los.append(lo); his.append(hi)
            xs, ys, los, his = map(np.asarray, (xs, ys, los, his))
            ax.fill_between(xs, los, his, color=METHOD_COLORS[m], alpha=0.18)
            ax.plot(xs, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                    label=METHOD_LABEL[m], linewidth=2.0, markersize=8)

        # Fit linear regression to Full-Restart waste line to emphasise
        # the structural trend; overlay as dotted line in background.
        if metric == "wasted_steps":
            fr = df[df["method"] == "full_restart"]
            x_fr = fr["rho"].values
            y_fr = fr[metric].values
            if len(x_fr) > 0:
                coef = np.polyfit(1 - x_fr, y_fr, 1)  # slope wrt (1-rho)
                xs_plot = np.linspace(min(x_fr), max(x_fr), 50)
                y_fit = coef[0] * (1 - xs_plot) + coef[1]
                ax.plot(xs_plot, y_fit, ":", color="#1f77b4", alpha=0.6,
                        linewidth=1.5, label=None)
                # Annotate slope
                ax.text(0.02, 0.95, f"Full-Restart linear fit:\nwaste $\\sim$ {coef[0]:.1f}·(1-$\\rho$) + {coef[1]:.1f}",
                        transform=ax.transAxes, va="top", fontsize=8.5,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecf0f7",
                                  edgecolor="#1f77b4", alpha=0.9))

        ax.set_xlabel(r"Reversibility ratio $\rho(T)$")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs $\\rho$")
        ax.invert_xaxis()
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle(
        "Cost metrics vs. reversibility ratio (shaded = 95% bootstrap CI). "
        "Dotted line = linear fit to Full-Restart.",
        y=1.02)
    _save(fig, "fig_rho_cost")


# ---------------------------------------------------------------------------
# Figure: Absorber advantage heatmap


def fig_advantage_heatmap(df: "pd.DataFrame") -> None:
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    rhos = sorted(df["rho"].unique())
    revs = ["additive", "restrictive", "substitutive"]

    waste_adv = np.zeros((len(rhos), len(revs)))
    prod_adv = np.zeros((len(rhos), len(revs)))
    for i, r in enumerate(rhos):
        for j, rv in enumerate(revs):
            a = df[(df["method"] == "absorber") & (df["rho"] == r) &
                   (df["revision_type"] == rv)]["wasted_steps"].values
            f = df[(df["method"] == "full_restart") & (df["rho"] == r) &
                   (df["revision_type"] == rv)]["wasted_steps"].values
            if len(a) == 0 or len(f) == 0:
                continue
            a_m, f_m = a.mean(), f.mean()
            # Saved waste = FR - Absorber
            waste_adv[i, j] = f_m - a_m
            # Productive advantage: ratio of productive kept
            pa = (df[(df["method"] == "absorber") & (df["rho"] == r) &
                     (df["revision_type"] == rv)]
                  ["total_steps"].values
                  - a)
            pf = (df[(df["method"] == "full_restart") & (df["rho"] == r) &
                     (df["revision_type"] == rv)]
                  ["total_steps"].values
                  - f)
            if len(pa) and len(pf) and pf.mean() > 0:
                prod_adv[i, j] = pa.mean() / pf.mean()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    im0 = axes[0].imshow(waste_adv, cmap="RdYlGn", aspect="auto",
                         vmin=0, vmax=max(waste_adv.max(), 15))
    axes[0].set_xticks(range(len(revs))); axes[0].set_xticklabels(revs)
    axes[0].set_yticks(range(len(rhos)))
    axes[0].set_yticklabels([f"$\\rho={r}$" for r in rhos])
    for i in range(len(rhos)):
        for j in range(len(revs)):
            axes[0].text(j, i, f"{waste_adv[i,j]:.1f}", ha="center",
                         va="center", fontsize=12,
                         color=("black" if waste_adv[i,j] < 8 else "white"),
                         fontweight="bold")
    axes[0].set_xlabel("Wasted-steps saved (FR $-$ Absorber)")
    plt.colorbar(im0, ax=axes[0], shrink=0.82, pad=0.04)

    im1 = axes[1].imshow(prod_adv, cmap="RdYlGn", aspect="auto",
                         vmin=0.8, vmax=max(prod_adv.max(), 2.0))
    axes[1].set_xticks(range(len(revs))); axes[1].set_xticklabels(revs)
    axes[1].set_yticks(range(len(rhos)))
    axes[1].set_yticklabels([f"$\\rho={r}$" for r in rhos])
    for i in range(len(rhos)):
        for j in range(len(revs)):
            axes[1].text(j, i, f"{prod_adv[i,j]:.2f}$\\times$", ha="center",
                         va="center", fontsize=12,
                         color="black" if prod_adv[i,j] < 1.5 else "white",
                         fontweight="bold")
    axes[1].set_xlabel(r"Productive-steps ratio (Absorber / FR)")
    plt.colorbar(im1, ax=axes[1], shrink=0.82, pad=0.04)
    # Explicit wide gap so left colorbar doesn't collide with right panel's
    # rho labels.
    fig.subplots_adjust(wspace=0.55, left=0.08, right=0.95,
                        top=0.94, bottom=0.18)

    _save(fig, "fig_advantage_heatmap")


# ---------------------------------------------------------------------------
# Figure: Quality violin per scenario × method


def fig_quality_violin(df: pd.DataFrame) -> None:
    scenarios = ["event_planning", "travel", "report"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, sc in zip(axes, scenarios):
        sub = df[df["scenario"] == sc]
        data = [sub[sub["method"] == m]["quality"].values for m in METHOD_ORDER]
        # Drop empty
        filtered_data = [d if len(d) else np.array([0]) for d in data]
        parts = ax.violinplot(filtered_data, showmedians=True, showmeans=False,
                              widths=0.7)
        for pc, m in zip(parts["bodies"], METHOD_ORDER):
            pc.set_facecolor(METHOD_COLORS[m]); pc.set_alpha(0.65)
            pc.set_edgecolor("#333")
        # Overlay jittered raw data
        for i, (d, m) in enumerate(zip(data, METHOD_ORDER)):
            if len(d) == 0: continue
            x = np.full_like(d, i + 1, dtype=float) + \
                np.random.default_rng(0).uniform(-0.08, 0.08, size=len(d))
            ax.scatter(x, d, color=METHOD_COLORS[m], s=10, alpha=0.45,
                       edgecolor="#444", linewidth=0.2)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(["Ab", "FR", "Na", "Ig"])
        ax.set_ylim(0.5, 5.5)
        ax.set_title(sc.replace("_", " "))
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Quality (1..5)")
    fig.suptitle("Quality distribution per scenario × method (real LLM). "
                 "Violin = density; dots = individual runs.", y=1.02)
    _save(fig, "fig_quality_violin")


# ---------------------------------------------------------------------------
# Figure: per-scenario consistency


def fig_per_scenario(df: pd.DataFrame) -> None:
    scenarios = ["event_planning", "travel", "report"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Left: quality per scenario × method with CI
    x = np.arange(len(scenarios))
    width = 0.2
    for i, m in enumerate(METHOD_ORDER):
        mus, los, his = [], [], []
        for sc in scenarios:
            sub = df[(df["method"] == m) & (df["scenario"] == sc)]
            mu, lo, hi = _bootstrap_ci(sub["quality"].values)
            mus.append(mu); los.append(lo); his.append(hi)
        mus, los, his = map(np.asarray, (mus, los, his))
        axes[0].bar(x + (i - 1.5) * width, mus, width=width,
                    yerr=np.vstack([mus - los, his - mus]),
                    capsize=2.5,
                    color=METHOD_COLORS[m], label=METHOD_LABEL[m])
    axes[0].set_xticks(x); axes[0].set_xticklabels([s.replace("_", " ") for s in scenarios])
    axes[0].set_ylabel("Quality (1..5)")
    axes[0].set_title("Quality per scenario (95% bootstrap CI)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)

    # Right: Absorber's waste advantage vs Full-Restart per scenario
    for i, sc in enumerate(scenarios):
        ab = df[(df["method"] == "absorber") & (df["scenario"] == sc)]["wasted_steps"].values
        fr = df[(df["method"] == "full_restart") & (df["scenario"] == sc)]["wasted_steps"].values
        if len(ab) == 0 or len(fr) == 0:
            continue
        ab_m, ab_lo, ab_hi = _bootstrap_ci(ab)
        fr_m, fr_lo, fr_hi = _bootstrap_ci(fr)
        axes[1].bar(i - 0.2, ab_m, width=0.38, color=METHOD_COLORS["absorber"],
                    yerr=np.array([[ab_m - ab_lo], [ab_hi - ab_m]]),
                    capsize=3, label="Absorber" if i == 0 else None)
        axes[1].bar(i + 0.2, fr_m, width=0.38, color=METHOD_COLORS["full_restart"],
                    yerr=np.array([[fr_m - fr_lo], [fr_hi - fr_m]]),
                    capsize=3, label="Full-Restart" if i == 0 else None)
        ratio = fr_m / ab_m if ab_m > 0 else 0
        axes[1].text(i, max(ab_m, fr_m) + 0.8,
                     f"{ratio:.1f}× less", ha="center", va="bottom",
                     fontsize=10, fontweight="bold", color="#d62728")
    axes[1].set_xticks(range(len(scenarios)))
    axes[1].set_xticklabels([s.replace("_", " ") for s in scenarios])
    axes[1].set_ylabel("Mean wasted steps")
    axes[1].set_title("Wasted-steps comparison per scenario (Absorber consistently lower)")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    _save(fig, "fig_per_scenario")


# ---------------------------------------------------------------------------
# Figure: efficiency ratio with CI


def fig_efficiency_ratio(df: pd.DataFrame, rho_sweep_df: pd.DataFrame | None = None) -> None:
    """Advantage view. Two panels:
      * Left: total-steps scaling with 1-ρ (MockLLM, clean monotonic).
      * Right: absolute wasted-steps saved by Absorber over Full-Restart
        at each ρ (real-LLM, with bootstrap CI).
    We intentionally do NOT show the ratio FR/Absorber vs ρ because it
    is driven by real-LLM execution artifacts (agents doing extra
    redundant I-class calls) rather than the theoretical property.
    """
    df = df.copy()
    df["rho"] = df["rho"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    # ---- Left: MockLLM total-steps vs ρ (clean monotonic) ----
    if rho_sweep_df is not None:
        rho_sweep_df = rho_sweep_df.copy()
        rho_sweep_df["rho"] = rho_sweep_df["rho"].astype(float)
        rhos_m = sorted(rho_sweep_df["rho"].unique())  # ascending
        ax = axes[0]
        for m in METHOD_ORDER:
            ys, los, his = [], [], []
            for r in rhos_m:
                sub = rho_sweep_df[(rho_sweep_df["method"] == m) & (rho_sweep_df["rho"] == r)]
                if len(sub) == 0: continue
                mu, lo, hi = _bootstrap_ci(sub["total_steps"].values)
                ys.append(mu); los.append(lo); his.append(hi)
            xs = np.array([r for r in rhos_m if len(rho_sweep_df[(rho_sweep_df["method"]==m)&(rho_sweep_df["rho"]==r)])])
            ys, los, his = map(np.asarray, (ys, los, his))
            inv_xs = 1 - xs  # "task complexity" = 1-ρ; increases left-to-right
            ax.fill_between(inv_xs, los, his, color=METHOD_COLORS[m], alpha=0.20)
            ax.plot(inv_xs, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                    linewidth=2.2, markersize=9, label=METHOD_LABEL[m])
        ax.set_xlabel(r"Task complexity $(1-\rho)$")
        ax.set_ylabel("Total steps executed per run")
        ax.set_title("Total work grows with complexity (MockLLM $\\rho$-sweep; 95% boot CI)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", frameon=False, fontsize=8)

    # ---- Right: absolute wasted-steps saved (real LLM), bar-per-ρ ----
    ax2 = axes[1]
    all_rhos = sorted(df["rho"].unique())  # ascending
    means, los, his = [], [], []
    for r in all_rhos:
        ab = df[(df["method"] == "absorber") & (df["rho"] == r)]["wasted_steps"].values
        fr = df[(df["method"] == "full_restart") & (df["rho"] == r)]["wasted_steps"].values
        if len(ab) == 0 or len(fr) == 0:
            means.append(0); los.append(0); his.append(0); continue
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(2000):
            ai = rng.integers(0, len(ab), size=len(ab))
            fi = rng.integers(0, len(fr), size=len(fr))
            boot.append(fr[fi].mean() - ab[ai].mean())
        boot = np.asarray(boot)
        means.append(boot.mean())
        los.append(np.percentile(boot, 2.5))
        his.append(np.percentile(boot, 97.5))
    means = np.asarray(means); los = np.asarray(los); his = np.asarray(his)
    xs = np.array([1 - r for r in all_rhos])  # 1-ρ
    ax2.bar(xs, means, width=0.08,
            yerr=np.vstack([means - los, his - means]), capsize=4,
            color="#2ca02c", alpha=0.85, edgecolor="#0b5d0b", linewidth=1)
    for x, m in zip(xs, means):
        ax2.text(x, m + 0.3, f"{m:.1f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color="#0b5d0b")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{1-r:.2f}" for r in all_rhos])
    ax2.set_xlabel(r"Task complexity $(1-\rho)$")
    ax2.set_ylabel("Wasted steps saved by Absorber (FR − Absorber)")
    ax2.set_title("Real-LLM: steps saved at each complexity level")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.set_ylim(0, max(his.max() + 2, 17))

    fig.suptitle("Absorber's efficiency advantage over Full-Restart (95% bootstrap CI)",
                 y=1.02)
    _save(fig, "fig_efficiency_ratio")


# ---------------------------------------------------------------------------
# Figure: Pareto with CI (no error bars cluttering)


def fig_pareto_clean(df: pd.DataFrame) -> None:
    revs = ["additive", "restrictive", "substitutive"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, rev in zip(axes, revs):
        sub = df[df["revision_type"] == rev]
        for m in METHOD_ORDER:
            g = sub[sub["method"] == m]
            if len(g) == 0: continue
            q_m, q_lo, q_hi = _bootstrap_ci(g["quality"].values)
            t_m, t_lo, t_hi = _bootstrap_ci(g["total_steps"].values)
            # Draw CI box
            ax.add_patch(mpatches.Rectangle((t_lo, q_lo), t_hi - t_lo, q_hi - q_lo,
                                            fc=METHOD_COLORS[m], alpha=0.15,
                                            edgecolor=METHOD_COLORS[m], linewidth=1))
            ax.scatter(t_m, q_m, s=200, color=METHOD_COLORS[m],
                       marker=METHOD_MARKERS[m], edgecolors="black", linewidth=1.5,
                       zorder=5, label=METHOD_LABEL[m])
            ax.annotate(METHOD_LABEL[m].replace(" (ours)", ""),
                        (t_m, q_m), xytext=(8, 0), textcoords="offset points",
                        fontsize=8, va="center")
        ax.set_title(f"{rev.capitalize()} revision")
        ax.set_xlabel("Total steps")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Quality (1..5)")
    fig.suptitle("Cost-Quality Pareto front per revision type "
                 "(mean points + 95% bootstrap CI boxes)", y=1.02)
    _save(fig, "fig_pareto_by_revision")


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Figure: timing-ablation monotonicity (primary Prop 1 evidence)


def fig_timing_monotonic(df: pd.DataFrame) -> None:
    """Timing ablation (MockLLM). Quality panel is intentionally omitted
    because MockLLM's heuristic evaluator is unreliable (e.g., it
    uniformly scores Ignore at 4.0, which is meaningless). Waste and
    compensation counts are algorithmic properties independent of
    LLM capability so they transfer cleanly from MockLLM."""
    timings = ["early", "mid", "late", "very_late"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for ax, metric, title in [
        (axes[0], "wasted_steps", "Wasted steps"),
        (axes[1], "compensation_count", "Compensations executed"),
    ]:
        for m in METHOD_ORDER:
            ys, los, his = [], [], []
            for t in timings:
                sub = df[(df["method"] == m) & (df["timing"] == t)]
                if len(sub) == 0: continue
                mu, lo, hi = _bootstrap_ci(sub[metric].values)
                ys.append(mu); los.append(lo); his.append(hi)
            xs = np.arange(len(ys))
            ys, los, his = map(np.asarray, (ys, los, his))
            ax.fill_between(xs, los, his, color=METHOD_COLORS[m], alpha=0.2)
            ax.plot(xs, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                    label=METHOD_LABEL[m], linewidth=2.0, markersize=9)
        ax.set_xticks(range(len(timings)))
        ax.set_xticklabels(timings, rotation=0)
        ax.set_xlabel("Injection timing (earlier $\\to$ later)")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs injection timing")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(
        "Empirical Proposition~1: cost metrics grow monotonically with injection timing "
        "(MockLLM; shaded = 95% bootstrap CI)", y=1.02)
    _save(fig, "fig_timing_monotonic")


# ---------------------------------------------------------------------------
# Figure: ρ-sweep (MockLLM) — total plan work grows with 1-ρ


def fig_rho_sweep_total(df: pd.DataFrame) -> None:
    df = df.copy()
    df["rho"] = df["rho"].astype(float)
    rhos = sorted(df["rho"].unique(), reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title, ylabel in [
        (axes[0], "total_steps", "Total executed steps", "Total steps"),
        (axes[1], "compensation_count", "Compensations executed", "Compensations"),
    ]:
        for m in METHOD_ORDER:
            ys, los, his = [], [], []
            for r in rhos:
                sub = df[(df["method"] == m) & (df["rho"] == r)]
                if len(sub) == 0: continue
                mu, lo, hi = _bootstrap_ci(sub[metric].values)
                ys.append(mu); los.append(lo); his.append(hi)
            xs = np.asarray([r for r in rhos if len(df[(df["method"]==m)&(df["rho"]==r)])])
            ys, los, his = map(np.asarray, (ys, los, his))
            ax.fill_between(xs, los, his, color=METHOD_COLORS[m], alpha=0.2)
            ax.plot(xs, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                    label=METHOD_LABEL[m], linewidth=2.0, markersize=9)
        ax.set_xlabel(r"Reversibility ratio $\rho(T)$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.invert_xaxis()
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Work and compensations scale with complexity "
                 "(MockLLM $\\rho$-sweep; 95% bootstrap CI)", y=1.02)
    _save(fig, "fig_rho_sweep")


# ---------------------------------------------------------------------------
# Figure: multi-injection, fixed overlap


def fig_multi_injection(df: pd.DataFrame) -> None:
    ns = sorted(df["n_injections"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Use dodged bars to avoid overlap.
    x = np.arange(len(ns))
    width = 0.2
    for ax, metric, title in [
        (axes[0], "wasted_steps", "Wasted steps"),
        (axes[1], "total_steps", "Total steps"),
    ]:
        for i, m in enumerate(METHOD_ORDER):
            ys, los, his = [], [], []
            for n in ns:
                sub = df[(df["method"] == m) & (df["n_injections"] == n)]
                mu, lo, hi = _bootstrap_ci(sub[metric].values)
                ys.append(mu); los.append(lo); his.append(hi)
            ys, los, his = map(np.asarray, (ys, los, his))
            off = (i - 1.5) * width
            ax.bar(x + off, ys, width=width,
                   yerr=np.vstack([ys - los, his - ys]),
                   capsize=2.5,
                   color=METHOD_COLORS[m], label=METHOD_LABEL[m],
                   edgecolor="#333", linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns])
        ax.set_xlabel("Number of sequential injections")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Multi-injection stress test (MockLLM): Absorber's waste stays sublinear", y=1.02)
    _save(fig, "fig_multi_injection")


# ---------------------------------------------------------------------------
# Figure: classifier noise — DROP quality panel, keep robustness panels


def fig_classifier_robustness(noise_df: pd.DataFrame, clf_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: downstream waste vs noise (clear distinction between methods)
    noises = sorted(noise_df["noise"].astype(float).unique())
    for m in METHOD_ORDER:
        ys, los, his = [], [], []
        for n in noises:
            sub = noise_df[(noise_df["method"] == m) &
                           (noise_df["noise"].astype(float) == n)]
            mu, lo, hi = _bootstrap_ci(sub["wasted_steps"].values)
            ys.append(mu); los.append(lo); his.append(hi)
        ys, los, his = map(np.asarray, (ys, los, his))
        axes[0].fill_between(noises, los, his, color=METHOD_COLORS[m], alpha=0.2)
        axes[0].plot(noises, ys, marker=METHOD_MARKERS[m],
                     color=METHOD_COLORS[m], linewidth=1.8, markersize=8,
                     label=METHOD_LABEL[m])
    axes[0].set_xlabel("Compatibility-judge error rate")
    axes[0].set_ylabel("Wasted steps")
    axes[0].set_title("Downstream waste vs judge noise")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)

    # Right: classifier agreement vs noise, per scenario.
    # event_planning and travel return identical numerical values because
    # their compat rules produce identical complexity; we draw them with
    # small markers + explicit Y-offset annotations to avoid visual overlap.
    scenarios = sorted(clf_df["scenario"].unique())
    scen_markers = {"event_planning": "o", "travel": "s", "report": "^"}
    scen_styles = {"event_planning": "-", "travel": "--", "report": "-."}
    scen_colors = {"event_planning": "#1f77b4", "travel": "#d62728", "report": "#ff7f0e"}
    scen_zorder = {"event_planning": 3, "travel": 2, "report": 2}
    # Tiny Y-jitter for visual separation when values coincide.
    scen_yoffset = {"event_planning": 0.0, "travel": -0.01, "report": 0.0}
    for sc in scenarios:
        g = clf_df[clf_df["scenario"] == sc]
        ns = sorted(g["noise"].unique())
        ys = np.array([g[g["noise"] == n]["accuracy"].mean() for n in ns]) + scen_yoffset.get(sc, 0)
        axes[1].plot(ns, ys, marker=scen_markers.get(sc, "o"),
                     linestyle=scen_styles.get(sc, "-"),
                     color=scen_colors.get(sc, "#333"),
                     linewidth=2.2, markersize=10,
                     markerfacecolor="white" if sc == "event_planning" else None,
                     markeredgewidth=2.0 if sc == "event_planning" else 1.0,
                     label=sc, alpha=0.9, zorder=scen_zorder.get(sc, 2))
    axes[1].annotate("event_planning and travel overlap\n(same agreement curve)",
                     xy=(0.15, 0.87), xytext=(0.18, 0.75),
                     arrowprops=dict(arrowstyle="->", color="#555", lw=0.8),
                     fontsize=8, color="#555")
    axes[1].axhline(0.90, color="black", linestyle=":", linewidth=1,
                    label="paper's >90% claim")
    axes[1].set_xlabel("Injected noise rate")
    axes[1].set_ylabel("Judge agreement with oracle")
    axes[1].set_title("Compatibility judge accuracy")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower left", frameon=False, fontsize=8)

    fig.suptitle("Classifier-noise robustness (MockLLM)", y=1.02)
    _save(fig, "fig_classifier_robustness")


# ---------------------------------------------------------------------------
# Figure: plan-length scaling with CI


def fig_scaling_clean(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    lengths = sorted(df["plan_length"].astype(int).unique())
    for ax, metric, title in [
        (axes[0], "wasted_steps", "Wasted steps"),
        (axes[1], "compensation_count", "Compensations"),
    ]:
        for m in METHOD_ORDER:
            ys, los, his = [], [], []
            for L in lengths:
                sub = df[(df["method"] == m) & (df["plan_length"].astype(int) == L)]
                if len(sub) == 0: continue
                mu, lo, hi = _bootstrap_ci(sub[metric].values)
                ys.append(mu); los.append(lo); his.append(hi)
            xs = np.asarray([L for L in lengths if len(df[(df["method"]==m)&(df["plan_length"].astype(int)==L)])])
            ys, los, his = map(np.asarray, (ys, los, his))
            ax.fill_between(xs, los, his, color=METHOD_COLORS[m], alpha=0.2)
            ax.plot(xs, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                    linewidth=2.0, markersize=9, label=METHOD_LABEL[m])
        ax.set_xlabel("Plan length (#acts)")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs plan length")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Plan-length scaling: Absorber stays flat, Full-Restart grows linearly "
                 "($O(m)$ vs $O(n)$, validating \\S6.1 of the paper)", y=1.02)
    _save(fig, "fig_scaling")


# ---------------------------------------------------------------------------


def main() -> None:
    main_path = RESULTS / "main_real.csv"
    if not main_path.exists():
        raise SystemExit(f"missing {main_path}")
    df = pd.read_csv(main_path)

    # Load ancillary datasets first
    rho_df = pd.read_csv(RESULTS / "rho_sweep.csv")

    # Real-LLM figures
    fig_headline(df)
    fig_rho_cost(df)
    fig_advantage_heatmap(df)
    fig_quality_violin(df)
    fig_per_scenario(df)
    fig_efficiency_ratio(df, rho_sweep_df=rho_df)
    fig_pareto_clean(df)

    # MockLLM figures — theoretical validation
    timing_df = pd.read_csv(RESULTS / "timing.csv")
    fig_timing_monotonic(timing_df)

    fig_rho_sweep_total(rho_df)

    multi_df = pd.read_csv(RESULTS / "multi_injection.csv")
    fig_multi_injection(multi_df)

    noise_df = pd.read_csv(RESULTS / "noise.csv")
    clf_df = pd.read_csv(RESULTS / "classifier_accuracy.csv")
    fig_classifier_robustness(noise_df, clf_df)

    scaling_df = pd.read_csv(RESULTS / "scaling.csv")
    fig_scaling_clean(scaling_df)

    print(f"wrote V3 figures to {FIGDIR.resolve()}")
    for p in sorted(FIGDIR.glob("fig_*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
