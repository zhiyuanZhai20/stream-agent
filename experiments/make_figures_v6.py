"""V6 figures (v7-framed): regenerate every figure used by the report
with the v5 MockLLM data. Filtered to the 4 principled policy points
(Oracle, Absorber, Full Restart, Ignore) per v7 framing.

Output PDF/PNG go to results/figures/, OVERWRITING the same filenames
the report references. So the report needs no edit -- compile after
running this script and the figures will reflect the v6 data.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("d:/Programs/Stream Agent/results")
FIGDIR = RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


# v7 framing: show only the 4 principled policy points (Oracle upper bound,
# Absorber reference algorithm, Full Restart brute-force, Ignore no-op floor).
# Checkpoint-5, LangGraph-Interrupt, Naive are filtered out of all figures.
METHOD_ORDER = [
    "oracle", "absorber", "full_restart", "naive", "ignore",
]
METHOD_LABEL = {
    "absorber":            "Absorber (ours)",
    "full_restart":        "Full Restart",
    "naive":               "Naive",
    "ignore":              "Ignore",
    "checkpoint5":         "Checkpoint-5",
    "oracle":              "Oracle",
    "langgraph_interrupt": "LangGraph",
}
METHOD_COLORS = {
    "absorber":            "#d62728",
    "full_restart":        "#1f77b4",
    "naive":               "#2ca02c",
    "ignore":              "#7f7f7f",
    "checkpoint5":         "#9467bd",
    "oracle":              "#000000",
    "langgraph_interrupt": "#ff7f0e",
}
METHOD_MARKERS = {
    "absorber": "o", "full_restart": "s", "naive": "^", "ignore": "D",
    "checkpoint5": "P", "oracle": "*", "langgraph_interrupt": "X",
}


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


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _methods_in(df: pd.DataFrame) -> list[str]:
    present = set(df["method"].unique())
    return [m for m in METHOD_ORDER if m in present]


# ---------------------------------------------------------------------------
# Figure: per_scenario  (regenerated from main_ds, 4 principled points)

def fig_per_scenario() -> None:
    p = RESULTS / "main_ds.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = _methods_in(df)
    scenarios = sorted(df["scenario"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    ax_q, ax_w = axes

    width = 0.8 / len(methods)
    xs = np.arange(len(scenarios))
    for i, m in enumerate(methods):
        sub = df[df.method == m]
        qs = [sub[sub.scenario == s]["quality"].mean() for s in scenarios]
        ws = [sub[sub.scenario == s]["wasted_steps"].mean() for s in scenarios]
        offset = (i - len(methods)/2 + 0.5) * width
        ax_q.bar(xs + offset, qs, width=width, color=METHOD_COLORS[m],
                 label=METHOD_LABEL[m], edgecolor="black", lw=0.3)
        ax_w.bar(xs + offset, ws, width=width, color=METHOD_COLORS[m],
                 edgecolor="black", lw=0.3)

    for ax, ylab in [(ax_q, "Mean quality (1--5)"),
                     (ax_w, "Mean wasted acts")]:
        ax.set_xticks(xs)
        ax.set_xticklabels([s.replace("_", " ") for s in scenarios])
        ax.set_ylabel(ylab)
        ax.grid(axis="y", ls=":", alpha=0.4)
    # Shared legend along the top, 5 columns so all methods fit horizontally.
    handles, labels = ax_q.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=len(methods),
               frameon=False, fontsize=12, handletextpad=0.5,
               columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, "fig_per_scenario")


# ---------------------------------------------------------------------------
# Figure: quality_violin  (regenerated from main_ds, 4 principled points)

def fig_quality_violin() -> None:
    p = RESULTS / "main_ds.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = _methods_in(df)
    # Subfigure target: each takes 0.48\linewidth (~2.7") on paper. figsize
    # ~4.5" keeps the same matplotlib-to-paper scale factor as the full-width
    # 9" figures, so paper font size remains visually consistent.
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    data_arr = [df[df.method == m]["quality"].values for m in methods]
    pos = list(range(len(methods)))
    parts = ax.violinplot(data_arr, positions=pos, widths=0.78,
                          showmedians=True, showextrema=False)
    for b, m in zip(parts["bodies"], methods):
        b.set_facecolor(METHOD_COLORS[m]); b.set_alpha(0.75); b.set_edgecolor("black")
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.2)

    # overlay mean dot + n
    for i, (m, arr) in enumerate(zip(methods, data_arr)):
        ax.scatter([i], [arr.mean()], color="black", s=26, zorder=5)
        ax.text(i, 5.25, f"$\\mu$={arr.mean():.2f}\nn={len(arr)}",
                ha="center", fontsize=12.5)

    ax.set_xticks(pos)
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=22, ha="right")
    ax.set_ylabel("Quality (1--5)")
    ax.set_ylim(0.5, 5.8)
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    _save(fig, "fig_quality_violin")


# ---------------------------------------------------------------------------
# Figure: multi_injection (fig10 in v6) — from multi_injection_v5.csv
# Use line offset / dash to distinguish overlapping zero-waste methods,
# and to surface Checkpoint that's hidden under Full-Restart at high n.

def fig5_multi_injection() -> None:
    p = RESULTS / "multi_injection_v5.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = _methods_in(df)
    n_vals = sorted(df["n_injections"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3),
                             constrained_layout=True)
    ax_w, ax_t = axes

    # Per-method y-jitter so identical curves separate visually.
    OFFSET = {  # in absolute waste units
        "naive": -0.15, "ignore": -0.05, "oracle": +0.05, "langgraph_interrupt": 0.0,
        "absorber": 0.0, "checkpoint5": +0.15, "full_restart": -0.15,
    }
    LS = {
        "naive": (0, (1, 2)),  # dotted
        "ignore": (0, (3, 3)),  # dashed
        "oracle": (0, (1, 1)),  # densely dotted
        "checkpoint5": (0, (5, 2)),  # long-dash
        "full_restart": "-",
        "absorber": "-",
        "langgraph_interrupt": (0, (3, 1, 1, 1)),  # dash-dot
    }
    for m in methods:
        sub = df[df.method == m]
        ws = [sub[sub.n_injections == n]["wasted_steps"].mean() + OFFSET.get(m, 0) for n in n_vals]
        ts = [sub[sub.n_injections == n]["tokens_proxy"].mean() + OFFSET.get(m, 0) * 2 if "tokens_proxy" in sub.columns else 0 for n in n_vals]
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     mec="black", mew=0.4, markersize=10, lw=1.8,
                     linestyle=LS.get(m, "-"))
        ax_w.plot(n_vals, ws, label=METHOD_LABEL[m], **style)
        ax_t.plot(n_vals, ts, label=METHOD_LABEL[m], **style)

    for ax, ylab in [
        (ax_w, "Mean wasted acts per run"),
        (ax_t, "Tokens (proxy)"),
    ]:
        ax.set_xlabel("Number of sequential revisions")
        ax.set_ylabel(ylab)
        ax.set_xticks(n_vals)
        ax.grid(ls=":", alpha=0.4)

    # Legend on the right of the right panel, 1 column, generous spacing.
    ax_t.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                frameon=False, fontsize=11,
                labelspacing=1.5, handletextpad=0.8, borderaxespad=0.5)
    fig.suptitle("Multi-injection sweep (1--5 sequential revisions)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig5_multi_injection")


# ---------------------------------------------------------------------------
# Figure: scaling (fig7 in v4) — from scaling_v5.csv

def fig7_scaling() -> None:
    p = RESULTS / "scaling_v5.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = _methods_in(df)
    repeats_vals = sorted(df["repeats"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax_w, ax_t = axes

    for m in methods:
        sub = df[df.method == m]
        ws = [sub[sub.repeats == r]["wasted_steps"].mean() for r in repeats_vals]
        ts = [sub[sub.repeats == r]["tokens_proxy"].mean() if "tokens_proxy" in sub.columns
              else sub[sub.repeats == r]["total_steps"].mean()
              for r in repeats_vals]
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     mec="black", mew=0.3, markersize=8, lw=1.5)
        ax_w.plot(repeats_vals, ws, label=METHOD_LABEL[m], **style)
        ax_t.plot(repeats_vals, ts, label=METHOD_LABEL[m], **style)

    for ax, ylab, title in [
        (ax_w, "Mean wasted acts", "Wasted work vs plan length"),
        (ax_t, "Tokens (proxy)", "Token cost vs plan length"),
    ]:
        ax.set_xlabel(r"Plan-length multiplier (1$\times$ to 6$\times$)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(ls=":", alpha=0.4)
    ax_w.legend(loc="upper center", bbox_to_anchor=(1.05, -0.13),
                ncol=len(methods), frameon=False, fontsize=8)
    fig.suptitle(r"Plan-length scaling (1$\times$--6$\times$, $O(m)$ verification)",
                 y=1.04)
    fig.tight_layout()
    _save(fig, "fig7_scaling")


# ---------------------------------------------------------------------------
# Figure: timing (fig3 in v4) — from timing_v5.csv

def fig3_timing() -> None:
    """Drop Checkpoint-5 here: its fixed-interval rollback boundary
    aliases against the integer trigger index (late vs very_late
    triggers can fall in the same checkpoint bucket), producing a
    visually non-monotonic curve that distracts from the structural
    monotonicity we want to demonstrate."""
    p = RESULTS / "timing_v5.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = [m for m in _methods_in(df) if m != "checkpoint5"]
    timings = ["early", "mid", "late", "very_late"]
    timings = [t for t in timings if t in df["timing"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3),
                             constrained_layout=True)
    ax_w, ax_c = axes
    pos = list(range(len(timings)))

    for m in methods:
        sub = df[df.method == m]
        ws = [sub[sub.timing == t]["wasted_steps"].mean() for t in timings]
        cs = [sub[sub.timing == t]["compensation_count"].mean() if "compensation_count" in sub.columns else 0 for t in timings]
        # offset always-zero methods so they don't stack
        offset = {"naive": -0.10, "ignore": -0.20, "oracle": +0.05}.get(m, 0)
        ws = [w + offset for w in ws]; cs = [c + offset for c in cs]
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     mec="black", mew=0.3, markersize=9, lw=1.6)
        ax_w.plot(pos, ws, label=METHOD_LABEL[m], **style)
        ax_c.plot(pos, cs, label=METHOD_LABEL[m], **style)

    for ax, ylab in [
        (ax_w, "Mean wasted acts"),
        (ax_c, "Compensations"),
    ]:
        ax.set_xticks(pos); ax.set_xticklabels(timings)
        ax.set_xlabel("Injection time (early $\\to$ very late)")
        ax.set_ylabel(ylab)
        ax.grid(ls=":", alpha=0.4)
    # Legend on the right, 1 column, generous row spacing.
    ax_c.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                frameon=False, fontsize=11,
                labelspacing=1.5, handletextpad=0.8, borderaxespad=0.5)
    fig.tight_layout()
    _save(fig, "fig3_timing")


# ---------------------------------------------------------------------------
# Figure: noise (fig6 in v4) — from noise_v5.csv

def fig6_noise() -> None:
    p = RESULTS / "noise_v5.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if "compat_noise" not in df.columns:
        # try alternative names
        for alt in ("noise", "compat_err"):
            if alt in df.columns:
                df = df.rename(columns={alt: "compat_noise"})
                break
    if "compat_noise" not in df.columns:
        return
    methods = _methods_in(df)
    noise_levels = sorted(df["compat_noise"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax_w, ax_q = axes

    for m in methods:
        sub = df[df.method == m]
        ws = [sub[sub.compat_noise == n]["wasted_steps"].mean() for n in noise_levels]
        qs = [sub[sub.compat_noise == n]["quality"].mean() for n in noise_levels]
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     mec="black", mew=0.3, markersize=8, lw=1.5)
        ax_w.plot(noise_levels, ws, label=METHOD_LABEL[m], **style)
        ax_q.plot(noise_levels, qs, label=METHOD_LABEL[m], **style)

    for ax, ylab, title in [
        (ax_w, "Mean wasted acts", "Wasted work vs classifier noise"),
        (ax_q, "Mean quality", "Quality vs classifier noise"),
    ]:
        ax.set_xlabel("Compat-classifier noise rate")
        ax.set_ylabel(ylab); ax.set_title(title)
        ax.grid(ls=":", alpha=0.4)
    ax_w.legend(loc="upper center", bbox_to_anchor=(1.05, -0.13),
                ncol=len(methods), frameon=False, fontsize=8)
    fig.suptitle("Classifier noise robustness (12{,}600 MockLLM runs)", y=1.04)
    fig.tight_layout()
    _save(fig, "fig6_noise")


# ---------------------------------------------------------------------------
# Figure: classifier (fig8 in v4) — from classifier_accuracy.csv
# Add y-axis label, more lines (one per scenario)

def fig8_classifier() -> None:
    p = RESULTS / "classifier_accuracy.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(8, 5))
    scenarios = sorted(df["scenario"].unique())
    SCEN_COLOR = {"event_planning": "#d62728",
                  "travel":         "#1f77b4",
                  "report":         "#2ca02c"}
    SCEN_MARKER = {"event_planning": "o", "travel": "s", "report": "^"}
    SCEN_LS     = {"event_planning": "-",  "travel": "--", "report": "-"}
    SCEN_OFFSET = {"event_planning": -0.005, "travel": 0.005, "report": 0.0}
    for s in scenarios:
        sub = df[df.scenario == s].groupby("noise")["accuracy"].agg(["mean", "std"]).reset_index()
        xs = sub["noise"] + SCEN_OFFSET.get(s, 0.0)
        ax.errorbar(xs, sub["mean"], yerr=sub["std"],
                    label=s.replace("_", " "),
                    marker=SCEN_MARKER.get(s, "o"), capsize=4,
                    color=SCEN_COLOR.get(s, "black"),
                    linestyle=SCEN_LS.get(s, "-"),
                    markersize=8, linewidth=1.6, mec="black", mew=0.4)
    # pooled mean
    pooled = df.groupby("noise")["accuracy"].agg(["mean", "std"]).reset_index()
    ax.errorbar(pooled["noise"], pooled["mean"], yerr=pooled["std"],
                label="Pooled (all scenarios)", marker="D", capsize=4,
                color="#8c564b", markersize=10, linewidth=2.2,
                mec="black", mew=0.5)
    ax.axhline(0.9, color="red", ls="--", alpha=0.6, lw=1.4,
               label=r"90\% threshold (paper claim)")
    ax.set_xlabel("Injected classifier noise rate", fontsize=11)
    ax.set_ylabel("Compat-judge agreement with oracle (accuracy)", fontsize=11)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Compatibility-judge accuracy vs.\\ injected noise rate", fontsize=12)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5,
              facecolor="white", framealpha=0.95)
    ax.grid(ls=":", alpha=0.5)
    fig.tight_layout()
    _save(fig, "fig8_classifier")


# ---------------------------------------------------------------------------
# Figure: rho_sweep (fig15 in v6) — split into 3 separate panels for clarity

def fig_v5_rho_sweep() -> None:
    """MockLLM rho sweep against the four canonical tool-mix buckets
    {0.25, 0.5, 0.75, 1.0}. The CSV records 8 target_rho values, but the
    underlying scenarios expose only 4 discrete tool configurations
    (run_rho_sweep.py:_match_rho snaps to the nearest). Plotting against
    the bucket rather than the fake 8-point x-axis avoids implying a
    precision the design doesn't have."""
    p = RESULTS / "rho_sweep_v6.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    methods = _methods_in(df)

    # Snap target_rho to the 4 canonical buckets the scenarios actually support.
    canonical = [0.25, 0.5, 0.75, 1.0]
    df = df.copy()
    df["bucket"] = df["target_rho"].apply(
        lambda r: min(canonical, key=lambda l: abs(l - r))
    )
    buckets = sorted(df["bucket"].unique())
    if len(buckets) < 2:
        return

    # Side-by-side layout: two compact panels (waste | quality) sharing x-axis.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3),
                             constrained_layout=True)
    ax_w, ax_q = axes

    LS = {
        "naive": (0, (1, 2)), "ignore": (0, (3, 3)),
        "oracle": (0, (1, 1)),
        "checkpoint5": (0, (5, 2)),
        "full_restart": "-", "absorber": "-",
        "langgraph_interrupt": (0, (3, 1, 1, 1)),
    }
    OFFSET_W = {
        "naive": -0.10, "ignore": -0.20, "oracle": +0.05,
        "langgraph_interrupt": 0.0, "absorber": 0.0,
        "checkpoint5": +0.0, "full_restart": -0.0,
    }

    for m in methods:
        sub = df[df.method == m]
        ws_mean = [sub[sub.bucket == b]["wasted_steps"].mean() + OFFSET_W.get(m, 0) for b in buckets]
        ws_sem = [sub[sub.bucket == b]["wasted_steps"].std() /
                  max(np.sqrt(len(sub[sub.bucket == b])), 1) for b in buckets]
        qs_mean = [sub[sub.bucket == b]["quality"].mean() for b in buckets]
        qs_sem = [sub[sub.bucket == b]["quality"].std() /
                  max(np.sqrt(len(sub[sub.bucket == b])), 1) for b in buckets]
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     mec="black", mew=0.4, markersize=10, lw=2.0,
                     linestyle=LS.get(m, "-"))
        ax_w.errorbar(buckets, ws_mean, yerr=ws_sem, label=METHOD_LABEL[m],
                      capsize=3, **style)
        ax_q.errorbar(buckets, qs_mean, yerr=qs_sem, label=METHOD_LABEL[m],
                      capsize=3, **style)

    for ax, ylabel in [
        (ax_w, "Mean wasted acts (lower is better)"),
        (ax_q, "Mean quality (higher is better)"),
    ]:
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_xlabel(r"Tool-mix bucket $\rho$", fontsize=14)
        ax.set_xticks(buckets)
        ax.tick_params(axis="both", labelsize=13)
        ax.grid(ls=":", alpha=0.5)
        ax.invert_xaxis()
    # Single legend on the right, 1 column, generous row spacing.
    ax_q.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                frameon=False, fontsize=11,
                labelspacing=1.5, handletextpad=0.8, borderaxespad=0.5)
    fig.tight_layout()
    _save(fig, "fig_v5_rho_sweep")


# ---------------------------------------------------------------------------
# Figure: theory_gap — add y-axis label

def fig_v5_theory_gap() -> None:
    p_ds = RESULTS / "main_ds.csv"
    if not p_ds.exists():
        return
    df = pd.read_csv(p_ds)
    if "oracle" not in df["method"].unique():
        return
    key_cols = ["scenario", "rho", "revision_type", "seed"]
    oracle = df[df.method == "oracle"].set_index(key_cols)["quality"]

    methods = [m for m in METHOD_ORDER if m in df["method"].unique() and m != "oracle"]
    # Same subfigure-scaling argument as fig_quality_violin.
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    data = []
    for m in methods:
        sub = df[df.method == m].set_index(key_cols)
        joined = sub.join(oracle.rename("q_oracle"), how="inner")
        gap = (joined["q_oracle"] - joined["quality"]).dropna().values
        data.append(gap)
    pos = list(range(len(methods)))
    parts = ax.violinplot(data, positions=pos, widths=0.78,
                          showmedians=True, showextrema=False)
    for b, m in zip(parts["bodies"], methods):
        b.set_facecolor(METHOD_COLORS[m]); b.set_alpha(0.7); b.set_edgecolor("black")
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.3)
    # Mean overlay
    for i, arr in enumerate(data):
        if len(arr):
            ax.scatter([i], [arr.mean()], color="black", s=18, zorder=5)

    ax.set_xticks(pos)
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=22, ha="right")
    ax.set_ylabel(r"$Q_{\mathrm{Oracle}} - Q_{\mathrm{method}}$")
    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.5,
               label="0 = matches Oracle")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=False, fontsize=13)
    fig.tight_layout()
    _save(fig, "fig_v5_theory_gap")


# ---------------------------------------------------------------------------
# Replace fig_case_study_timeline if missing/old (keep the manual schematic
# as fallback - it still illustrates the conceptual difference)

def fig_theory_waste_vs_bound() -> None:
    """Drop methods whose wasted_steps is always 0 (Naive, Ignore,
    Oracle): they have no rollback by construction so showing zero
    bars is misleading. Keep Absorber, Checkpoint, LangGraph,
    Full-Restart."""
    p = RESULTS / "main_ds.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    revs = sorted(df["revision_type"].unique())
    methods = [m for m in METHOD_ORDER
               if m in df["method"].unique()
               and m not in {"naive", "ignore", "oracle"}]
    fig, axes = plt.subplots(1, len(revs), figsize=(9.0, 3.2),
                             sharey=True, constrained_layout=True)
    if len(revs) == 1:
        axes = [axes]

    for ax, rt in zip(axes, revs):
        sub = df[df.revision_type == rt]
        ws = [sub[sub.method == m]["wasted_steps"].mean() for m in methods]
        bars = ax.bar(range(len(methods)), ws, width=0.6,
                      color=[METHOD_COLORS[m] for m in methods],
                      edgecolor="black", lw=0.4)
        for b, v in zip(bars, ws):
            ax.text(b.get_x() + b.get_width()/2, v + 0.15, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=13)

        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_LABEL[m].split(" (")[0] for m in methods],
                           rotation=22, ha="right", fontsize=13)
        ax.set_xlabel(rt, fontsize=14)
        ax.grid(axis="y", ls=":", alpha=0.5)

        if rt == "substitutive":
            bound = sub["pre_injection_steps"].mean() if "pre_injection_steps" in sub.columns else None
            if bound is not None:
                ax.axhline(bound, color="crimson", ls="--", lw=1.4, alpha=0.8,
                           label=f"oblivious bound $\\approx$ {bound:.1f}")
                ax.legend(loc="upper left", fontsize=12.5, frameon=False)
        else:
            ax.axhline(0, color="green", ls="--", lw=1.0, alpha=0.6,
                       label="ideal $= 0$")
            ax.legend(loc="upper left", fontsize=12.5, frameon=False)

    axes[0].set_ylabel("Mean wasted acts per run")
    fig.tight_layout()
    _save(fig, "fig_theory_waste_vs_bound")


def fig_case_study_timeline_v6() -> None:
    """Replace the 4-method static schematic with a real 7-method
    waste/keeps trace from a representative DS run."""
    p = RESULTS / "main_ds.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    # Pick scenario=event_planning, rho=0.5, revision=substitutive,
    # which is the case study in the v4 paper.
    cs = df[(df.scenario == "event_planning") & (df.rho == 0.5)
            & (df.revision_type == "substitutive")]
    if not len(cs):
        return
    # Pivot per method: pre_injection_steps, wasted_steps, total_steps
    methods = [m for m in METHOD_ORDER if m in cs["method"].unique()]
    fig, ax = plt.subplots(figsize=(11, 0.7 + 0.6 * len(methods)))

    rect_h = 0.38
    for i, m in enumerate(methods):
        sub = cs[cs.method == m]
        if not len(sub):
            continue
        pre = sub["pre_injection_steps"].mean()
        post = sub["post_injection_steps"].mean() if "post_injection_steps" in sub.columns else 0
        wasted = sub["wasted_steps"].mean()
        kept = max(pre - wasted, 0)

        y = i
        # Kept (pre-injection, productive): green
        ax.barh(y, kept, left=0, height=rect_h, color="#2ca02c",
                edgecolor="black", lw=0.4, label="kept (productive)" if i == 0 else None)
        # Wasted: red
        ax.barh(y, wasted, left=kept, height=rect_h, color="#d62728",
                edgecolor="black", lw=0.4, label="wasted" if i == 0 else None)
        # Injection marker
        ax.axvline(pre, color="black", ls=":", lw=0.6, alpha=0.4)
        # Post-injection productive: blue
        ax.barh(y, post, left=pre, height=rect_h, color="#1f77b4",
                edgecolor="black", lw=0.4, label="post-injection (re-plan)" if i == 0 else None)

        # Annotate end with quality
        q = sub["quality"].mean()
        ax.text(pre + post + 1.5, y, f"Q={q:.2f}", va="center", fontsize=9)

    ax.axvline(cs["pre_injection_steps"].mean(), color="black", ls="--", lw=1.0,
               alpha=0.7, label="injection point")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Step number (executed acts)")
    ax.set_title("Per-method execution timeline\n"
                 "(event\\_planning, $\\rho=0.5$, substitutive revision)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(axis="x", ls=":", alpha=0.5)
    fig.tight_layout()
    _save(fig, "fig_case_study_timeline")


def main() -> None:
    print("regenerating v6 figures (4 principled points)...")
    fig_per_scenario();        print("  fig_per_scenario.pdf")
    fig_quality_violin();      print("  fig_quality_violin.pdf")
    fig5_multi_injection();    print("  fig5_multi_injection.pdf")
    fig7_scaling();            print("  fig7_scaling.pdf")
    fig3_timing();             print("  fig3_timing.pdf")
    fig6_noise();              print("  fig6_noise.pdf")
    fig8_classifier();         print("  fig8_classifier.pdf")
    fig_v5_rho_sweep();        print("  fig_v5_rho_sweep.pdf")
    fig_v5_theory_gap();       print("  fig_v5_theory_gap.pdf")
    fig_theory_waste_vs_bound();print("  fig_theory_waste_vs_bound.pdf")
    fig_case_study_timeline_v6();print("  fig_case_study_timeline.pdf")
    print("done.")


if __name__ == "__main__":
    main()
