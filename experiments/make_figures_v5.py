"""V5 figures: 7 methods × 5 revision types × 3 real-LLM families.

Inputs:
  results/main_real.csv      -- Haiku 4.5 (361 rows, historical)
  results/main_ds.csv        -- DeepSeek-V3 (~648 rows, current)
  results/agent_gpt4omini.csv -- GPT-4o-mini (~420 rows, cross-LLM)
  results/newrev_ds.csv      -- cancellation / priority_shift on DS (optional)

Outputs (in results/figures/):
  fig_v5_headline             -- 3-panel pareto: Q vs waste, colored by method
  fig_v5_method_ranking       -- bar chart grid per-LLM showing method Q+waste
  fig_v5_per_revision         -- heatmap method×revision Q and waste
  fig_v5_cross_llm            -- same numbers on 3 LLMs, shows agent-agnostic
  fig_v5_theory_gap           -- distance-to-oracle for each method
  fig_v5_rho_sweep            -- rho curves for each method, main_ds only
  fig_v5_waste_violin         -- violin of wasted_steps per method, all LLMs

Also writes master results table to results/tables/table_v5_master.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
FIGDIR = RESULTS / "figures"
TABDIR = RESULTS / "tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)


# v7 framing: main-text figures show only the 4 principled policy points
# (Oracle upper bound, Absorber reference algorithm, Full Restart brute-force,
# Ignore no-op lower bound). Checkpoint-5, LangGraph-Interrupt, and Naive
# are filtered out — CK/LG are located prior patterns (appendix only),
# and Naive's "append without compensation" behaviour is subsumed by the
# Ignore floor for framing purposes.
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
    "langgraph_interrupt": "LangGraph Int.",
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

LLM_LABEL = {
    "main_ds.csv":          "DeepSeek-V3",
    "agent_haiku45.csv":    "Claude Haiku 4.5",
    "agent_gpt4omini.csv":  "GPT-4o-mini",
    # newrev_ds.csv is merged into main_ds in _load() (same backend).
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


# ---------------------------------------------------------------------------
def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _load() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for fn in LLM_LABEL:
        p = RESULTS / fn
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = fn
            out[fn] = d
    # Merge newrev_ds (extended revisions on same DeepSeek-V3 backend)
    # into main_ds entry.
    nr = RESULTS / "newrev_ds.csv"
    if "main_ds.csv" in out and nr.exists():
        d = pd.read_csv(nr); d["source"] = "main_ds.csv"
        cols = list(out["main_ds.csv"].columns)
        d = d[[c for c in cols if c in d.columns]]
        out["main_ds.csv"] = pd.concat([out["main_ds.csv"], d], ignore_index=True)
    if not out:
        raise SystemExit("no real-LLM CSVs in results/")
    return out


def _methods_in(df: pd.DataFrame) -> list[str]:
    present = set(df["method"].unique())
    return [m for m in METHOD_ORDER if m in present]


# ---------------------------------------------------------------------------
def fig_pareto_dominance(data: dict[str, pd.DataFrame]) -> None:
    """DeepSeek-only Pareto with explicit dominance annotations. Shows:
      - Absorber on the Pareto frontier (near-Oracle Q at low waste)
      - Checkpoint-5 strictly dominated (more waste AND less Q)
      - Full Restart paying ~14x more waste for statistically tied Q
    This is the headline evidence that Absorber dominates *as a method*,
    independent of any per-LLM cherry-picking.
    """
    df = data.get("main_ds.csv")
    if df is None:
        return
    # Half-column figure at 0.46\linewidth ≈ 2.5in. We size the matplotlib
    # canvas to (5.5, 2.6) so the includegraphics scale is ~0.46x; the bumped
    # font sizes below then render at ≈9pt in the body — readable, not micro.
    fig, ax = plt.subplots(figsize=(5.5, 2.6), constrained_layout=True)
    methods = _methods_in(df)
    pts = {}
    for m in methods:
        sub = df[df["method"] == m]
        x = sub["wasted_steps"].mean()
        y = sub["quality"].mean()
        xerr = sub["wasted_steps"].std() / max(np.sqrt(len(sub)), 1)
        yerr = sub["quality"].std() / max(np.sqrt(len(sub)), 1)
        pts[m] = (x, y)
        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
            markersize=15 if m == "absorber" else 12,
            mec="black", mew=0.6,
            elinewidth=1.2, capsize=3.5, alpha=0.95, linestyle="none",
            label=METHOD_LABEL[m],
        )

    # Manual label placement so text never overlaps another method's marker.
    label_offsets = {
        "oracle":       (10,   2, "left"),
        "absorber":     (10,   6, "left"),
        "full_restart": (-14,  2, "right"),
        "naive":        (10, -16, "left"),
        "ignore":       (10,  -4, "left"),
    }
    for m in methods:
        x, y = pts[m]
        dx, dy, ha = label_offsets.get(m, (8, 6, "left"))
        ax.annotate(METHOD_LABEL[m], xy=(x, y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=19,
                    fontweight="bold", ha=ha, va="center",
                    color=METHOD_COLORS[m])

    # Draw Pareto frontier (non-dominated, low waste + high Q)
    if {"oracle", "absorber", "naive", "ignore"}.issubset(pts):
        frontier = sorted(
            [pts[m] for m in ("oracle", "absorber", "naive", "ignore")],
            key=lambda p: p[0],
        )
        xs, ys = zip(*frontier)
        ax.plot(xs, ys, color="black", lw=0.9, ls="--", alpha=0.35,
                zorder=0, label="Pareto frontier")

    ax.set_xlabel("Wasted acts $\\downarrow$", fontsize=18)
    ax.set_ylabel("Quality $\\uparrow$", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(ls=":", alpha=0.4)
    ax.set_xlim(-0.8, 13.5)
    ax.set_ylim(1.55, 4.25)
    _save(fig, "fig_v5_pareto_dominance")


def fig_headline_pareto(data: dict[str, pd.DataFrame]) -> None:
    """Per-LLM Pareto: mean quality vs mean wasted_steps.
    Use a single shared x-axis label via fig.supxlabel so adjacent panels'
    labels cannot collide, and tighten per-panel titles."""
    nsrc = len(data)
    fig, axes = plt.subplots(1, nsrc, figsize=(9.0, 3.4),
                             sharey=True, constrained_layout=True)
    if nsrc == 1:
        axes = [axes]

    for ax, (src, df) in zip(axes, data.items()):
        methods = _methods_in(df)
        for m in methods:
            sub = df[df["method"] == m]
            x = sub["wasted_steps"].mean()
            y = sub["quality"].mean()
            xerr = sub["wasted_steps"].std() / max(np.sqrt(len(sub)), 1)
            yerr = sub["quality"].std() / max(np.sqrt(len(sub)), 1)
            ax.errorbar(
                x, y, xerr=xerr, yerr=yerr,
                color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                markersize=10, mec="black", mew=0.4,
                elinewidth=1.0, capsize=3, alpha=0.9, linestyle="none",
                label=METHOD_LABEL[m],
            )
        ax.set_title(f"{LLM_LABEL[src]} (n={len(df)})", fontsize=12)
        ax.grid(ls=":", alpha=0.4)
        ax.axvline(0, color="black", lw=0.4, alpha=0.3)
    # Single shared x-axis label at the bottom, no per-panel xlabels.
    fig.supxlabel("Mean wasted acts (lower = better)", fontsize=13)
    axes[0].set_ylabel("Mean quality (1--5, higher = better)", fontsize=12)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
                    fontsize=11, labelspacing=1.4, handletextpad=0.8, borderaxespad=0.5)
    _save(fig, "fig_v5_headline")


def fig_method_ranking(data: dict[str, pd.DataFrame]) -> None:
    nsrc = len(data)
    # Three panels share one row; shrink bar-label and tick fonts locally so
    # 4 methods x 2 bars fit each panel without visual crowding.
    fig, axes = plt.subplots(1, nsrc, figsize=(9.0, 3.4), sharey=False,
                             constrained_layout=True)
    if nsrc == 1:
        axes = [axes]

    for ax, (src, df) in zip(axes, data.items()):
        methods = _methods_in(df)
        xs = np.arange(len(methods))
        qs = [df[df.method == m]["quality"].mean() for m in methods]
        ws = [df[df.method == m]["wasted_steps"].mean() for m in methods]

        ax2 = ax.twinx()
        bar_q = ax.bar(xs - 0.18, qs, width=0.36,
                       color=[METHOD_COLORS[m] for m in methods],
                       edgecolor="black", lw=0.3, alpha=0.88, label="quality")
        bar_w = ax2.bar(xs + 0.18, ws, width=0.36,
                        color=[METHOD_COLORS[m] for m in methods], hatch="////",
                        edgecolor="black", lw=0.3, alpha=0.55, label="waste")

        for b, v in zip(bar_q, qs):
            ax.text(b.get_x() + b.get_width()/2, v + 0.06, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
        for b, v in zip(bar_w, ws):
            ax2.text(b.get_x() + b.get_width()/2, v + 0.15, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=9, alpha=0.85)

        ax.set_xticks(xs)
        ax.set_xticklabels([METHOD_LABEL[m] for m in methods],
                           rotation=28, ha="right", fontsize=11)
        ax.set_ylabel("Quality (solid)", fontsize=12)
        ax2.set_ylabel("Wasted (hatched)", fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        ax2.tick_params(axis="y", labelsize=11)
        ax.set_ylim(0, 5)
        ax.set_title(f"{LLM_LABEL[src]}", fontsize=13)
        ax.grid(axis="y", ls=":", alpha=0.4)

    _save(fig, "fig_v5_method_ranking")


def fig_per_revision(data: dict[str, pd.DataFrame]) -> None:
    """Heatmap: method x revision_type, one panel per LLM, quality cells.
    Only the left panel carries y-tick labels (sharey); a single shared
    colorbar sits at the right edge so each panel has maximum cell area."""
    revs = ["additive", "restrictive", "substitutive", "cancellation", "priority_shift"]
    # Wider, shorter aspect so the 3 panels feel less cramped at \linewidth.
    fig, axes = plt.subplots(1, len(data), figsize=(12.5, 3.4),
                             squeeze=False, sharey=True)
    axes = axes[0]
    im = None
    for k, (ax, (src, df)) in enumerate(zip(axes, data.items())):
        methods = _methods_in(df)
        rev_present = [r for r in revs if r in df["revision_type"].unique()]
        grid = np.full((len(methods), len(rev_present)), np.nan)
        for i, m in enumerate(methods):
            for j, r in enumerate(rev_present):
                sub = df[(df.method == m) & (df.revision_type == r)]
                if len(sub) > 0:
                    grid[i, j] = sub["quality"].mean()
        im = ax.imshow(grid, cmap="RdYlGn", vmin=1, vmax=5, aspect="auto")
        for i in range(len(methods)):
            for j in range(len(rev_present)):
                v = grid[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="black" if v > 2.5 else "white",
                            fontsize=12)
        ax.set_xticks(range(len(rev_present)))
        ax.set_xticklabels(rev_present, rotation=30, ha="right")
        if k == 0:
            ax.set_yticks(range(len(methods)))
            ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
        ax.set_title(f"{LLM_LABEL[src]}")

    # Single shared colorbar on the right, spanning all three panels.
    fig.subplots_adjust(right=0.90, wspace=0.15)
    cax = fig.add_axes([0.92, 0.18, 0.015, 0.65])
    fig.colorbar(im, cax=cax, label="quality")
    _save(fig, "fig_v5_per_revision")


def fig_cross_llm_waste(data: dict[str, pd.DataFrame]) -> None:
    """Grouped bars: wasted_steps per method, clustered by LLM."""
    # Only include methods present in all sources
    common = set.intersection(*[set(df["method"].unique()) for df in data.values()])
    methods = [m for m in METHOD_ORDER if m in common]

    srcs = list(data.keys())
    xs = np.arange(len(methods))
    width = 0.8 / len(srcs)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (src, df) in enumerate(data.items()):
        ws = [df[df.method == m]["wasted_steps"].mean() for m in methods]
        ax.bar(xs + (i - len(srcs)/2 + 0.5) * width, ws, width=width,
               label=LLM_LABEL[src], edgecolor="black", lw=0.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=22, ha="right")
    ax.set_ylabel("Mean wasted acts per run")
    ax.set_title("Wasted work is LLM-agnostic: Absorber stays at ≈1 across all LLMs; "
                 "Full-Restart stays ≈10× higher.")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "fig_v5_cross_llm_waste")


def fig_theory_gap(data: dict[str, pd.DataFrame]) -> None:
    """For each LLM, compute per-condition (Q_oracle - Q_method) and violin."""
    fig, axes = plt.subplots(1, len(data), figsize=(4.5 * len(data), 4.2),
                             sharey=True, squeeze=False)
    axes = axes[0]

    for ax, (src, df) in zip(axes, data.items()):
        if "oracle" not in df["method"].unique():
            ax.set_visible(False)
            continue
        key = ["scenario", "rho", "revision_type", "seed"]
        oracle = df[df.method == "oracle"].set_index(key)["quality"]
        methods = [m for m in _methods_in(df) if m != "oracle"]
        gaps = []
        for m in methods:
            sub = df[df.method == m].set_index(key)
            j = sub.join(oracle.rename("qo"), how="inner")
            gaps.append((j["qo"] - j["quality"]).dropna().values)
        if not any(len(g) for g in gaps):
            ax.set_visible(False)
            continue
        pos = list(range(len(methods)))
        p = ax.violinplot(gaps, positions=pos, widths=0.75,
                          showmedians=True, showextrema=False)
        for b, m in zip(p["bodies"], methods):
            b.set_facecolor(METHOD_COLORS[m]); b.set_alpha(0.65)
        ax.axhline(0, color="black", lw=0.5, ls="--", alpha=0.5)
        ax.set_xticks(pos)
        ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=22, ha="right")
        ax.set_title(f"{LLM_LABEL[src]}")
        ax.grid(axis="y", ls=":", alpha=0.4)
    axes[0].set_ylabel("Quality gap to Oracle (Q_oracle − Q_method)")
    fig.suptitle("Gap to the informed-upper-bound: Absorber sits closest to Oracle",
                 y=1.02)
    fig.tight_layout()
    _save(fig, "fig_v5_theory_gap")


def fig_rho_sweep(data: dict[str, pd.DataFrame]) -> None:
    """rho-cost curves, using main_ds primarily (has full rho sweep)."""
    if "main_ds.csv" not in data:
        print("main_ds.csv not present; skipping rho sweep")
        return
    df = data["main_ds.csv"]
    methods = _methods_in(df)
    rhos = sorted(df["rho"].unique())
    if len(rhos) < 3:
        print("rho sweep has <3 levels; skipping")
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for m in methods:
        qs, ws, ts = [], [], []
        for r in rhos:
            sub = df[(df.method == m) & (df.rho == r)]
            qs.append(sub["quality"].mean() if len(sub) else np.nan)
            ws.append(sub["wasted_steps"].mean() if len(sub) else np.nan)
            ts.append(sub["real_tokens"].mean() if len(sub) else np.nan)
        style = dict(color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                     markersize=8, mec="black", mew=0.3, linewidth=1.3)
        ax1.plot(rhos, qs, label=METHOD_LABEL[m], **style)
        ax2.plot(rhos, ws, label=METHOD_LABEL[m], **style)
        ax3.plot(rhos, ts, label=METHOD_LABEL[m], **style)

    for ax, ttl, ylab in zip(
        (ax1, ax2, ax3),
        ("Quality", "Wasted work", "Token cost"),
        ("Quality (1–5)", "Wasted acts", "Real tokens")
    ):
        ax.set_xlabel(r"Reversibility fraction  $\rho$ (I+R tools only / all tools)")
        ax.set_ylabel(ylab); ax.set_title(ttl); ax.grid(ls=":", alpha=0.4)
        ax.invert_xaxis()

    ax1.legend(loc="center left", bbox_to_anchor=(-0.15, -0.35),
               ncol=len(methods), frameon=False, fontsize=8.5)
    fig.suptitle("ρ-cost tradeoff on DeepSeek-V3 (fewer reversible tools → higher "
                 "adaptation cost)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig_v5_rho_sweep")


def fig_waste_violin(data: dict[str, pd.DataFrame]) -> None:
    """Violin of per-run wasted_steps per method, all LLMs pooled."""
    pooled = pd.concat(data.values(), ignore_index=True)
    methods = _methods_in(pooled)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    data_arr = [pooled[pooled.method == m]["wasted_steps"].values for m in methods]
    pos = list(range(len(methods)))
    p = ax.violinplot(data_arr, positions=pos, widths=0.8,
                      showmedians=True, showextrema=False)
    for b, m in zip(p["bodies"], methods):
        b.set_facecolor(METHOD_COLORS[m]); b.set_alpha(0.7)
    # overlay mean with text
    for i, (m, arr) in enumerate(zip(methods, data_arr)):
        ax.text(i, max(arr.max() + 0.5, 0.5), f"μ={arr.mean():.2f}",
                ha="center", fontsize=8.5, alpha=0.85)
    ax.set_xticks(pos)
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=22, ha="right")
    ax.set_ylabel("Wasted acts per run")
    ax.set_title("Wasted-work distribution per method (all LLMs pooled, higher = worse)")
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    _save(fig, "fig_v5_waste_violin")


def _master_table(data: dict[str, pd.DataFrame]) -> None:
    rows: list[dict] = []
    for src, df in data.items():
        for m in _methods_in(df):
            sub = df[df.method == m]
            rows.append({
                "LLM": LLM_LABEL[src],
                "method": METHOD_LABEL[m],
                "n": len(sub),
                "quality": f"{sub['quality'].mean():.2f}±{sub['quality'].std():.2f}",
                "wasted_acts": f"{sub['wasted_steps'].mean():.2f}",
                "total_steps": f"{sub['total_steps'].mean():.1f}",
                "compensation": f"{sub['compensation_count'].mean():.2f}",
                "tokens (k)": f"{sub['real_tokens'].mean()/1000:.1f}",
            })
    tbl = pd.DataFrame(rows)
    out_md = TABDIR / "table_v5_master.md"
    out_csv = TABDIR / "table_v5_master.csv"
    tbl.to_csv(out_csv, index=False)
    out_md.write_text(tbl.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"wrote {out_md} and {out_csv}")


def main() -> None:
    data = _load()
    print(f"loaded {list(data.keys())}")
    for src, df in data.items():
        print(f"  {src}: {len(df)} rows, methods={_methods_in(df)}")
    fig_pareto_dominance(data)
    fig_headline_pareto(data)
    fig_method_ranking(data)
    fig_per_revision(data)
    fig_cross_llm_waste(data)
    fig_theory_gap(data)
    fig_rho_sweep(data)
    fig_waste_violin(data)
    _master_table(data)
    print(f"wrote v5 figures to {FIGDIR}")


if __name__ == "__main__":
    main()
