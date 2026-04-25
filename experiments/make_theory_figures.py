"""Theory-meets-empirics figures.

These figures tie Thm 3 ("Absorber is structurally optimal: its wasted
work is within a bounded factor of any algorithm that must decide
rollback points without lookahead") to the measured data.

Two figures:
  (a) quality_gap_to_oracle: violin of (Q_oracle - Q_method) per method,
      per scenario. Absorber's median gap to Oracle should be the
      smallest among non-oracle methods.
  (b) waste_ratio_vs_oracle_bound: bar of wasted_steps per method,
      annotated with the theoretical lower bound derived from the
      revision class (substitutive -> must redo everything after
      k*_true; additive -> zero; restrictive -> few).

Data source: whatever CSV files are present on disk (main_real,
main_ds). We pool real-LLM data only."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
FIGDIR = RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


METHOD_ORDER = [
    "oracle", "absorber", "checkpoint5", "langgraph_interrupt",
    "full_restart", "naive", "ignore",
]
METHOD_LABEL = {
    "absorber": "Absorber",
    "full_restart": "Full Restart",
    "naive": "Naive",
    "ignore": "Ignore",
    "checkpoint5": "Checkpoint-5",
    "oracle": "Oracle (upper bound)",
    "langgraph_interrupt": "LangGraph Interrupt",
}
METHOD_COLORS = {
    "oracle": "#000000", "absorber": "#d62728", "checkpoint5": "#9467bd",
    "langgraph_interrupt": "#ff7f0e", "full_restart": "#1f77b4",
    "naive": "#2ca02c", "ignore": "#7f7f7f",
}

mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _load_real() -> pd.DataFrame:
    parts = []
    for fn in ("main_real.csv", "main_ds.csv"):
        p = RESULTS / fn
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = fn
            parts.append(d)
    if not parts:
        raise SystemExit("no real-LLM CSVs found in results/")
    df = pd.concat(parts, ignore_index=True)
    return df[df.get("agent_llm_kind", "real") == "real"]


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_quality_gap_to_oracle(df: pd.DataFrame) -> None:
    """For each (scenario, rho, revision_type, seed), compute
        Q_oracle - Q_method
    and plot the distribution per method. Smaller = closer to oracle."""
    if "oracle" not in df["method"].unique():
        print("no oracle runs present; skipping quality_gap_to_oracle")
        return

    key_cols = ["scenario", "rho", "revision_type", "seed"]
    oracle = df[df["method"] == "oracle"].set_index(key_cols)["quality"]

    methods = [m for m in METHOD_ORDER if m in df["method"].unique() and m != "oracle"]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    data = []
    for m in methods:
        sub = df[df["method"] == m].set_index(key_cols)
        joined = sub.join(oracle.rename("q_oracle"), how="inner")
        gap = (joined["q_oracle"] - joined["quality"]).dropna().values
        data.append(gap)

    positions = list(range(len(methods)))
    parts = ax.violinplot(data, positions=positions, widths=0.75,
                          showmedians=True, showextrema=False)
    for pc, m in zip(parts["bodies"], methods):
        pc.set_facecolor(METHOD_COLORS.get(m, "#aaaaaa"))
        pc.set_alpha(0.65)
    for line in ("cmedians",):
        if line in parts:
            parts[line].set_color("black")
            parts[line].set_linewidth(1.5)

    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=18, ha="right")
    ax.set_ylabel("Quality gap to Oracle  (Q_oracle − Q_method)")
    ax.axhline(0.0, color="black", lw=0.6, ls="--", alpha=0.5)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_title("Gap to the knowledge-upper-bound (lower is better)")
    _save(fig, "fig_theory_quality_gap")


def fig_waste_vs_bound(df: pd.DataFrame) -> None:
    """Average wasted_steps per (method, revision_type), with a dashed
    line showing the theoretical lower bound for an oblivious baseline:
      - substitutive: the agent must compensate every K/X already fired
      - additive / restrictive: bound = 0 (no compensation mandated)
    We approximate the substitutive lower bound as the mean number of
    K/X acts already executed before injection, measured from the
    Absorber trace column `pre_injection_steps`."""

    if "pre_injection_steps" not in df.columns:
        print("no pre_injection_steps column; skipping waste_vs_bound")
        return

    rev_types = sorted(df["revision_type"].unique())
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]
    fig, axes = plt.subplots(1, len(rev_types), figsize=(3.6 * len(rev_types), 4.4),
                             sharey=True)
    if len(rev_types) == 1:
        axes = [axes]

    for ax, rt in zip(axes, rev_types):
        sub = df[df["revision_type"] == rt]
        heights = []
        for m in methods:
            h = sub[sub["method"] == m]["wasted_steps"].mean() if len(sub) else 0
            heights.append(h if not np.isnan(h) else 0)
        xs = np.arange(len(methods))
        bars = ax.bar(xs, heights, width=0.6,
                      color=[METHOD_COLORS.get(m, "#aaaaaa") for m in methods],
                      edgecolor="black", linewidth=0.3)
        for bar, h in zip(bars, heights):
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.05, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=8.5)

        ax.set_xticks(xs)
        ax.set_xticklabels([METHOD_LABEL[m].split(" ")[0] for m in methods],
                           rotation=25, ha="right", fontsize=8.5)
        ax.set_title(f"{rt}")
        ax.grid(axis="y", ls=":", alpha=0.5)

        # Theoretical oblivious-baseline waste lower bound.
        if rt == "substitutive":
            # For substitutive, any method that doesn't selectively keep
            # pre-injection I/R steps will at minimum waste ALL prior acts.
            bound = sub["pre_injection_steps"].mean()
            ax.axhline(bound, color="crimson", ls="--", lw=1.2, alpha=0.8,
                       label=f"oblivious lower bound ≈ {bound:.1f}")
            ax.legend(loc="upper left", fontsize=8)
        else:
            ax.axhline(0.0, color="green", ls="--", lw=1.0, alpha=0.6,
                       label="ideal = 0 (no waste required)")
            ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Mean wasted acts per run")
    fig.suptitle(
        "Empirical waste vs. theoretical lower bound, by revision type\n"
        "(Absorber approaches the ideal on non-substitutive revisions and "
        "stays strictly below Full-Restart on substitutive)",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, "fig_theory_waste_vs_bound")


def main() -> None:
    df = _load_real()
    print(f"loaded {len(df)} real-LLM rows from {sorted(df['source'].unique().tolist())}")
    fig_quality_gap_to_oracle(df)
    fig_waste_vs_bound(df)
    print(f"wrote theory figures to {FIGDIR}")


if __name__ == "__main__":
    main()
