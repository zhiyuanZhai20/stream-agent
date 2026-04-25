"""Pairwise statistical tests on main-grid real-LLM data.

For each (method_A, method_B) pair, compute:
  * mean difference + 95% bootstrap CI
  * paired Wilcoxon signed-rank test (within-condition pairing)
  * unpaired Mann-Whitney U
  * Cohen's d (standardised effect size)

Metrics: quality, wasted_steps, total_steps, compensation_count.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


RESULTS = Path("results")


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled_var = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) \
                 / (len(a) + len(b) - 2)
    if pooled_var <= 0:
        return float("nan")
    return (a.mean() - b.mean()) / pooled_var ** 0.5


def _bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        ai = rng.integers(0, len(a), size=len(a))
        bi = rng.integers(0, len(b), size=len(b))
        diffs.append(a[ai].mean() - b[bi].mean())
    diffs = np.asarray(diffs)
    return diffs.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def _compare_pair(df: pd.DataFrame, method_a: str, method_b: str,
                  metric: str) -> dict:
    """Run paired (when possible) + unpaired tests."""
    a_vals = df[df["method"] == method_a][metric].astype(float).values
    b_vals = df[df["method"] == method_b][metric].astype(float).values
    if len(a_vals) == 0 or len(b_vals) == 0:
        return {"pair": f"{method_a}_vs_{method_b}", "metric": metric,
                "n_a": len(a_vals), "n_b": len(b_vals),
                "note": "insufficient data"}

    # Paired: match on (scenario, rho, revision_type, seed). Drop any
    # duplicate keys before joining so paired arrays have equal length.
    keycols = ["scenario", "rho", "revision_type", "seed"]
    a_df = (df[df["method"] == method_a]
            .drop_duplicates(subset=keycols, keep="first")
            .set_index(keycols))
    b_df = (df[df["method"] == method_b]
            .drop_duplicates(subset=keycols, keep="first")
            .set_index(keycols))
    common = a_df.index.intersection(b_df.index)
    paired_a = a_df.loc[common, metric].astype(float).values
    paired_b = b_df.loc[common, metric].astype(float).values
    # Defensive: trim to matching length if anything still goes wrong.
    n_pair = min(len(paired_a), len(paired_b))
    paired_a = paired_a[:n_pair]
    paired_b = paired_b[:n_pair]

    out = {
        "pair": f"{method_a}_vs_{method_b}",
        "metric": metric,
        "n_a": len(a_vals), "n_b": len(b_vals),
        "n_paired": len(common),
        "mean_a": round(float(a_vals.mean()), 3),
        "mean_b": round(float(b_vals.mean()), 3),
        "mean_diff": round(float(a_vals.mean() - b_vals.mean()), 3),
        "cohens_d": round(_cohens_d(a_vals, b_vals), 3),
    }
    bci = _bootstrap_diff_ci(a_vals, b_vals)
    out["boot_ci_low"] = round(float(bci[1]), 3)
    out["boot_ci_high"] = round(float(bci[2]), 3)

    # Paired Wilcoxon (if enough matched pairs and differences non-zero)
    if len(common) >= 5 and not np.allclose(paired_a, paired_b):
        try:
            w_stat, w_p = stats.wilcoxon(paired_a, paired_b,
                                         zero_method="wilcox",
                                         alternative="two-sided")
            out["wilcoxon_p"] = round(float(w_p), 4)
        except ValueError:
            out["wilcoxon_p"] = float("nan")
    else:
        out["wilcoxon_p"] = float("nan")

    # Unpaired Mann-Whitney U
    try:
        u_stat, u_p = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        out["mwu_p"] = round(float(u_p), 4)
    except ValueError:
        out["mwu_p"] = float("nan")
    return out


VALID_METHODS = (
    "absorber", "full_restart", "naive", "ignore",
    "checkpoint5", "oracle", "langgraph_interrupt",
)


def _combine_sources() -> pd.DataFrame:
    """Combine all real-LLM CSVs that exist. main_ds takes priority as
    the current-generation data; main_real is kept for cross-LLM
    validation."""
    parts: list[pd.DataFrame] = []
    for fn in ("main_ds.csv", "main_real.csv", "newrev_ds.csv"):
        p = RESULTS / fn
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = fn
            parts.append(d)
    if not parts:
        raise SystemExit("no real-LLM CSVs found in results/")
    return pd.concat(parts, ignore_index=True)


def run_all(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = _combine_sources()
    rows: list[dict] = []
    metrics = ["quality", "wasted_steps", "total_steps", "compensation_count"]
    methods = [m for m in df["method"].unique() if m in VALID_METHODS]
    # Absorber vs every other method
    for other in methods:
        if other == "absorber":
            continue
        for metric in metrics:
            rows.append(_compare_pair(df, "absorber", other, metric))
    # Also: full_restart vs naive for reference
    if "full_restart" in methods and "naive" in methods:
        for metric in metrics:
            rows.append(_compare_pair(df, "full_restart", "naive", metric))
    # LangGraph vs Absorber head-to-head (mirrors the paper's narrative)
    if "langgraph_interrupt" in methods:
        for metric in metrics:
            rows.append(_compare_pair(df, "langgraph_interrupt", "absorber", metric))
    return pd.DataFrame(rows)


def main() -> None:
    df = _combine_sources()
    print(f"stats_tests: pooling {len(df)} rows from "
          f"{sorted(df['source'].unique().tolist())}")
    print(f"  method counts: {dict(df['method'].value_counts())}")
    out = run_all(df)
    out_path = RESULTS / "tables" / "pairwise_stats.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    # Also a pretty console dump
    print(out.to_string(index=False))
    # Markdown table
    md_path = RESULTS / "tables" / "pairwise_stats.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write(out.to_markdown(index=False) + "\n")
    print(f"\nwrote {out_path} and {md_path}")


if __name__ == "__main__":
    main()
