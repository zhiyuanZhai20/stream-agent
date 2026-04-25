"""Generate LaTeX tables (booktabs-style) and Markdown tables from CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path("results")
TABDIR = RESULTS / "tables"
TABDIR.mkdir(parents=True, exist_ok=True)


METHOD_ORDER = ["absorber", "full_restart", "naive", "ignore"]
METHOD_LABEL = {
    "absorber": "Revision Absorber (ours)",
    "full_restart": "Full Restart",
    "naive": "Naive Absorber",
    "ignore": "Ignore",
}


def _mean_std(g: pd.Series) -> str:
    if len(g) == 0:
        return "--"
    m = g.astype(float).mean()
    s = g.astype(float).std(ddof=1)
    if np.isnan(s):
        s = 0.0
    return f"{m:.2f}\\,$\\pm$\\,{s:.2f}"


def _md_mean_std(g: pd.Series) -> str:
    m = g.astype(float).mean()
    s = g.astype(float).std(ddof=1)
    if np.isnan(s):
        s = 0.0
    return f"{m:.2f} ± {s:.2f}"


# ---------------------------------------------------------------------------
# Table 1: Main results aggregated across all conditions, by method.


def table_main(df: pd.DataFrame) -> None:
    metrics = [
        ("quality", "Quality (1-5)"),
        ("wasted_steps", "Wasted Steps"),
        ("compensation_count", "Compensations"),
        ("x_fallback_count", "X-Fallbacks"),
        ("total_steps", "Total Steps"),
        ("real_tokens", "Tokens"),
    ]
    lines_tex = []
    lines_tex.append(r"\begin{tabular}{l" + "c" * len(metrics) + "}")
    lines_tex.append(r"\toprule")
    lines_tex.append(
        "Method & " + " & ".join(m[1] for m in metrics) + r" \\"
    )
    lines_tex.append(r"\midrule")

    lines_md = ["| Method | " + " | ".join(m[1] for m in metrics) + " |",
                "|---" * (len(metrics) + 1) + "|"]
    for method in METHOD_ORDER:
        sub = df[df["method"] == method]
        row_tex = [METHOD_LABEL[method]]
        row_md = [METHOD_LABEL[method]]
        for key, _ in metrics:
            row_tex.append(_mean_std(sub[key]))
            row_md.append(_md_mean_std(sub[key]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")

    (TABDIR / "table1_main.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table1_main.md").write_text("\n".join(lines_md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Table 2: method × rho grid (quality and wasted steps)


def table_rho(df: pd.DataFrame) -> None:
    rhos = sorted(df["rho"].astype(float).unique(), reverse=True)
    lines_tex = [r"\begin{tabular}{l" + "c" * (2 * len(rhos)) + "}",
                 r"\toprule"]
    header = ["Method"]
    for r in rhos:
        header.append(f"Q@$\\rho={r:.2f}$")
    for r in rhos:
        header.append(f"W@$\\rho={r:.2f}$")
    lines_tex.append(" & ".join(header) + r" \\")
    lines_tex.append(r"\midrule")

    lines_md = ["| Method | " + " | ".join([f"Q@ρ={r:.2f}" for r in rhos])
                + " | " + " | ".join([f"Waste@ρ={r:.2f}" for r in rhos]) + " |",
                "|---" * (2 * len(rhos) + 1) + "|"]
    for method in METHOD_ORDER:
        row_tex = [METHOD_LABEL[method]]
        row_md = [METHOD_LABEL[method]]
        for r in rhos:
            sub = df[(df["method"] == method) & (df["rho"].astype(float) == r)]
            row_tex.append(_mean_std(sub["quality"]))
            row_md.append(_md_mean_std(sub["quality"]))
        for r in rhos:
            sub = df[(df["method"] == method) & (df["rho"].astype(float) == r)]
            row_tex.append(_mean_std(sub["wasted_steps"]))
            row_md.append(_md_mean_std(sub["wasted_steps"]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")

    (TABDIR / "table2_rho.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table2_rho.md").write_text("\n".join(lines_md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Table 3: method × revision type (quality and wasted steps).


def table_revision(df: pd.DataFrame) -> None:
    revs = ["additive", "restrictive", "substitutive"]
    lines_tex = [r"\begin{tabular}{l" + "c" * (2 * len(revs)) + "}",
                 r"\toprule"]
    header = ["Method"]
    for r in revs:
        header.append(f"Q@{r}")
    for r in revs:
        header.append(f"W@{r}")
    lines_tex.append(" & ".join(header) + r" \\")
    lines_tex.append(r"\midrule")

    lines_md = ["| Method | " + " | ".join([f"Q@{r}" for r in revs])
                + " | " + " | ".join([f"Waste@{r}" for r in revs]) + " |",
                "|---" * (2 * len(revs) + 1) + "|"]
    for method in METHOD_ORDER:
        row_tex = [METHOD_LABEL[method]]
        row_md = [METHOD_LABEL[method]]
        for r in revs:
            sub = df[(df["method"] == method) & (df["revision_type"] == r)]
            row_tex.append(_mean_std(sub["quality"]))
            row_md.append(_md_mean_std(sub["quality"]))
        for r in revs:
            sub = df[(df["method"] == method) & (df["revision_type"] == r)]
            row_tex.append(_mean_std(sub["wasted_steps"]))
            row_md.append(_md_mean_std(sub["wasted_steps"]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")

    (TABDIR / "table3_revision.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table3_revision.md").write_text("\n".join(lines_md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Table 4: timing ablation


def table_timing(df: pd.DataFrame) -> None:
    timings = ["early", "mid", "late", "very_late"]
    metrics = [("wasted_steps", "W"), ("quality", "Q"), ("compensation_count", "C")]
    lines_tex = [r"\begin{tabular}{l" + "c" * (len(metrics) * len(timings)) + "}",
                 r"\toprule"]
    header = ["Method"]
    for metric, label in metrics:
        for t in timings:
            header.append(f"{label}@{t}")
    lines_tex.append(" & ".join(header) + r" \\")
    lines_tex.append(r"\midrule")

    lines_md = ["| Method | " + " | ".join(header[1:]) + " |",
                "|---" * (len(header)) + "|"]
    for method in METHOD_ORDER:
        row_tex = [METHOD_LABEL[method]]
        row_md = [METHOD_LABEL[method]]
        for metric, _ in metrics:
            for t in timings:
                sub = df[(df["method"] == method) & (df["timing"] == t)]
                row_tex.append(_mean_std(sub[metric]))
                row_md.append(_md_mean_std(sub[metric]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")
    (TABDIR / "table4_timing.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table4_timing.md").write_text("\n".join(lines_md), encoding="utf-8")


# ---------------------------------------------------------------------------


def table_multi(df: pd.DataFrame) -> None:
    ns = sorted(df["n_injections"].unique())
    lines_tex = [r"\begin{tabular}{l" + "c" * (2 * len(ns)) + "}",
                 r"\toprule"]
    header = ["Method"]
    for n in ns:
        header.append(f"Q@n={n}")
    for n in ns:
        header.append(f"W@n={n}")
    lines_tex.append(" & ".join(header) + r" \\")
    lines_tex.append(r"\midrule")

    lines_md = ["| Method | " + " | ".join(header[1:]) + " |",
                "|---" * len(header) + "|"]
    for method in METHOD_ORDER:
        row_tex = [METHOD_LABEL[method]]
        row_md = [METHOD_LABEL[method]]
        for n in ns:
            sub = df[(df["method"] == method) & (df["n_injections"] == n)]
            row_tex.append(_mean_std(sub["quality"]))
            row_md.append(_md_mean_std(sub["quality"]))
        for n in ns:
            sub = df[(df["method"] == method) & (df["n_injections"] == n)]
            row_tex.append(_mean_std(sub["wasted_steps"]))
            row_md.append(_md_mean_std(sub["wasted_steps"]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")
    (TABDIR / "table5_multi.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table5_multi.md").write_text("\n".join(lines_md), encoding="utf-8")


def table_classifier(df: pd.DataFrame) -> None:
    noises = sorted(df["noise"].astype(float).unique())
    scenarios = sorted(df["scenario"].unique())
    lines_tex = [r"\begin{tabular}{l" + "c" * len(noises) + "}",
                 r"\toprule"]
    lines_tex.append("Scenario & " + " & ".join(f"noise={n:.2f}" for n in noises) + r" \\")
    lines_tex.append(r"\midrule")
    lines_md = ["| Scenario | " + " | ".join(f"noise={n:.2f}" for n in noises) + " |",
                "|---" * (len(noises) + 1) + "|"]
    for s in scenarios:
        row_tex = [s]
        row_md = [s]
        for n in noises:
            sub = df[(df["scenario"] == s) & (df["noise"].astype(float) == n)]
            row_tex.append(_mean_std(sub["accuracy"]))
            row_md.append(_md_mean_std(sub["accuracy"]))
        lines_tex.append(" & ".join(row_tex) + r" \\")
        lines_md.append("| " + " | ".join(row_md) + " |")
    lines_tex.append(r"\bottomrule")
    lines_tex.append(r"\end{tabular}")
    (TABDIR / "table6_classifier.tex").write_text("\n".join(lines_tex), encoding="utf-8")
    (TABDIR / "table6_classifier.md").write_text("\n".join(lines_md), encoding="utf-8")


# ---------------------------------------------------------------------------


def main() -> None:
    main_path = RESULTS / "main_real.csv"
    if not main_path.exists():
        main_path = RESULTS / "main.csv"
    main_df = pd.read_csv(main_path)
    timing_df = pd.read_csv(RESULTS / "timing.csv")
    multi_df = pd.read_csv(RESULTS / "multi_injection.csv")
    clf_df = pd.read_csv(RESULTS / "classifier_accuracy.csv")

    table_main(main_df)
    table_rho(main_df)
    table_revision(main_df)
    table_timing(timing_df)
    table_multi(multi_df)
    table_classifier(clf_df)

    print(f"wrote tables to {TABDIR.resolve()}")
    for p in sorted(TABDIR.iterdir()):
        print(" ", p.name)


if __name__ == "__main__":
    main()
