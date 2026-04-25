"""Post-hoc analysis: aggregate main.csv and report per-method/per-rho means."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_", dest="in_", default="results/main.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.in_).open(encoding="utf-8")))
    if not rows:
        print("no rows")
        return

    def to_f(x: str) -> float:
        try:
            return float(x)
        except ValueError:
            return 0.0

    agg: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    counts: dict[tuple, int] = defaultdict(int)

    metric_keys = ["quality", "wasted_steps", "compensation_count",
                   "x_fallback_count", "total_steps", "tokens_proxy"]

    # aggregate by (method, rho)
    for r in rows:
        key = (r["method"], r["rho"])
        counts[key] += 1
        for m in metric_keys:
            agg[key][m] += to_f(r[m])

    print("\n=== Means by method × rho ===")
    header = ["method", "rho", "N"] + metric_keys
    print("\t".join(header))
    keys_sorted = sorted(agg.keys(), key=lambda k: (k[0], -float(k[1])))
    for (method, rho) in keys_sorted:
        n = counts[(method, rho)]
        vals = [f"{agg[(method, rho)][m] / n:.2f}" for m in metric_keys]
        print("\t".join([method, str(rho), str(n)] + vals))

    # aggregate by (method, revision_type)
    print("\n=== Means by method × revision_type ===")
    agg2: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    counts2: dict[tuple, int] = defaultdict(int)
    for r in rows:
        key = (r["method"], r["revision_type"])
        counts2[key] += 1
        for m in metric_keys:
            agg2[key][m] += to_f(r[m])
    print("\t".join(["method", "revision_type", "N"] + metric_keys))
    for (method, rev) in sorted(agg2.keys()):
        n = counts2[(method, rev)]
        vals = [f"{agg2[(method, rev)][m] / n:.2f}" for m in metric_keys]
        print("\t".join([method, rev, str(n)] + vals))


if __name__ == "__main__":
    main()
