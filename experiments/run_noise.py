"""Robustness to noisy compatibility judgments (Limitations, §8).

Paper notes: 'The compatibility judgment in Step 1 is an LLM call and may
err. Our theory assumes error-free classification (Assumption 1);
robustness under noisy classification is an important direction.'

Sweep compat_noise ∈ {0, 0.05, 0.10, 0.20, 0.30, 0.40} and report how each
method's quality/wasted_steps degrade.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from streambench import REVISION_TYPES, SCENARIOS
from experiments.runner import METHODS, run_one


NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--plan_jitter", type=float, default=0.0)
    ap.add_argument("--out", default="results/noise.csv")
    args = ap.parse_args()

    rows: list[dict] = []
    for noise in NOISE_LEVELS:
        for scenario_name in SCENARIOS:
            for rev in REVISION_TYPES:
                for method_name in METHODS:
                    for seed in range(args.seeds):
                        res = run_one(
                            scenario_name=scenario_name,
                            rho_level=args.rho,
                            revision_type=rev,
                            method_name=method_name,
                            seed=seed,
                            compat_noise=noise,
                            plan_jitter=args.plan_jitter,
                        )
                        res["noise"] = noise
                        rows.append(res)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
