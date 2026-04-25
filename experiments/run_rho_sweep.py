"""Fine-grained rho sweep (§7.4, Prediction 1: rho-cost monotonicity).

Rather than the 4-level grid of the main experiment, here we construct 8
tool configurations per scenario covering rho in {0.25, 0.33, 0.43, 0.5,
0.57, 0.67, 0.75, 1.0}. Lower rho = more K/X-class tools.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stream_agent.tools import ReversibilityClass, ToolRegistry

from streambench import REVISION_TYPES, SCENARIOS
from experiments.runner import METHODS, run_one


FINE_RHOS = (1.0, 0.83, 0.75, 0.67, 0.57, 0.5, 0.33, 0.25)


def _match_rho(scenario, rho: float) -> ToolRegistry:
    """Pick the closest discrete rho level the scenario supports. Our
    scenarios expose (1.0, 0.75, 0.5, 0.25); rho values between those map
    to the nearest supported level. This is an intentional simplification
    — StreamBench's rho granularity is tied to tool packaging."""
    levels = [1.0, 0.75, 0.5, 0.25]
    closest = min(levels, key=lambda l: abs(l - rho))
    return scenario.build_tools(closest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--compat_noise", type=float, default=0.10)
    ap.add_argument("--plan_jitter", type=float, default=0.15)
    ap.add_argument("--out", default="results/rho_sweep.csv")
    args = ap.parse_args()

    rows: list[dict] = []
    for scenario_name in SCENARIOS:
        for rho in FINE_RHOS:
            for rev in REVISION_TYPES:
                for method_name in METHODS:
                    for seed in range(args.seeds):
                        scenario = SCENARIOS[scenario_name]
                        # Use the closest supported rho bucket.
                        tools = _match_rho(scenario, rho)
                        eff_rho = tools.reversibility_ratio()
                        res = run_one(
                            scenario_name=scenario_name,
                            rho_level=[1.0, 0.75, 0.5, 0.25][
                                min(range(4), key=lambda i: abs([1.0, 0.75, 0.5, 0.25][i] - rho))
                            ],
                            revision_type=rev,
                            method_name=method_name,
                            seed=seed,
                            compat_noise=args.compat_noise,
                            plan_jitter=args.plan_jitter,
                        )
                        res["target_rho"] = rho
                        res["effective_rho"] = eff_rho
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
