"""Main experimental grid (Section 7).

    3 scenarios x 4 rho levels x 3 revision types x 4 methods x N seeds
      = 144 conditions x N seeds

Writes:
  results/main.csv     (wide-format; one row per run)
  results/main.jsonl   (same rows as JSONL)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from streambench import REVISION_TYPES, RHO_LEVELS, SCENARIOS
from experiments.runner import METHODS, run_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds per condition")
    ap.add_argument("--compat_noise", type=float, default=0.10,
                    help="probability that the compatibility judge flips (paper: ~10%)")
    ap.add_argument("--plan_jitter", type=float, default=0.15,
                    help="probability of swapping consecutive I-class plan steps")
    ap.add_argument("--out", type=str, default="results/main.csv")
    ap.add_argument("--jsonl", type=str, default="results/main.jsonl")
    args = ap.parse_args()

    out_csv = Path(args.out)
    out_jsonl = Path(args.jsonl)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    total = len(SCENARIOS) * len(RHO_LEVELS) * len(REVISION_TYPES) * len(METHODS) * args.seeds
    done = 0
    for scenario_name in SCENARIOS:
        for rho in RHO_LEVELS:
            for rev in REVISION_TYPES:
                for method_name in METHODS:
                    for seed in range(args.seeds):
                        res = run_one(
                            scenario_name=scenario_name,
                            rho_level=rho,
                            revision_type=rev,
                            method_name=method_name,
                            seed=seed,
                            compat_noise=args.compat_noise,
                            plan_jitter=args.plan_jitter,
                        )
                        res["compat_noise"] = args.compat_noise
                        res["plan_jitter"] = args.plan_jitter
                        rows.append(res)
                        done += 1
                        if done % 25 == 0 or done == total:
                            print(f"[{done}/{total}] {scenario_name} rho={rho} "
                                  f"{rev} {method_name} seed={seed} q={res['quality']}")

    keys = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out_csv} and {out_jsonl}")


if __name__ == "__main__":
    main()
