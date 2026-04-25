"""Validate the compatibility classifier (Section 7, §8 discussion).

The paper claims LLMs judge tool-reversibility / action-compatibility with
>90% agreement with human experts. Here we construct a labelled
action-compatibility dataset from StreamBench's compat rules (acting as
'ground truth') and measure the mock LLM's agreement at different noise
levels. This lets us predict the algorithm's behaviour under realistic
classification noise.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from stream_agent.llm import MockLLM, _parse_action_repr
from streambench import SCENARIOS


def _generate_cases(scenario_name: str, n: int, seed: int) -> list[dict]:
    sc = SCENARIOS[scenario_name]
    tools_full = sc.build_tools(0.25)
    rng = random.Random(seed)
    cases: list[dict] = []
    # generate specs by composing the base spec with 0, 1, or 2 revisions
    base = sc.INITIAL_SPEC
    rev_types = ["additive", "restrictive", "substitutive"]
    for _ in range(n):
        k = rng.choice([0, 1, 2])
        s = base
        for _ in range(k):
            kind = rng.choice(rev_types)
            inj = sc.injection(kind)
            sep = {"additive": "+", "restrictive": "!", "substitutive": "~"}[kind]
            s = f"{s}\n{sep} {inj.revision}"
        # sample a K/X action from the scenario's plan (with random args)
        tools = [t for t in tools_full.list() if t.reversibility.value in ("K", "X")]
        if not tools:
            continue
        tool = rng.choice(tools)
        # Use representative args from the scripted plan (if possible)
        plan = sc.plan_for(s, tools_full)
        target_args = {}
        for step in plan.steps:
            if step.get("tool") == tool.name:
                target_args = dict(step.get("args", {}))
                break
        # Sometimes perturb args to create synthetic incompatibility:
        if rng.random() < 0.4:
            if "body" in target_args:
                target_args["body"] = target_args["body"] + " (old)"
            if "item" in target_args:
                target_args["item"] = target_args["item"] + "_legacy"
        cases.append({
            "scenario": scenario_name,
            "spec": s,
            "tool": tool.name,
            "args": target_args,
            "truth": sc.compat(s, {"name": tool.name, "args": target_args}),
        })
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_scenario", type=int, default=300)
    ap.add_argument("--out", default="results/classifier_accuracy.csv")
    args = ap.parse_args()

    # Measure agreement at different injected noise levels.
    rows: list[dict] = []
    for scenario_name in SCENARIOS:
        cases = _generate_cases(scenario_name, args.n_per_scenario, seed=42)
        for noise in (0.0, 0.05, 0.10, 0.20, 0.30):
            for trial in range(5):
                # A 'noisy' judge stands in for an imperfect LLM.
                sc = SCENARIOS[scenario_name]
                llm = MockLLM(
                    plan_for=lambda _s: None,  # unused
                    compat_fn=sc.compat,
                    seed=trial * 1000 + int(noise * 1000),
                    compat_noise=noise,
                )
                agree = 0
                total = 0
                for c in cases:
                    action_repr = f"{c['tool']}({', '.join(f'{k}={v}' for k,v in c['args'].items())})"
                    pred = llm.check_compatible(c["spec"], action_repr)
                    # API returns (bool, tokens_used)
                    if isinstance(pred, tuple):
                        pred = pred[0]
                    if bool(pred) == bool(c["truth"]):
                        agree += 1
                    total += 1
                acc = agree / total if total else 0.0
                rows.append({
                    "scenario": scenario_name,
                    "noise": noise,
                    "trial": trial,
                    "n": total,
                    "accuracy": round(acc, 4),
                })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
