"""Multi-injection stress test.

Issues 1, 2, or 3 sequential injections over the course of a single task,
each fired after a different step boundary. Tests whether the Absorber
still delivers good adaptation cost under repeated revision. This is a
non-trivial case not directly present in the paper but natural for the
stream paradigm (§3.1).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path
from typing import Any

from stream_agent.agent import make_on_finish, make_react_step
from stream_agent.runtime import StreamRuntime

from experiments.runner import METHODS
from streambench import REVISION_TYPES, SCENARIOS
from streambench.evaluator import evaluate_output


def run_one(scenario_name: str, n_injections: int, method_name: str, seed: int,
            compat_noise: float, plan_jitter: float, rho: float = 0.25) -> dict[str, Any]:
    sc = SCENARIOS[scenario_name]
    tools = sc.build_tools(rho)
    llm = sc.build_llm(tools, seed=seed, compat_noise=compat_noise, plan_jitter=plan_jitter)
    method = METHODS[method_name]()
    plan = sc.plan_for(sc.INITIAL_SPEC, tools)
    act_steps = sum(1 for s in plan.steps if "tool" in s)

    # Choose injections of different types at different triggers.
    kinds = list(REVISION_TYPES)
    # Deterministic order per seed to aid reproducibility:
    order = [kinds[(seed + i) % len(kinds)] for i in range(n_injections)]
    # Evenly-spaced triggers across the plan:
    triggers = [max(1, int((i + 1) * act_steps / (n_injections + 1))) for i in range(n_injections)]
    schedule = [(triggers[i], sc.injection(order[i])) for i in range(n_injections)]

    rt = StreamRuntime(
        initial_spec=sc.INITIAL_SPEC,
        agent_step=make_react_step(),
        on_finish=make_on_finish(),
        tools=tools,
        llm=llm,
        method=method,
        max_steps=60,
    )
    result = asyncio.run(rt.run(schedule=schedule))
    q = evaluate_output(scenario_name, result.final_spec, rt.state.world, result.final_answer)
    return {
        "scenario": scenario_name,
        "rho": rho,
        "n_injections": n_injections,
        "injection_sequence": "+".join(order),
        "method": method_name,
        "seed": seed,
        "quality": q,
        "wasted_steps": result.wasted_steps,
        "compensation_count": result.compensation_count,
        "total_steps": result.total_steps,
        "tokens_proxy": result.tokens_proxy,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--compat_noise", type=float, default=0.10)
    ap.add_argument("--plan_jitter", type=float, default=0.15)
    ap.add_argument("--out", default="results/multi_injection.csv")
    ap.add_argument("--max_injections", type=int, default=3,
                    help="Will sweep n = 1 .. max_injections.")
    args = ap.parse_args()

    rows: list[dict] = []
    for scenario_name in SCENARIOS:
        for n in range(1, args.max_injections + 1):
            for method_name in METHODS:
                for seed in range(args.seeds):
                    res = run_one(scenario_name, n, method_name, seed,
                                  args.compat_noise, args.plan_jitter)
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
