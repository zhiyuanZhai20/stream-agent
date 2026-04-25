"""Injection-timing ablation (§7.5) across ALL scenarios and revision types.

Timings:
  * early: before any K/X-class action (trigger = 0).
  * mid:   immediately after the first K/X-class action (trigger = idx+1).
  * late:  after ~90% of plan acts have completed.
  * very_late: after ALL K/X acts have completed (trigger = len(acts)-1).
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


TIMINGS = ("early", "mid", "late", "very_late")


def _trigger(timing: str, tools, plan) -> int:
    act_steps = sum(1 for s in plan.steps if "tool" in s)
    # find first K/X plan index
    first_kx = -1
    last_kx = -1
    idx = 0
    for s in plan.steps:
        tn = s.get("tool")
        if not tn:
            continue
        try:
            cls = tools.get(tn).reversibility.value
        except KeyError:
            idx += 1
            continue
        if cls in ("K", "X"):
            if first_kx < 0:
                first_kx = idx
            last_kx = idx
        idx += 1

    if timing == "early":
        return 0
    if timing == "mid":
        return (first_kx + 1) if first_kx >= 0 else max(1, act_steps // 2)
    if timing == "late":
        return max(1, int(act_steps * 0.9))
    if timing == "very_late":
        return (last_kx + 1) if last_kx >= 0 else act_steps
    raise ValueError(timing)


def run_one(scenario_name: str, rho: float, rev: str, method_name: str,
            timing: str, seed: int, compat_noise: float, plan_jitter: float) -> dict[str, Any]:
    sc = SCENARIOS[scenario_name]
    tools = sc.build_tools(rho)
    llm = sc.build_llm(tools, seed=seed, compat_noise=compat_noise, plan_jitter=plan_jitter)
    method = METHODS[method_name]()
    plan = sc.plan_for(sc.INITIAL_SPEC, tools)
    trigger = _trigger(timing, tools, plan)
    inj = sc.injection(rev)

    rt = StreamRuntime(
        initial_spec=sc.INITIAL_SPEC,
        agent_step=make_react_step(),
        on_finish=make_on_finish(),
        tools=tools,
        llm=llm,
        method=method,
    )
    result = asyncio.run(rt.run(schedule=[(trigger, inj)]))
    q = evaluate_output(scenario_name, result.final_spec, rt.state.world, result.final_answer)
    return {
        "scenario": scenario_name,
        "rho": rho,
        "revision_type": rev,
        "method": method_name,
        "timing": timing,
        "trigger": trigger,
        "seed": seed,
        "quality": q,
        "wasted_steps": result.wasted_steps,
        "compensation_count": result.compensation_count,
        "x_fallback_count": result.x_fallback_count,
        "total_steps": result.total_steps,
        "tokens_proxy": result.tokens_proxy,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--compat_noise", type=float, default=0.10)
    ap.add_argument("--plan_jitter", type=float, default=0.15)
    ap.add_argument("--out", default="results/timing.csv")
    args = ap.parse_args()

    rows: list[dict] = []
    for scenario_name in SCENARIOS:
        for rev in REVISION_TYPES:
            for method_name in METHODS:
                for timing in TIMINGS:
                    for seed in range(args.seeds):
                        res = run_one(scenario_name, args.rho, rev, method_name, timing,
                                      seed, args.compat_noise, args.plan_jitter)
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
