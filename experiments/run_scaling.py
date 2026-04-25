"""Plan-length scaling experiment.

Duplicates sub-plans to simulate longer tasks. Tests how each method's
adaptation cost scales with plan length when the injection still arrives
at the first K/X action.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path
from typing import Any

from stream_agent.agent import make_on_finish, make_react_step
from stream_agent.llm import MockLLM, ScriptedPlan
from stream_agent.runtime import StreamRuntime

from experiments.runner import METHODS
from streambench import SCENARIOS
from streambench.evaluator import evaluate_output


def _repeated_plan(scenario, spec: str, tools, repeats: int) -> ScriptedPlan:
    base = scenario.plan_for(spec, tools).steps
    # Keep the 'finish' step at the end; repeat the preamble.
    core = [s for s in base if "finish" not in s]
    end = [s for s in base if "finish" in s]
    repeated = core * repeats + end
    return ScriptedPlan(steps=repeated)


def _first_kx_trigger(plan: ScriptedPlan, tools) -> int:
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
            return idx + 1
        idx += 1
    return max(1, idx // 2)


def run_one(scenario_name: str, repeats: int, method_name: str, rev: str, seed: int,
            compat_noise: float, plan_jitter: float) -> dict[str, Any]:
    sc = SCENARIOS[scenario_name]
    tools = sc.build_tools(0.25)
    plan = _repeated_plan(sc, sc.INITIAL_SPEC, tools, repeats)
    llm = MockLLM(
        plan_for=lambda _s, p=plan: p,
        compat_fn=sc.compat,
        seed=seed,
        compat_noise=compat_noise,
        plan_jitter=plan_jitter,
    )
    method = METHODS[method_name]()
    trigger = _first_kx_trigger(plan, tools)
    inj = sc.injection(rev)
    rt = StreamRuntime(
        initial_spec=sc.INITIAL_SPEC,
        agent_step=make_react_step(),
        on_finish=make_on_finish(),
        tools=tools,
        llm=llm,
        method=method,
        max_steps=200,
    )
    result = asyncio.run(rt.run(schedule=[(trigger, inj)]))
    q = evaluate_output(scenario_name, result.final_spec, rt.state.world, result.final_answer)
    return {
        "scenario": scenario_name,
        "repeats": repeats,
        "plan_length": sum(1 for s in plan.steps if "tool" in s),
        "method": method_name,
        "revision_type": rev,
        "seed": seed,
        "trigger": trigger,
        "quality": q,
        "wasted_steps": result.wasted_steps,
        "compensation_count": result.compensation_count,
        "total_steps": result.total_steps,
        "tokens_proxy": result.tokens_proxy,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--compat_noise", type=float, default=0.10)
    ap.add_argument("--plan_jitter", type=float, default=0.0)
    ap.add_argument("--out", default="results/scaling.csv")
    ap.add_argument("--max_repeats", type=int, default=4,
                    help="Will sweep repeats = 1 .. max_repeats.")
    args = ap.parse_args()

    rows: list[dict] = []
    for scenario_name in SCENARIOS:
        for repeats in range(1, args.max_repeats + 1):
            for rev in ("additive", "restrictive", "substitutive"):
                for method_name in METHODS:
                    for seed in range(args.seeds):
                        res = run_one(scenario_name, repeats, method_name, rev, seed,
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
