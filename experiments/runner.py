"""One-run executor. Supports either MockLLM (offline, free) or
OpenAICompatLLM (real API, real tokens). The quality metric is computed
by a separate LLM-as-judge (LLMJudge) when the user supplies one; the
heuristic evaluator is used as a fallback for MockLLM runs.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from stream_agent.agent import make_on_finish, make_react_step
from stream_agent.methods import (
    CheckpointMethod,
    FullRestartMethod,
    IgnoreMethod,
    LangGraphInterruptMethod,
    NaiveAbsorber,
    OracleMethod,
    RevisionAbsorber,
)
from stream_agent.runtime import RevisionMethod, RunResult, StreamRuntime

from streambench import SCENARIOS
from streambench.evaluator import evaluate_output
from streambench.llm_judge import LLMJudge


METHODS: dict[str, Callable[[], RevisionMethod]] = {
    "absorber": lambda: RevisionAbsorber(),
    "full_restart": lambda: FullRestartMethod(),
    "naive": lambda: NaiveAbsorber(),
    "ignore": lambda: IgnoreMethod(),
    "checkpoint5": lambda: CheckpointMethod(interval=5),
    "oracle": lambda: OracleMethod(),
    "langgraph_interrupt": lambda: LangGraphInterruptMethod(),
}


def _world_state_effects_summary(world) -> str:
    """Render public world-state entries with their concrete content so the
    judge can detect contradictions between the revised spec and what was
    actually done."""
    data = world.data
    if not data:
        return "(no effects)"
    lines: list[str] = []
    for k, v in data.items():
        if k.startswith("__"):
            continue
        if isinstance(v, list):
            if not v:
                continue
            lines.append(f"[{k}] ({len(v)} entries):")
            for i, item in enumerate(v, 1):
                if isinstance(item, dict):
                    content = ", ".join(f"{kk}={vv}" for kk, vv in item.items())
                else:
                    content = str(item)
                if len(content) > 400:
                    content = content[:397] + "..."
                lines.append(f"  {i}. {content}")
        else:
            s = str(v)
            if len(s) > 400:
                s = s[:397] + "..."
            lines.append(f"[{k}] = {s}")
    return "\n".join(lines) if lines else "(no public effects)"


def _first_kx_trigger_count(plan, tools) -> int:
    for i, step in enumerate(plan.steps):
        tool_name = step.get("tool")
        if not tool_name:
            continue
        try:
            cls = tools.get(tool_name).reversibility.value
        except KeyError:
            continue
        if cls in ("K", "X"):
            return i + 1
    return -1


def run_one(
    scenario_name: str,
    rho_level: float,
    revision_type: str,
    method_name: str,
    seed: int = 0,
    max_steps: int = 30,
    compat_noise: float = 0.0,
    plan_jitter: float = 0.0,
    # ---- real-LLM plumbing ----
    llm_factory: Optional[Callable[[], Any]] = None,
    compat_llm_factory: Optional[Callable[[], Any]] = None,
    judge: Optional[LLMJudge] = None,
    agent_llm_kind: str = "mock",  # "mock" | "real"
) -> dict[str, Any]:
    import time as _time
    _t_run_start = _time.time()
    scenario = SCENARIOS[scenario_name]
    tools = scenario.build_tools(rho_level)

    if agent_llm_kind == "real":
        assert llm_factory is not None, "real agent_llm_kind requires llm_factory"
        llm = llm_factory()
    else:
        llm = scenario.build_llm(tools, seed=seed,
                                 compat_noise=compat_noise, plan_jitter=plan_jitter)
    method = METHODS[method_name]()

    inj = scenario.injection(revision_type)

    # Oracle mode: bake the revision into the initial specification and
    # treat the scheduled injection as a no-op (the agent already knows
    # the final spec at t=0).
    if method_name == "oracle":
        rev_marker = {"additive": "+", "restrictive": "!", "substitutive": "~",
                      "cancellation": "X", "priority_shift": "~"}
        initial_spec = f"{scenario.INITIAL_SPEC}\n{rev_marker.get(inj.revision_type, '+')} {inj.revision}"
    else:
        initial_spec = scenario.INITIAL_SPEC

    plan = scenario.plan_for(initial_spec, tools)
    # If there is any K/X tool in the registry, use the actual-execution
    # trigger: fire right after the agent's first K/X-class act. This is
    # the faithful paper protocol and is robust to agents that re-order
    # or redundantly call I/R tools.
    has_kx = any(t.reversibility.value in ("K", "X") for t in tools.list())
    if has_kx:
        trigger = "after_first_kx"
    else:
        trigger = _first_kx_trigger_count(plan, tools)
        if trigger < 0:
            act_steps = sum(1 for s in plan.steps if "tool" in s)
            trigger = max(1, act_steps // 2)

    compat_llm = compat_llm_factory() if compat_llm_factory is not None else None
    runtime = StreamRuntime(
        initial_spec=initial_spec,
        agent_step=make_react_step(),
        on_finish=make_on_finish(),
        tools=tools,
        llm=llm,
        method=method,
        max_steps=max_steps,
        compat_llm=compat_llm,
    )
    # For oracle, skip the injection entirely (already baked into spec).
    schedule = [] if method_name == "oracle" else [(trigger, inj)]
    _t_exec_start = _time.time()
    result: RunResult = asyncio.run(runtime.run(schedule=schedule))
    _t_exec_end = _time.time()
    wall_time_sec = _t_exec_end - _t_exec_start

    # Construct the ground-truth spec that the JUDGE should evaluate against:
    # S_0 plus every injection that was scheduled to arrive, regardless of
    # whether the method chose to absorb or ignore them. `result.final_spec`
    # is what the *agent* ended up operating on (which differs for Ignore).
    rev_marker = {"additive": "+", "restrictive": "!", "substitutive": "~",
                  "cancellation": "X", "priority_shift": "~"}
    truth_spec = scenario.INITIAL_SPEC
    # For non-oracle runs, append scheduled injection. For oracle, spec
    # already contains it so use initial_spec directly.
    if method_name == "oracle":
        truth_spec = initial_spec
    else:
        for _, sched_inj in schedule:
            marker = rev_marker.get(sched_inj.revision_type, "+")
            truth_spec = f"{truth_spec}\n{marker} {sched_inj.revision}"

    # Quality: prefer the LLM judge; fall back to heuristic.
    judge_tokens = 0
    if judge is not None:
        world_state_effects = _world_state_effects_summary(runtime.state.world)
        tools_available = tools.describe()
        judge_res = judge.score(
            truth_spec, result.final_answer,
            world_state_effects=world_state_effects,
            tools_available=tools_available,
        )
        quality = round(judge_res.mean, 2)
        judge_scores = list(judge_res.scores)
        judge_raws = list(judge_res.raw_responses)
        judge_tokens = judge_res.tokens_used
    else:
        quality = evaluate_output(
            scenario_name=scenario_name,
            final_spec=result.final_spec,
            world=runtime.state.world,
            final_answer=result.final_answer,
        )
        judge_scores = [int(quality)] * 3
        judge_raws = []

    return {
        "scenario": scenario_name,
        "rho": rho_level,
        "revision_type": revision_type,
        "method": method_name,
        "seed": seed,
        "agent_llm_kind": agent_llm_kind,
        "quality": quality,
        "judge_scores": judge_scores,
        "judge_raws": judge_raws,
        "judge_tokens": judge_tokens,
        "truth_spec": truth_spec,
        "agent_final_spec": result.final_spec,
        "total_steps": result.total_steps,
        "wasted_steps": result.wasted_steps,
        "compensation_count": result.compensation_count,
        "x_fallback_count": result.x_fallback_count,
        "tokens_proxy": result.tokens_proxy,
        "real_tokens": result.real_tokens,
        "real_input_tokens": result.real_input_tokens,
        "real_output_tokens": result.real_output_tokens,
        "absorber_tokens": result.absorber_tokens,
        "llm_calls": result.llm_calls,
        "pre_injection_steps": result.pre_injection_steps,
        "post_injection_steps": result.total_steps - result.pre_injection_steps,
        "wall_time_sec": round(wall_time_sec, 2),
        "post_injection_sec": round(
            wall_time_sec * max(0.0, (result.total_steps - result.pre_injection_steps))
                / max(1, result.total_steps),
            2,
        ),
        "final_answer": result.final_answer,
        "registry_rho": result.rho,
        "trigger_after_acts": trigger,
    }
