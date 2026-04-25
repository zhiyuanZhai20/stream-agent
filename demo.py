"""Minimal demo: run one task with a mid-execution injection, show the
trace before and after the Absorber kicks in."""
from __future__ import annotations

import asyncio

from stream_agent.agent import make_on_finish, make_react_step
from stream_agent.methods import (
    FullRestartMethod,
    IgnoreMethod,
    NaiveAbsorber,
    RevisionAbsorber,
)
from stream_agent.runtime import StreamRuntime

from streambench.scenarios import event_planning
from streambench.evaluator import evaluate_output


def run(method_cls, label: str) -> None:
    tools = event_planning.build_tools(rho_level=0.25)
    llm = event_planning.build_llm(tools, seed=0)
    method = method_cls()

    rt = StreamRuntime(
        initial_spec=event_planning.INITIAL_SPEC,
        agent_step=make_react_step(),
        on_finish=make_on_finish(),
        tools=tools,
        llm=llm,
        method=method,
    )
    # Fire the injection right after the first K/X action completes. For
    # the ρ=0.25 event-planning registry the plan is
    # [search, read, write_plan, create_draft, send_notification(K), ...],
    # so we trigger after 5 acts.
    inj = event_planning.injection("substitutive")
    result = asyncio.run(rt.run(schedule=[(5, inj)]))
    q = evaluate_output("event_planning", result.final_spec, rt.state.world, result.final_answer)

    print(f"\n==================== {label} ====================")
    print(f"rho(T)={rt.tools.reversibility_ratio():.2f} | quality={q}")
    print(
        f"total_steps={result.total_steps} wasted={result.wasted_steps} "
        f"comp={result.compensation_count} x_fallback={result.x_fallback_count} "
        f"tokens_proxy={result.tokens_proxy}"
    )
    print("\n--- trace ---")
    for ev in result.trace_events:
        print(" ", ev.short())
    print("\n--- final world ---")
    for k, v in rt.state.world.data.items():
        if k.startswith("__"):
            continue
        print(f"  {k} = {v}")
    print(f"\n--- final spec ---\n{result.final_spec}")


if __name__ == "__main__":
    for cls, name in [
        (RevisionAbsorber, "Revision Absorber (ours)"),
        (FullRestartMethod, "Full Restart"),
        (NaiveAbsorber, "Naive Absorber"),
        (IgnoreMethod, "Ignore"),
    ]:
        run(cls, name)
