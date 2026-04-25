"""Baseline: Full-restart.

Compensates all K/X-class actions executed so far, discards the entire
trace, and restarts execution from scratch under the updated specification."""
from __future__ import annotations

from typing import Any

from stream_agent.events import ActEvent, InjEvent, ThkEvent
from stream_agent.methods.absorber import RevisionAbsorber
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class FullRestartMethod(RevisionMethod):
    name = "full_restart"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        new_spec = RevisionAbsorber._apply_revision(state.epistemic.spec, inj)

        trace = state.epistemic.trace
        discarded = list(trace)
        # Compensate all K/R in reverse; X goes to fallback counter.
        for ev in reversed(discarded):
            if not isinstance(ev, ActEvent):
                continue
            cls = ev.reversibility
            if cls == "I":
                continue
            try:
                tool = tools.get(ev.tool_name)
            except KeyError:
                continue
            if cls == "R":
                tool.invert(state.world, ev.args, ev.result)
                stats["compensation_count"] += 1
            elif cls == "K":
                tool.compensate(state.world, ev.args, ev.result)
                stats["compensation_count"] += 1
            elif cls == "X":
                stats["x_fallback_count"] += 1

        stats["wasted_steps"] += sum(1 for ev in discarded if isinstance(ev, ActEvent))
        stats["restart_count"] += 1

        # Fully truncate the trace, then set the updated spec.
        state.epistemic.trace = []
        state.epistemic.spec = new_spec
        state.epistemic.append(ThkEvent(
            reasoning=f"[full_restart] discarded {len(discarded)} events; restarting."
        ))
