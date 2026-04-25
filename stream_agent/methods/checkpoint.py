"""Baseline: Checkpoint Rollback.

Periodic state-save baseline inspired by LangGraph's checkpoint pattern
and classical software crash-recovery. Conceptually, the runtime saves a
snapshot every `interval` act events. When an injection arrives, roll
back to the most recent checkpoint and re-plan.

Implementation detail: we do not need a persistent snapshot table. Given
the trace, the most recent checkpoint corresponds to the largest
multiple of `interval` $\leq$ current act count. We then compensate the
act suffix between that checkpoint and the current position using the
same tool-inversion / compensation machinery as the other methods.

Tunable between Absorber (interval=1) and Full-Restart (interval=$\infty$).
Default interval=5 represents a realistic compromise: each checkpoint
costs some engineering overhead (serialisation, storage) while giving
finer-grained recovery than Full-Restart."""
from __future__ import annotations

from typing import Any

from stream_agent.events import ActEvent, InjEvent, ThkEvent
from stream_agent.methods.absorber import RevisionAbsorber
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class CheckpointMethod(RevisionMethod):
    """State-checkpoint rollback with configurable `interval`."""

    def __init__(self, interval: int = 5) -> None:
        assert interval >= 1
        self.interval = interval
        self.name = f"checkpoint_{interval}"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        new_spec = RevisionAbsorber._apply_revision(state.epistemic.spec, inj)

        # Count acts and compute target checkpoint (largest multiple of
        # interval strictly before the current act count).
        n_acts = sum(1 for e in state.epistemic.trace if isinstance(e, ActEvent))
        target_acts = (n_acts // self.interval) * self.interval
        if target_acts == n_acts:
            # Exactly at a checkpoint boundary -> roll back to the previous one.
            target_acts = max(0, target_acts - self.interval)

        # Locate the trace-event index corresponding to target_acts.
        idx = 0
        count = 0
        for i, e in enumerate(state.epistemic.trace):
            if isinstance(e, ActEvent):
                count += 1
                if count == target_acts:
                    idx = i + 1
                    break
        # If target_acts == 0, idx = 0 (discard everything pre-injection).
        if target_acts == 0:
            idx = 0
        k_star_idx = idx

        discarded = state.epistemic.trace[k_star_idx:]

        # Compensate discarded suffix in reverse.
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

        state.epistemic.trace = state.epistemic.trace[:k_star_idx]
        state.epistemic.spec = new_spec
        state.epistemic.append(ThkEvent(
            reasoning=(
                f"[checkpoint_{self.interval}] rolled back to checkpoint at act "
                f"{target_acts}; discarded {len(discarded)} events."
            )
        ))
