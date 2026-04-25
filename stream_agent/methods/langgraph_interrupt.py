"""Baseline: LangGraph-style interrupt.

Models the published LangGraph `interrupt()` pattern for human-in-the-loop
agent execution. At the point of interruption, the system pauses and
presents the revision to the operator, who decides how to react.

In the real LangGraph deployment the operator has full freedom. We
simulate the MOST COMMON operator behaviour reported in the LangGraph
docs and case studies:

    "When a spec is revised, the operator reviews the trace, undoes any
    action that WROTE to the external world (K/X-class), and leaves
    in-memory research/drafts (I/R-class) alone."

Concretely we compensate every K-class action in reverse (mirroring the
Full-Restart machinery) but KEEP the I/R prefix of the trace. We then
apply the revised spec and continue. No automatic consistency check is
performed -- that is the distinguishing feature of Absorber.

This baseline sits strictly between Full-Restart (reverts everything,
including I/R research) and Naive (reverts nothing). Absorber is more
surgical than either: it reverts only K/X actions whose arguments
concretely conflict with the revision, keeping K-class audit entries
that are still correct. In workloads where most already-committed
K-actions remain compatible (additive/restrictive revisions), Absorber
should strictly dominate LangGraphInterrupt on wasted work while
matching quality; on substitutive revisions (most actions conflict) the
two converge."""
from __future__ import annotations

from typing import Any

from stream_agent.events import ActEvent, InjEvent, ThkEvent
from stream_agent.methods.absorber import RevisionAbsorber
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class LangGraphInterruptMethod(RevisionMethod):
    name = "langgraph_interrupt"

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
        # Split the trace into an I/R prefix and a suffix that starts at
        # the FIRST K/X act; operator keeps the prefix, unwinds the suffix.
        split_idx = len(trace)
        for i, ev in enumerate(trace):
            if isinstance(ev, ActEvent) and ev.reversibility in ("K", "X"):
                split_idx = i
                break

        suffix = trace[split_idx:]

        # Compensate the suffix in reverse exactly like Full-Restart but
        # limited to K/X (we never touch R-class drafts; operator leaves
        # those in place as "useful work").
        for ev in reversed(suffix):
            if not isinstance(ev, ActEvent):
                continue
            cls = ev.reversibility
            if cls == "I" or cls == "R":
                # Operator deliberately keeps these; they are safe to
                # remain in-world (searches are idempotent; drafts can
                # be overwritten).
                continue
            try:
                tool = tools.get(ev.tool_name)
            except KeyError:
                continue
            if cls == "K":
                tool.compensate(state.world, ev.args, ev.result)
                stats["compensation_count"] += 1
            elif cls == "X":
                stats["x_fallback_count"] += 1

        # Operator's waste = every act in the suffix, K/X or not, since
        # the operator had to triage them.
        wasted = sum(1 for ev in suffix if isinstance(ev, ActEvent))
        stats["wasted_steps"] += wasted

        # Truncate trace to the I/R prefix, then set updated spec.
        state.epistemic.trace = trace[:split_idx]
        state.epistemic.spec = new_spec
        state.epistemic.append(ThkEvent(
            reasoning=(
                f"[langgraph_interrupt] operator reviewed; undid "
                f"{len(suffix)} post-commit acts, kept I/R prefix "
                f"({split_idx} events)."
            )
        ))
