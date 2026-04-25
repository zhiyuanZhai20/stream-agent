"""Revision Absorber with Earliest-Conflict Rollback (Algorithm 1).

Guided by:
  * Proposition 1 (Irreversibility Cost Principle) -- the reversibility class
    of conflicting actions dictates the unavoidable cost.
  * Theorem 3 (Structural Optimality) -- rolling back to ibad-1 (just before
    the earliest incompatible K/X-class action) minimizes Ccomp + Cwaste.
"""
from __future__ import annotations

from typing import Any

from stream_agent.events import ActEvent, Event, InjEvent, ThkEvent
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ReversibilityClass, ToolRegistry


class RevisionAbsorber(RevisionMethod):
    name = "absorber"

    def __init__(self, x_fallback: str = "accept_and_adapt") -> None:
        # x_fallback ∈ {"accept_and_adapt", "escalate"}
        assert x_fallback in ("accept_and_adapt", "escalate")
        self.x_fallback = x_fallback

    # -----------------------------------------------------------------
    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        # Updated specification S' = S0 ∪ {phi}  (or with replacement, per type)
        new_spec = self._apply_revision(state.epistemic.spec, inj)

        trace = state.epistemic.trace
        # Indices of act-events only (algorithm scans actions).
        act_indices = [i for i, e in enumerate(trace) if isinstance(e, ActEvent)]

        # Step 1: Scan for earliest K/X-class conflict (Algorithm 1 lines 1-9).
        i_bad_idx_in_trace: int | None = None
        for i in act_indices:
            ev = trace[i]
            assert isinstance(ev, ActEvent)
            if ev.reversibility in ("K", "X"):
                action_repr = _repr_act(ev)
                res = llm.check_compatible(new_spec, action_repr)
                # Support both legacy (bool) and new ((bool, tokens)) return types.
                if isinstance(res, tuple):
                    compatible, tokens_used = res
                else:
                    compatible, tokens_used = bool(res), 0
                stats["absorber_tokens"] = stats.get("absorber_tokens", 0) + tokens_used
                stats["real_tokens"] = stats.get("real_tokens", 0) + tokens_used
                stats["llm_calls"] = stats.get("llm_calls", 0) + 1
                if not compatible:
                    i_bad_idx_in_trace = i
                    break

        # k* in terms of trace index: keep events[:k_star_idx+1], truncate after.
        if i_bad_idx_in_trace is None:
            k_star_idx = len(trace)  # no conflict; nothing to discard
        else:
            k_star_idx = i_bad_idx_in_trace  # keep everything *before* i_bad

        discarded = trace[k_star_idx:]  # events that will be rolled back

        # Step 2: Compensate the discarded suffix in reverse (Algorithm 1 lines 11-20).
        # Walk discarded events in REVERSE to unwind most-recent-first (LIFO).
        for ev in reversed(discarded):
            if not isinstance(ev, ActEvent):
                continue
            cls = ev.reversibility
            if cls == "I":
                continue  # no effect on W
            try:
                tool = tools.get(ev.tool_name)
            except KeyError:
                continue  # tool no longer registered; skip gracefully
            if cls == "R":
                tool.invert(state.world, ev.args, ev.result)
                stats["compensation_count"] += 1
            elif cls == "K":
                tool.compensate(state.world, ev.args, ev.result)
                stats["compensation_count"] += 1
            elif cls == "X":
                stats["x_fallback_count"] += 1
                # Per the paper, accept_and_adapt leaves W as-is and lets the
                # planner satisfy S' given this constraint if feasible. In
                # StreamBench, compatibility check already guaranteed the
                # conflicting X action is NOT in the kept prefix, but the
                # scan may still have landed on such an action as ibad; we
                # conservatively account a fallback.
                if self.x_fallback == "escalate":
                    # Record an escalation note into W and stop compensating.
                    state.world.set("__escalation__", ev.tool_name)

        # Count wasted steps (act events discarded).
        stats["wasted_steps"] += sum(1 for ev in discarded if isinstance(ev, ActEvent))

        # Step 3: Truncate epistemic context to k* (Algorithm 1 line 23).
        state.epistemic.trace = trace[:k_star_idx]
        state.epistemic.spec = new_spec

        # Append an explanatory thought so future planning sees the revision.
        state.epistemic.append(ThkEvent(
            reasoning=(
                f"[absorber] rolled back {len(discarded)} events to index "
                f"{k_star_idx} (ibad={i_bad_idx_in_trace}). new spec active."
            )
        ))

    # -----------------------------------------------------------------
    @staticmethod
    def _apply_revision(spec: str, inj: InjEvent) -> str:
        phi = inj.revision
        if inj.revision_type == "additive":
            return f"{spec}\n+ {phi}"
        if inj.revision_type == "restrictive":
            return f"{spec}\n! {phi}"
        if inj.revision_type == "substitutive":
            # Replace the ORIGINAL clause if marked via 'A -> B' convention;
            # otherwise treat as a substitution directive.
            return f"{spec}\n~ {phi}"
        return f"{spec}\n+ {phi}"


def _repr_act(ev: ActEvent) -> str:
    arg_str = ", ".join(f"{k}={v}" for k, v in ev.args.items())
    return f"{ev.tool_name}({arg_str})"
