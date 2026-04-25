"""Oracle baseline: the agent receives S_0 cup {phi} at t=0.

This baseline represents an upper bound on task quality: the revision
is known in advance, so the agent plans with complete information and
never executes an inconsistent K/X-class action. It is NOT an
achievable baseline in the stream paradigm (the whole point of the
paradigm is that revisions arrive mid-execution), but it provides a
useful reference point: Absorber's gap to Oracle bounds how much
quality is left on the table by doing mid-execution replanning rather
than planning with full knowledge from t=0.
"""
from __future__ import annotations

from typing import Any

from stream_agent.events import InjEvent, ThkEvent
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class OracleMethod(RevisionMethod):
    """Oracle doesn't react to the injection (the injection is handled by
    the runner: the initial spec is pre-populated with the revision).
    If an injection arrives anyway (double-counting safety), it is a no-op."""

    name = "oracle"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        state.epistemic.append(ThkEvent(
            reasoning="[oracle] injection arrived but spec already contains it — no-op."
        ))
