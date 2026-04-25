"""Baseline: Ignore. Pretend the injection never arrived."""
from __future__ import annotations

from typing import Any

from stream_agent.events import InjEvent, ThkEvent
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class IgnoreMethod(RevisionMethod):
    name = "ignore"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        state.epistemic.append(ThkEvent(
            reasoning=f"[ignore] discarded user injection: {inj.revision}"
        ))
