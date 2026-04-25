"""Baseline: Naive absorber.

Appends phi to the current specification and continues execution from the
current step without rolling back or compensating any prior actions."""
from __future__ import annotations

from typing import Any

from stream_agent.events import InjEvent, ThkEvent
from stream_agent.methods.absorber import RevisionAbsorber
from stream_agent.runtime import RevisionMethod
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


class NaiveAbsorber(RevisionMethod):
    name = "naive"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        new_spec = RevisionAbsorber._apply_revision(state.epistemic.spec, inj)
        state.epistemic.spec = new_spec
        state.epistemic.append(ThkEvent(
            reasoning="[naive] absorbed revision; no rollback or compensation."
        ))
