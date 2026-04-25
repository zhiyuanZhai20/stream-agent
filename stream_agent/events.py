"""Agent execution stream events (Definition 1).

A stream sigma = (e1, ..., en) is a typed event sequence. Four kinds:
  - act: agent executed action a at time t, affecting world state W.
  - thk: agent emitted reasoning r at time t, affecting epistemic state E only.
  - obs: environment returned observation o at time t.
  - inj: user injected revision phi at time t (exogenous).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    ACT = "act"
    THK = "thk"
    OBS = "obs"
    INJ = "inj"


@dataclass
class Event:
    # Subclasses set `kind` in __post_init__; the default is a placeholder.
    kind: EventKind = EventKind.THK
    t: float = field(default_factory=time.time)

    def short(self) -> str:
        return f"[{self.kind.value}@{self.t:.3f}]"


@dataclass
class ActEvent(Event):
    tool_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    reversibility: str = "X"
    result: Any = None

    def __post_init__(self) -> None:
        self.kind = EventKind.ACT

    def short(self) -> str:
        return f"[act/{self.reversibility}] {self.tool_name}({self.args})"


@dataclass
class ThkEvent(Event):
    reasoning: str = ""

    def __post_init__(self) -> None:
        self.kind = EventKind.THK

    def short(self) -> str:
        r = self.reasoning.replace("\n", " ")
        return f"[thk] {r[:120]}"


@dataclass
class ObsEvent(Event):
    observation: Any = None
    source_action: str = ""

    def __post_init__(self) -> None:
        self.kind = EventKind.OBS

    def short(self) -> str:
        return f"[obs<-{self.source_action}] {str(self.observation)[:120]}"


@dataclass
class InjEvent(Event):
    revision: str = ""
    revision_type: str = "additive"  # additive | restrictive | substitutive

    def __post_init__(self) -> None:
        self.kind = EventKind.INJ

    def short(self) -> str:
        return f"[inj/{self.revision_type}] {self.revision}"


def is_act(e: Event) -> bool:
    return e.kind == EventKind.ACT
