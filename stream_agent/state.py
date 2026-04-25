"""State pair (E_t, W_t) (Definition 2).

- Epistemic state E: agent context, beliefs, accumulated info. Always rollbackable.
- World state W: external environment changes. Partially rollbackable by class.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stream_agent.events import Event


@dataclass
class EpistemicState:
    """Agent context. Implemented as an ordered trace prefix plus a spec."""
    trace: list[Event] = field(default_factory=list)
    spec: str = ""

    def snapshot(self) -> "EpistemicState":
        return EpistemicState(trace=list(self.trace), spec=self.spec)

    def truncate(self, k: int) -> "EpistemicState":
        """Truncate context to step k (keep events[0:k])."""
        return EpistemicState(trace=list(self.trace[:k]), spec=self.spec)

    def append(self, ev: Event) -> None:
        self.trace.append(ev)


@dataclass
class WorldState:
    """External environment state, a dict of named keys the tools read/write."""
    data: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> "WorldState":
        import copy
        return WorldState(data=copy.deepcopy(self.data))

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def delete(self, key: str) -> None:
        self.data.pop(key, None)


@dataclass
class State:
    epistemic: EpistemicState = field(default_factory=EpistemicState)
    world: WorldState = field(default_factory=WorldState)
