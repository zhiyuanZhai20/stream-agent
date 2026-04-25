"""Stream Agent: Revisable-by-Design LLM agent framework.

Reference: "Revisable by Design: A Theory of Streaming LLM Agent Execution" (NeurIPS 2026).
"""
from stream_agent.events import Event, ActEvent, ThkEvent, ObsEvent, InjEvent, EventKind
from stream_agent.state import State, EpistemicState, WorldState
from stream_agent.tools import Tool, ReversibilityClass, ToolRegistry

__all__ = [
    "Event", "ActEvent", "ThkEvent", "ObsEvent", "InjEvent", "EventKind",
    "State", "EpistemicState", "WorldState",
    "Tool", "ReversibilityClass", "ToolRegistry",
]
