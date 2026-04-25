"""Tools with reversibility annotations (Definition 3).

Each tool belongs to a class:
  I (Idempotent): does not modify W. exec(a) o exec(a) == exec(a).
  R (Reversible): has exact inverse a^-1 s.t. exec(a^-1) o exec(a) == id.
  K (Compensable): no exact inverse; has comp(a) leaving W acceptable.
  X (Irreversible): no compensation, or cost prohibitive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from stream_agent.state import WorldState


class ReversibilityClass(str, Enum):
    I = "I"  # Idempotent
    R = "R"  # Reversible
    K = "K"  # Compensable
    X = "X"  # Irreversible


@dataclass
class Tool:
    name: str
    description: str
    reversibility: ReversibilityClass
    # exec: (world, args) -> observation (free-form)
    exec_fn: Callable[[WorldState, dict[str, Any]], Any]
    # inverse for R-class: (world, args, exec_result) -> None
    inverse_fn: Optional[Callable[[WorldState, dict[str, Any], Any], None]] = None
    # compensation for K-class: (world, args, exec_result) -> None (and may produce its own effect)
    compensate_fn: Optional[Callable[[WorldState, dict[str, Any], Any], Any]] = None
    # declared argument schema (name -> type hint string) — used for prompting only
    arg_schema: dict[str, str] = field(default_factory=dict)

    def __call__(self, world: WorldState, args: dict[str, Any]) -> Any:
        return self.exec_fn(world, args)

    def invert(self, world: WorldState, args: dict[str, Any], result: Any) -> None:
        if self.reversibility == ReversibilityClass.R:
            assert self.inverse_fn is not None, f"R-class tool {self.name} missing inverse"
            self.inverse_fn(world, args, result)
        elif self.reversibility in (ReversibilityClass.I,):
            return
        else:
            raise ValueError(f"Tool {self.name} class {self.reversibility} cannot be inverted directly")

    def compensate(self, world: WorldState, args: dict[str, Any], result: Any) -> Any:
        if self.reversibility == ReversibilityClass.K:
            assert self.compensate_fn is not None, f"K-class tool {self.name} missing compensate"
            return self.compensate_fn(world, args, result)
        raise ValueError(f"Tool {self.name} class {self.reversibility} has no compensation")


class ToolRegistry:
    def __init__(self, tools: Optional[list[Tool]] = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def list(self) -> list[Tool]:
        return list(self._tools.values())

    def reversibility_ratio(self) -> float:
        """rho(T) = |{a: class(a) in {I,R}}| / |A_T|  (Definition 4)."""
        if not self._tools:
            return 1.0
        good = sum(
            1 for t in self._tools.values()
            if t.reversibility in (ReversibilityClass.I, ReversibilityClass.R)
        )
        return good / len(self._tools)

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            args = ", ".join(f"{k}:{v}" for k, v in t.arg_schema.items()) or ""
            lines.append(f"- {t.name}({args}) [{t.reversibility.value}]: {t.description}")
        return "\n".join(lines)

    def openai_tool_schemas(self) -> list[dict]:
        """Return OpenAI function-calling schemas for every registered tool.

        The reversibility class is included in the description so the LLM
        can reason about the consequences of each tool call (the paper's
        stream paradigm emphasises reversibility as first-class)."""
        type_map = {
            "str": "string", "string": "string",
            "int": "integer", "integer": "integer",
            "float": "number", "number": "number",
            "bool": "boolean", "boolean": "boolean",
            "list": "array", "array": "array",
            "dict": "object", "object": "object",
            "any": "string",
        }
        schemas: list[dict] = []
        for t in self._tools.values():
            props: dict[str, dict] = {}
            for arg_name, arg_type in t.arg_schema.items():
                props[arg_name] = {
                    "type": type_map.get(str(arg_type).lower(), "string"),
                    "description": f"argument {arg_name}",
                }
            schemas.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": (
                        f"[reversibility={t.reversibility.value}] "
                        f"{t.description}"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props.keys()),
                    },
                },
            })
        return schemas
