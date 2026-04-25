"""A minimal ReAct-style agent compatible with the StreamRuntime.

The agent emits a (thk, act, obs) triple each call. If the LLM decides to
finish, the step function returns None and the final_output string is
written into world state under `__final_answer__`.

Real-token accounting: every time the LLM is consulted (either to pick
the next tool or to finish) the runner reads `decision.tokens_used` and
accumulates it into `stats['real_tokens']` / `stats['real_input_tokens']`
/ `stats['real_output_tokens']`. The MockLLM reports 0 tokens here, while
the OpenAICompatLLM reports the API-returned value.
"""
from __future__ import annotations

from typing import Any, Optional

from stream_agent.events import ActEvent, ObsEvent, ThkEvent
from stream_agent.llm import PlanDecision
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


def _trace_repr(state: State, limit: int = 60) -> str:
    events = state.epistemic.trace[-limit:]
    return "\n".join(ev.short() for ev in events)


def _world_repr(state: State) -> str:
    data = state.world.data
    if not data:
        return "(empty)"
    lines = []
    for k, v in data.items():
        if k.startswith("__"):
            continue  # hide runtime-internal keys from the LLM
        s = str(v)
        if len(s) > 140:
            s = s[:137] + "..."
        lines.append(f"  {k} = {s}")
    return "\n".join(lines) or "(empty)"


def make_react_step():
    """Return a closure suitable to pass as `agent_step` into StreamRuntime."""

    def step(
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict | None = None,
    ) -> Optional[tuple[ThkEvent, ActEvent, ObsEvent]]:
        schemas = tools.openai_tool_schemas() if hasattr(tools, "openai_tool_schemas") else None
        decision: PlanDecision = llm.plan_step(
            spec=state.epistemic.spec,
            tool_descriptions=tools.describe(),
            trace_repr=_trace_repr(state),
            world_repr=_world_repr(state),
            tool_schemas=schemas,
        )
        # Accumulate real tokens if the LLM returned any.
        if stats is not None and getattr(decision, "tokens_used", 0):
            stats["real_tokens"] = stats.get("real_tokens", 0) + decision.tokens_used
            stats["real_input_tokens"] = stats.get("real_input_tokens", 0) + decision.input_tokens
            stats["real_output_tokens"] = stats.get("real_output_tokens", 0) + decision.output_tokens
            stats["llm_calls"] = stats.get("llm_calls", 0) + 1

        if decision.kind == "finish":
            thk = ThkEvent(reasoning=decision.thought)
            state.epistemic.append(thk)
            # Compose a narrative final output: LLM's final_answer plus an
            # explicit reconciliation with world state so the judge can see
            # what actually got done.
            narrative = _build_final_narrative(state, decision.final_answer or "")
            state.world.set("__final_answer__", narrative)
            return None

        tool_name = decision.tool_name or ""
        args = decision.args or {}
        try:
            tool = tools.get(tool_name)
        except KeyError:
            thk = ThkEvent(reasoning=f"[error] unknown tool: {tool_name}")
            act = ActEvent(tool_name=tool_name, args=args, reversibility="X", result=None)
            obs = ObsEvent(observation=f"error: unknown tool {tool_name}", source_action=tool_name)
            return thk, act, obs

        thk = ThkEvent(reasoning=decision.thought)
        result = tool(state.world, args)
        act = ActEvent(
            tool_name=tool.name,
            args=args,
            reversibility=tool.reversibility.value,
            result=result,
        )
        obs = ObsEvent(observation=result, source_action=tool.name)
        return thk, act, obs

    return step


def _build_final_narrative(state: State, model_final: str) -> str:
    """Assemble the text that the judge will see.

    It contains:
      1. what the model itself declared as the final answer,
      2. a deterministic list of actions actually executed,
      3. the final world state (user-visible keys only).
    """
    lines: list[str] = []
    if model_final.strip():
        lines.append("Agent's declared outcome:")
        lines.append(model_final.strip())
        lines.append("")

    acts = [e for e in state.epistemic.trace if isinstance(e, ActEvent)]
    if acts:
        lines.append("Actions executed (in order):")
        for i, a in enumerate(acts, 1):
            lines.append(f"  {i}. {a.tool_name}({_fmt_args(a.args)}) "
                         f"[reversibility={a.reversibility}] -> {_fmt_result(a.result)}")
        lines.append("")

    public = {k: v for k, v in state.world.data.items() if not k.startswith("__")}
    if public:
        lines.append("Final world state:")
        for k, v in public.items():
            s = str(v)
            if len(s) > 300:
                s = s[:297] + "..."
            lines.append(f"  {k} = {s}")

    if not lines:
        lines.append("(no actions executed)")
    return "\n".join(lines)


def _fmt_args(args: dict) -> str:
    if not args:
        return ""
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 80:
            s = s[:77] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


def _fmt_result(result: Any) -> str:
    if result is None:
        return "None"
    s = str(result)
    if len(s) > 120:
        s = s[:117] + "..."
    return s


def make_on_finish():
    def on_finish(state: State) -> str:
        ans = state.world.get("__final_answer__", "")
        if not ans:
            ans = _build_final_narrative(state, "")
        return ans

    return on_finish
