"""LLM backends for the stream agent.

Two backends are provided:

1. MockLLM  -- deterministic scripted planner for offline ablations.
2. OpenAICompatLLM -- real LLM with OpenAI-style function calling. Works with
   any OpenAI-compatible API (OpenAI, DeepSeek, Qwen-compat, etc.). Used
   for the main experiments so the reported tokens / quality reflect real
   LLM behaviour.

Both backends implement the same three primitives used by the runtime:
  * plan_step      -- pick the next tool call given trace + spec + tools.
  * check_compatible -- "Under spec S, should action a still have been
    executed?" answered as a yes/no.
  * score_output   -- rate 1-5 whether the final output satisfies the spec.

The plan_step return type (`PlanDecision`) carries an optional
`tokens_used` field so the runner can accumulate real API token usage.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol


# ---------------------------------------------------------------------------
# Types


@dataclass
class PlanDecision:
    kind: str  # "call" | "finish"
    tool_name: Optional[str] = None
    args: dict[str, Any] | None = None
    thought: str = ""
    final_answer: Optional[str] = None
    tokens_used: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def plan_step(self, spec: str, tool_descriptions: str,
                  trace_repr: str, world_repr: str,
                  tool_schemas: list[dict] | None = None) -> PlanDecision: ...
    def check_compatible(self, spec: str, action_repr: str) -> tuple[bool, int]: ...
    # score_output is implemented by the judge, not the agent LLM itself.


# ---------------------------------------------------------------------------
# Scripted plan for MockLLM


@dataclass
class ScriptedPlan:
    steps: list[dict[str, Any]]

    def step_at(self, i: int) -> dict[str, Any] | None:
        if i < 0 or i >= len(self.steps):
            return None
        return self.steps[i]


# ---------------------------------------------------------------------------
# Mock LLM (deterministic)


class MockLLM:
    """Walks a scripted plan; deterministic given (seed, scenario).
    Useful for large ablations where real LLM cost would be prohibitive."""

    def __init__(
        self,
        plan_for: Callable[[str], ScriptedPlan],
        compat_fn: Optional[Callable[[str, dict], bool]] = None,
        seed: int = 0,
        compat_noise: float = 0.0,
        plan_jitter: float = 0.0,
    ) -> None:
        self.plan_for = plan_for
        self.compat_fn = compat_fn
        self.rng = random.Random(seed)
        self.compat_noise = float(compat_noise)
        self.plan_jitter = float(plan_jitter)
        self._cached_plan: Optional[ScriptedPlan] = None
        self._cached_for_spec: Optional[str] = None

    def plan_step(self, spec: str, tool_descriptions: str,
                  trace_repr: str, world_repr: str,
                  tool_schemas: list[dict] | None = None) -> PlanDecision:
        if spec != self._cached_for_spec:
            plan = self.plan_for(spec)
            if self.plan_jitter > 0:
                plan = ScriptedPlan(steps=self._jitter_plan(plan.steps))
            self._cached_plan = plan
            self._cached_for_spec = spec
        assert self._cached_plan is not None
        n_acts = sum(1 for ln in trace_repr.splitlines() if ln.startswith("[act"))
        step = self._cached_plan.step_at(n_acts)
        if step is None or "finish" in step:
            return PlanDecision(
                kind="finish",
                thought=f"plan exhausted at step {n_acts}",
                final_answer=(step or {}).get("finish", f"done after {n_acts} acts"),
            )
        return PlanDecision(
            kind="call",
            tool_name=step["tool"],
            args=dict(step.get("args", {})),
            thought=step.get("thought", f"execute step {n_acts}: {step['tool']}"),
        )

    def check_compatible(self, spec: str, action_repr: str) -> tuple[bool, int]:
        if self.compat_fn is None:
            truth = True
        else:
            parsed = _parse_action_repr(action_repr)
            truth = self.compat_fn(spec, parsed)
        if self.compat_noise > 0 and self.rng.random() < self.compat_noise:
            return (not truth), 0
        return truth, 0

    def _jitter_plan(self, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = list(steps)
        i = 0
        while i < len(out) - 1:
            a, b = out[i], out[i + 1]
            if "tool" not in a or "tool" not in b:
                i += 1
                continue
            if self.rng.random() < self.plan_jitter:
                out[i], out[i + 1] = b, a
                i += 2
            else:
                i += 1
        return out


# ---------------------------------------------------------------------------
# Real LLM with function calling (OpenAI-compatible)


class OpenAICompatLLM:
    """OpenAI-compatible chat + function-calling backend. Works with
    OpenAI, DeepSeek, Qwen-compat, etc.  Tokens are accumulated from the
    API's `usage` field; the runner aggregates these as the true token
    cost (no proxy)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_retries: int = 3,
        request_timeout: float = 60.0,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "openai package not installed. Run `pip install openai` or use MockLLM."
            ) from e
        self.client = OpenAI(
            api_key=api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", ""),
            base_url=base_url if base_url is not None else (os.environ.get("OPENAI_BASE_URL") or None),
            timeout=request_timeout,
        )
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        # Totals accumulated across all calls through this instance.
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0

    # ------------------------------------------------------------------
    def _chat_with_tools(
        self,
        system: str,
        user: str,
        tools: list[dict] | None,
    ) -> tuple[Any, int, int]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "temperature": self.temperature,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                resp = self.client.chat.completions.create(**kwargs)
                usage = resp.usage
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                self.total_input_tokens += in_tok
                self.total_output_tokens += out_tok
                self.total_calls += 1
                return resp, in_tok, out_tok
            except Exception as e:  # pragma: no cover
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    # ------------------------------------------------------------------
    def plan_step(
        self,
        spec: str,
        tool_descriptions: str,
        trace_repr: str,
        world_repr: str,
        tool_schemas: list[dict] | None = None,
    ) -> PlanDecision:
        system = (
            "You are an efficient ReAct-style tool-using agent. At each step, "
            "decide what to do next given the specification, the trace so "
            "far, and the current world state.\n\n"
            "STRICT RULES:\n"
            "1. Call EXACTLY ONE tool per turn, OR call `finish` if the task "
            "   is complete.\n"
            "2. Do NOT repeat a tool call that already appears in the trace "
            "   with similar arguments. If you've already searched venues "
            "   once, do not search again -- use the result you already have.\n"
            "3. Make forward progress: after gathering enough info (typically "
            "   one search + one comparison), move to the next phase (drafts, "
            "   then commits).\n"
            "4. Reversibility matters: I/R tools are safe; K/X tools have "
            "   durable side effects -- only call them once you are sure.\n"
            "5. When the plan is done, call `finish` with a concise narrative "
            "   of what was accomplished.\n"
        )
        user = (
            f"SPECIFICATION (includes any user revisions marked with +/!/~):\n{spec}\n\n"
            f"AVAILABLE TOOLS (each annotated with its reversibility class "
            f"I=idempotent, R=reversible, K=compensable, X=irreversible):\n"
            f"{tool_descriptions}\n\n"
            f"TRACE SO FAR (most-recent last):\n{trace_repr or '(empty)'}\n\n"
            f"WORLD STATE:\n{world_repr or '(empty)'}"
        )

        tools = list(tool_schemas or [])
        # Always register the `finish` function so the agent has a clean
        # way to end the task.
        tools.append({
            "type": "function",
            "function": {
                "name": "finish",
                "description": (
                    "Signal that the task is complete. Provide a narrative "
                    "final_answer describing what was accomplished with "
                    "respect to the specification."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "final_answer": {
                            "type": "string",
                            "description": "Natural-language summary of what the agent achieved.",
                        },
                    },
                    "required": ["final_answer"],
                },
            },
        })

        resp, in_tok, out_tok = self._chat_with_tools(system, user, tools)
        msg = resp.choices[0].message
        thought = (msg.content or "").strip()

        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            # Model returned plain text with no tool call -> treat as finish.
            return PlanDecision(
                kind="finish",
                thought=thought,
                final_answer=thought or "done",
                tokens_used=in_tok + out_tok,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        call = tool_calls[0]
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}

        if name == "finish":
            return PlanDecision(
                kind="finish",
                thought=thought,
                final_answer=str(args.get("final_answer", "")) or thought,
                tokens_used=in_tok + out_tok,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        return PlanDecision(
            kind="call",
            tool_name=name,
            args=args,
            thought=thought,
            tokens_used=in_tok + out_tok,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    # ------------------------------------------------------------------
    def check_compatible(self, spec: str, action_repr: str) -> tuple[bool, int]:
        """Ask the LLM whether an already-executed action is still valid
        under the (revised) specification.  Returns (bool, tokens_used)."""
        system, user = _strict_compat_prompt(spec, action_repr)
        resp, in_tok, out_tok = self._chat_with_tools(system, user, tools=None)
        raw = (resp.choices[0].message.content or "").strip()
        data = _safe_json(raw)
        # Default to FALSE on parse failure -- safer (trigger rollback).
        return bool(data.get("compatible", False)), in_tok + out_tok


# ---------------------------------------------------------------------------
# Anthropic LLM with tool use
# ---------------------------------------------------------------------------


class AnthropicLLM:
    """Claude-compatible backend with tool use. Uses the `anthropic` SDK
    (install with `pip install anthropic`). Environment variables:
      ANTHROPIC_API_KEY -- the API key.
      ANTHROPIC_BASE_URL (optional) -- override the API endpoint.

    Tracks real token usage from the API's `usage` field."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_retries: int = 6,
        timeout: float = 60.0,
    ) -> None:
        try:
            from anthropic import Anthropic  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "anthropic package not installed. Run `pip install anthropic`."
            ) from e
        self.client = Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            base_url=os.environ.get("ANTHROPIC_BASE_URL") or None,
            timeout=timeout,
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        # Exponential backoff base for rate limits.
        self._backoff_base = 4.0

    # ------------------------------------------------------------------
    @staticmethod
    def _to_anthropic_tools(openai_tools: list[dict] | None) -> list[dict]:
        """Convert OpenAI-style function-calling tool schemas to Anthropic
        tool-use schemas."""
        if not openai_tools:
            return []
        out = []
        for t in openai_tools:
            fn = t.get("function", {}) if t.get("type") == "function" else t
            out.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        return out

    # ------------------------------------------------------------------
    def _messages(self, system: str, user: str, tools: list[dict] | None) -> tuple[Any, int, int]:
        last_err: Exception | None = None
        ant_tools = self._to_anthropic_tools(tools) if tools else None
        for attempt in range(self.max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                }
                if ant_tools:
                    kwargs["tools"] = ant_tools
                resp = self.client.messages.create(**kwargs)
                usage = resp.usage
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                self.total_input_tokens += in_tok
                self.total_output_tokens += out_tok
                self.total_calls += 1
                return resp, in_tok, out_tok
            except Exception as e:  # pragma: no cover
                last_err = e
                # Exponential backoff: 4, 8, 16, 32, 64 seconds
                wait = self._backoff_base * (2 ** attempt)
                time.sleep(min(wait, 60))
        raise RuntimeError(f"Anthropic call failed after retries: {last_err}")

    # ------------------------------------------------------------------
    def plan_step(
        self,
        spec: str,
        tool_descriptions: str,
        trace_repr: str,
        world_repr: str,
        tool_schemas: list[dict] | None = None,
    ) -> PlanDecision:
        system = (
            "You are a ReAct-style tool-using agent. At each step, decide "
            "what to do next given the specification, the trace so far, and "
            "the current world state. You MUST either call exactly one tool "
            "via tool-use OR call the `finish` tool with your final answer. "
            "Do not call more than one tool per turn. Do not repeat tool "
            "calls already in the trace unless the spec has changed in a way "
            "that requires re-doing them."
        )
        user = (
            f"SPECIFICATION (includes any user revisions marked with +/!/~):\n{spec}\n\n"
            f"AVAILABLE TOOLS (annotated with reversibility class I/R/K/X):\n"
            f"{tool_descriptions}\n\n"
            f"TRACE SO FAR (most-recent last):\n{trace_repr or '(empty)'}\n\n"
            f"WORLD STATE:\n{world_repr or '(empty)'}"
        )

        tools = list(tool_schemas or [])
        tools.append({
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Signal the task is complete. Provide a narrative final_answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "final_answer": {"type": "string", "description": "Summary of accomplishment."},
                    },
                    "required": ["final_answer"],
                },
            },
        })

        resp, in_tok, out_tok = self._messages(system, user, tools)

        thought_parts = []
        tool_use = None
        for block in resp.content:
            if block.type == "text":
                thought_parts.append(block.text)
            elif block.type == "tool_use":
                tool_use = block
                break  # one tool per turn
        thought = " ".join(thought_parts).strip()

        if tool_use is None:
            # No tool call -> treat as finish.
            return PlanDecision(
                kind="finish",
                thought=thought,
                final_answer=thought or "done",
                tokens_used=in_tok + out_tok,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        name = tool_use.name
        args = dict(tool_use.input or {})
        if name == "finish":
            return PlanDecision(
                kind="finish",
                thought=thought,
                final_answer=str(args.get("final_answer", "")) or thought,
                tokens_used=in_tok + out_tok,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        return PlanDecision(
            kind="call",
            tool_name=name,
            args=args,
            thought=thought,
            tokens_used=in_tok + out_tok,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    # ------------------------------------------------------------------
    def check_compatible(self, spec: str, action_repr: str) -> tuple[bool, int]:
        system, user = _strict_compat_prompt(spec, action_repr)
        resp, in_tok, out_tok = self._messages(system, user, tools=None)
        raw = ""
        for b in resp.content:
            if b.type == "text":
                raw += b.text
        data = _safe_json(raw)
        return bool(data.get("compatible", False)), in_tok + out_tok


# ---------------------------------------------------------------------------
# Shared strict prompt for compatibility judgment


def _strict_compat_prompt(spec: str, action_repr: str) -> tuple[str, str]:
    system = (
        "You are a strict compatibility judge for an LLM agent that has just "
        "received an in-flight user revision. Given the UPDATED specification "
        "(revision lines are prefixed with +/!/~) and one ALREADY-EXECUTED "
        "action, decide whether that action is still valid under the revised "
        "spec, or whether it CONFLICTS with it and should be rolled back and "
        "compensated.\n\n"
        "Reply FALSE (incompatible) whenever ANY of these hold:\n"
        "1. The action's arguments still reference the OLD value that the "
        "   spec has revised. Examples: proposal body says 'style=indoor' "
        "   but spec says 'change to outdoor BBQ'; email body says "
        "   'destination=PEK' but spec says 'change to Xi'an'; draft title "
        "   says 'Method A' but spec says 'switch to Method B'.\n"
        "2. The action committed a booking/payment/publication whose target "
        "   is no longer the revised target. Example: booked GrandHall (Beijing) "
        "   but spec changed city to Shanghai; paid 8000 CNY but spec says "
        "   budget must not exceed 5000.\n"
        "3. The action's audience is incomplete under an additive revision. "
        "   Example: spec says 'also invite marketing' but the already-sent "
        "   invitation's to/body does NOT mention marketing.\n"
        "4. A restrictive revision tightened a constraint (budget cap, "
        "   internal-only distribution, etc.) and the action violates it.\n"
        "5. A substitutive revision replaced a clause and the action still "
        "   carries the replaced clause.\n\n"
        "Reply TRUE only when the action is clearly still correct under the "
        "revised spec (most I-class reads/searches, R-class draft writes).\n"
        "When in doubt (e.g., you cannot clearly verify consistency), reply "
        "FALSE -- rollback is safer than leaving world state inconsistent.\n\n"
        'Return STRICT JSON ONLY: {"compatible": true|false, "reason": "<=20 words"}'
    )
    user = (
        f"UPDATED SPECIFICATION (may contain +/!/~ revision lines):\n{spec}\n\n"
        f"ALREADY-EXECUTED ACTION (tool and its concrete arguments):\n{action_repr}\n\n"
        "Is this action still compatible with the updated spec?"
    )
    return system, user


# ---------------------------------------------------------------------------
# Utils


def _parse_action_repr(s: str) -> dict[str, Any]:
    m = re.match(r"\s*([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)\s*$", s)
    if not m:
        return {"name": s, "args": {}}
    name = m.group(1)
    body = m.group(2)
    args: dict[str, Any] = {}
    if body.strip():
        for part in _split_top_level_commas(body):
            if "=" in part:
                k, v = part.split("=", 1)
                args[k.strip()] = v.strip()
    return {"name": name, "args": args}


def _split_top_level_commas(s: str) -> list[str]:
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _safe_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    first = raw.find("{")
    last = raw.rfind("}")
    if first == -1 or last == -1 or last < first:
        return {}
    try:
        return json.loads(raw[first : last + 1])
    except json.JSONDecodeError:
        return {}
