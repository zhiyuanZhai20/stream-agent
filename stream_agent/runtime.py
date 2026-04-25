"""Non-blocking stream runtime (Section 6.3 of the paper).

Two asynchronous coroutines share an injection queue:
  - execution_loop: the agent's plan-act-observe cycle.
  - injection_listener: feeds user revisions into the queue.

The execution loop checks the queue after each step completion ("natural
boundary" protocol). When an injection is pending, control is handed to a
registered RevisionMethod that decides how to respond.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from stream_agent.events import ActEvent, InjEvent, ObsEvent, ThkEvent
from stream_agent.state import State
from stream_agent.tools import ToolRegistry


@dataclass
class RunResult:
    final_answer: str
    total_steps: int = 0
    pre_injection_steps: int = 0
    compensation_count: int = 0
    x_fallback_count: int = 0
    wasted_steps: int = 0
    tokens_proxy: int = 0  # kept for backward compatibility (= 3 * total_steps)
    quality: int = 0
    trace_events: list = field(default_factory=list)
    final_spec: str = ""
    rho: float = 0.0
    # Real token usage from API (0 when running under MockLLM).
    real_tokens: int = 0
    real_input_tokens: int = 0
    real_output_tokens: int = 0
    llm_calls: int = 0
    absorber_tokens: int = 0


class RevisionMethod:
    """Strategy interface: how to react to an arrived injection."""

    name: str = "base"

    def on_injection(
        self,
        inj: InjEvent,
        state: State,
        tools: ToolRegistry,
        llm: Any,
        stats: dict,
    ) -> None:
        raise NotImplementedError


AgentStepFn = Callable[
    [State, ToolRegistry, Any, dict],
    Optional[tuple[ThkEvent, ActEvent, ObsEvent]],
]


class StreamRuntime:
    """Executes an agent with non-blocking injections.

    Parameters
    ----------
    initial_spec : initial task specification (S0).
    agent_step   : callable performing one plan-act-observe iteration; returns
                   None when the agent decides to finish.
    on_finish    : called once the agent finishes, returns the final answer.
    method       : a RevisionMethod used to absorb injections.
    """

    def __init__(
        self,
        initial_spec: str,
        agent_step: AgentStepFn,
        on_finish: Callable[[State], str],
        tools: ToolRegistry,
        llm: Any,
        method: RevisionMethod,
        max_steps: int = 30,
        compat_llm: Any = None,
    ) -> None:
        self.state = State()
        self.state.epistemic.spec = initial_spec
        self.agent_step = agent_step
        self.on_finish = on_finish
        self.tools = tools
        self.llm = llm
        # Compatibility-judge LLM (used by Absorber.on_injection). Falls back
        # to the agent LLM if not supplied — preserves prior behavior.
        self.compat_llm = compat_llm if compat_llm is not None else llm
        self.method = method
        self.max_steps = max_steps
        self.stats: dict[str, Any] = {
            "compensation_count": 0,
            "x_fallback_count": 0,
            "wasted_steps": 0,
            "tokens_proxy": 0,
            "pre_injection_steps": 0,
            "total_steps": 0,
            "restart_count": 0,
            "real_tokens": 0,
            "real_input_tokens": 0,
            "real_output_tokens": 0,
            "llm_calls": 0,
            "absorber_tokens": 0,  # tokens consumed by Absorber compat checks
        }
        # Queue is created lazily inside run() so we bind to the active loop
        # (required on Python 3.9 / Windows).
        self._inj_queue: "asyncio.Queue[InjEvent] | None" = None

    # -----------------------------------------------------------------
    async def inject(self, inj: InjEvent) -> None:
        assert self._inj_queue is not None, "runtime not started"
        await self._inj_queue.put(inj)

    # -----------------------------------------------------------------
    def _drain_injections(self) -> list[InjEvent]:
        if self._inj_queue is None:
            return []
        drained: list[InjEvent] = []
        while not self._inj_queue.empty():
            try:
                drained.append(self._inj_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return drained

    # -----------------------------------------------------------------
    async def run(self, schedule: "list[tuple[int, InjEvent]] | None" = None) -> RunResult:
        """Execute the agent to completion. Optionally, `schedule` is a list
        of (fire_after_step, InjEvent) specifying deterministic injection
        timing — the schedule's event is enqueued right after the agent
        executes the Nth *act-event*. This is how StreamBench fires its
        pre-defined injections."""
        if self._inj_queue is None:
            self._inj_queue = asyncio.Queue()
        schedule = list(schedule or [])
        # The schedule can contain two trigger kinds: an int N means "fire
        # after N act events" (legacy); the string "after_first_kx" means
        # fire right after the first K/X-class action has actually been
        # executed -- this is the faithful reading of the paper's protocol.
        steps = 0
        act_count = 0
        kx_exec_count = 0
        final_answer = ""
        while steps < self.max_steps:
            # 1) Fire any scheduled injections whose trigger threshold is hit.
            remaining = []
            for trigger, inj in schedule:
                should_fire = False
                if isinstance(trigger, str) and trigger == "after_first_kx":
                    should_fire = kx_exec_count >= 1
                elif isinstance(trigger, int) and act_count >= trigger:
                    should_fire = True
                if should_fire:
                    await self.inject(inj)
                else:
                    remaining.append((trigger, inj))
            schedule = remaining

            # 2) Drain any pending injections at the natural boundary.
            for inj in self._drain_injections():
                self.state.epistemic.append(inj)
                if self.stats["pre_injection_steps"] == 0:
                    self.stats["pre_injection_steps"] = act_count
                self.method.on_injection(inj, self.state, self.tools, self.compat_llm, self.stats)

            # 3) Run one agent step.
            result = self.agent_step(self.state, self.tools, self.llm, self.stats)
            if result is None:
                final_answer = self.on_finish(self.state)
                break
            thk, act, obs = result
            self.state.epistemic.append(thk)
            self.state.epistemic.append(act)
            self.state.epistemic.append(obs)
            steps += 1
            act_count += 1
            if getattr(act, "reversibility", "") in ("K", "X"):
                kx_exec_count += 1
            self.stats["tokens_proxy"] += 3  # thk+act+obs
            self.stats["total_steps"] += 1

        else:
            final_answer = self.on_finish(self.state)

        return RunResult(
            final_answer=final_answer,
            total_steps=self.stats["total_steps"],
            pre_injection_steps=self.stats["pre_injection_steps"],
            compensation_count=self.stats["compensation_count"],
            x_fallback_count=self.stats["x_fallback_count"],
            wasted_steps=self.stats["wasted_steps"],
            tokens_proxy=self.stats["tokens_proxy"],
            trace_events=list(self.state.epistemic.trace),
            final_spec=self.state.epistemic.spec,
            rho=self.tools.reversibility_ratio(),
            real_tokens=self.stats.get("real_tokens", 0),
            real_input_tokens=self.stats.get("real_input_tokens", 0),
            real_output_tokens=self.stats.get("real_output_tokens", 0),
            llm_calls=self.stats.get("llm_calls", 0),
            absorber_tokens=self.stats.get("absorber_tokens", 0),
        )
