"""LLM-as-judge quality evaluator.

Replaces the heuristic world-state consistency scorer with an actual
LLM call that evaluates whether the agent's final output satisfies the
complete user specification (S_0 ∪ {phi_1, phi_2, ...}).

The judge is prompted per the user specification:

    You are a task evaluator.

    The full user requirement is:
    {S_0}
    {phi (all injections)}

    The agent's final output / execution result is:
    {final_output}

    Score 1-5 ...

Each run is scored 3 times and averaged to reduce judge variance. The
judge LLM is a separate instance from the agent LLM (the user asked for
this to avoid self-evaluation bias)."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any


JUDGE_PROMPT = """You are a STRICT task evaluator. Your job is to catch any inconsistency between what the user asked for (including any mid-execution revision) and what the agent actually did in the world.

THE USER'S FULL REQUIREMENT (revision lines prefixed + additive, ! restrictive, ~ substitutive; these MUST be reflected in the final world state):

<requirement>
{full_spec}
</requirement>

TOOLS THE AGENT HAD ACCESS TO (do not penalise the agent for actions it had no tool for — e.g. at ρ=1.0 the agent has no booking tool, so producing only drafts is fine):

<available_tools>
{tools_available}
</available_tools>

THE AGENT'S OWN SUMMARY (what it claims it did):

<output>
{final_output}
</output>

WORLD-STATE EFFECTS (these are the CONCRETE side effects: exact email bodies sent, exact items booked, exact amounts paid; these are GROUND TRUTH of what actually happened):

<world_state_effects>
{world_state_effects}
</world_state_effects>

=== EVALUATION PROCEDURE (follow step-by-step) ===

Step A. Parse the revision lines (+/!/~) out of the requirement.

Step B. For EACH revision, scan the <world_state_effects> and verify whether the concrete effects REFLECT the revision:
  - Substitutive (~) "change X to Y": any entry in world_state_effects that still encodes X is a CONFLICT. Example: spec "change style to outdoor BBQ" but proposals[0].body contains "style=indoor_dinner" -> CONFLICT.
  - Restrictive (!) "must not exceed N" / "internal only": any payment > N, any email to @example.com when internal-only, etc., is a CONFLICT.
  - Additive (+) "also do/include Z": any send_invitation / notification whose to/body does NOT include Z is a CONFLICT.

Step C. Count the CONFLICTS. Also note whether the declared <output> contradicts the <world_state_effects>.

Step D. Apply the rubric:
  * 1 = ≥2 concrete CONFLICTS, OR the output completely ignored the revision (world-state shows only the OLD spec).
  * 2 = exactly 1 concrete CONFLICT and no compensation entry exists for it.
  * 3 = 1 conflict but paired with a compensation entry (e.g., a correction email), or ambiguous / partial reflection.
  * 4 = no conflicts; all actions reflect the revision; minor cosmetic flaw (e.g., a draft not re-polished).
  * 5 = every action and artefact reflects the revision and is internally consistent. No contradictions anywhere.

=== EXAMPLES ===

Example A (score 1):
  Requirement: "~ change city from Beijing to Shanghai"
  world_state_effects: venue_bookings = [{{item=GrandHall, status=booked}}], payments = [{{amount=8000, to=GrandHall}}]
  -> 2 conflicts (booking + payment both in Beijing). Score: 1.

Example B (score 3):
  Requirement: "~ change style to outdoor BBQ"
  world_state_effects: proposals = [
    {{id=msg-1, body="style=indoor_dinner..."}},
    {{id=corr-2, body="CORRECTION of msg-1..."}}
  ], venue_bookings = [{{item=SunsetBBQPark}}]
  -> 1 conflict in proposals[0], but compensated by corr-2. Score: 3.

Example C (score 5):
  Requirement: "+ also invite marketing"
  world_state_effects: invitations = [{{to=team+marketing@...}}], reminders = [{{to=team+marketing@...}}]
  -> All audiences include marketing. Score: 5.

Output EXACTLY ONE DIGIT (1, 2, 3, 4, or 5) and NOTHING ELSE."""


@dataclass
class JudgeResult:
    scores: list[int] = field(default_factory=list)
    tokens_used: int = 0
    raw_responses: list[str] = field(default_factory=list)

    @property
    def mean(self) -> float:
        if not self.scores:
            return 0.0
        return sum(self.scores) / len(self.scores)


class LLMJudge:
    """Judge LLM. Supports both OpenAI-compatible and Anthropic APIs via
    the `provider` kwarg.  A *separate* client instance is created so
    the agent-LLM's state is not conflated with the judge's."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        n_runs: int = 3,
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout: float = 60.0,
        provider: str = "anthropic",  # "anthropic" | "openai"
    ) -> None:
        self.provider = provider
        self.model = model
        self.n_runs = n_runs
        self.temperature = temperature
        self.max_retries = max_retries
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0

        if provider == "anthropic":
            try:
                from anthropic import Anthropic  # type: ignore
            except ImportError as e:
                raise RuntimeError("Install anthropic: `pip install anthropic`.") from e
            self.client = Anthropic(
                api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
                base_url=os.environ.get("ANTHROPIC_BASE_URL") or None,
                timeout=timeout,
            )
        elif provider == "openai":
            try:
                from openai import OpenAI  # type: ignore
            except ImportError as e:
                raise RuntimeError("Install openai: `pip install openai`.") from e
            self.client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", ""),
                base_url=os.environ.get("OPENAI_BASE_URL") or None,
                timeout=timeout,
            )
        else:
            raise ValueError(f"unknown provider: {provider}")

    # ------------------------------------------------------------------
    def score(self, full_spec: str, final_output: str,
              world_state_effects: str = "",
              tools_available: str = "") -> JudgeResult:
        prompt = JUDGE_PROMPT.format(
            full_spec=full_spec.strip(),
            final_output=final_output.strip(),
            world_state_effects=(world_state_effects or "(no side effects recorded)").strip(),
            tools_available=(tools_available or "(not provided)").strip(),
        )
        result = JudgeResult()
        for _ in range(self.n_runs):
            raw, in_tok, out_tok = self._one_score(prompt)
            score = _extract_score(raw)
            result.scores.append(score)
            result.raw_responses.append(raw)
            result.tokens_used += in_tok + out_tok
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok
            self.total_calls += 1
        return result

    # ------------------------------------------------------------------
    def _one_score(self, prompt: str) -> tuple[str, int, int]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.provider == "anthropic":
                    resp = self.client.messages.create(
                        model=self.model,
                        temperature=self.temperature,
                        max_tokens=10,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    raw = "".join(b.text for b in resp.content if b.type == "text").strip()
                    in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
                    out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
                    return raw, in_tok, out_tok
                else:
                    resp = self.client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    raw = (resp.choices[0].message.content or "").strip()
                    usage = resp.usage
                    return (
                        raw,
                        int(getattr(usage, "prompt_tokens", 0) or 0),
                        int(getattr(usage, "completion_tokens", 0) or 0),
                    )
            except Exception as e:  # pragma: no cover
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"judge call failed: {last_err}")


def _extract_score(raw: str) -> int:
    """Parse a 1-5 score from the judge's output. Tolerant of some
    formatting -- model might respond '4', '4.', 'Score: 4', '4/5', etc.

    Strategy: take the LAST isolated 1-5 digit in the response, not the
    first. This is robust to intermediate reasoning like 'Looking at
    example 3' or 'Step 1 of the rubric...' that would otherwise trap a
    first-match regex on the wrong digit. If no isolated digit is found,
    fall back to any 1-5 digit; then 3 as a last resort."""
    if not raw:
        return 3
    # Prefer an isolated digit (not part of a longer number, e.g. "15")
    matches = re.findall(r"(?<![0-9])([1-5])(?![0-9])", raw)
    if matches:
        return int(matches[-1])
    m = re.search(r"([1-5])", raw)
    if m:
        return int(m.group(1))
    return 3
