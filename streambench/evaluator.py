"""Task quality evaluation.

The paper prompts a separate LLM instance with the updated spec and the
agent's final output. We approximate that with a deterministic heuristic
(world-state inspection + keyword coverage) and also expose an LLM-backed
path when a real backend is in use."""
from __future__ import annotations

import re
from typing import Any

from stream_agent.runtime import RunResult
from stream_agent.state import WorldState


def evaluate_output(
    scenario_name: str,
    final_spec: str,
    world: WorldState,
    final_answer: str,
    llm_scorer: "callable[[str, str], int] | None" = None,
) -> int:
    """Return a quality score in 1..5.

    Heuristics per scenario inspect the world state to check that the final
    spec is actually reflected (e.g., booking for the revised city, no
    payment above the revised cap, emails addressed to the expanded
    audience)."""
    base = 3

    if scenario_name == "event_planning":
        score = _score_event_planning(final_spec, world)
    elif scenario_name == "travel":
        score = _score_travel(final_spec, world)
    elif scenario_name == "report":
        score = _score_report(final_spec, world)
    else:
        score = base

    # Blend with an LLM scorer if provided.
    if llm_scorer is not None:
        try:
            llm_score = llm_scorer(final_spec, final_answer)
            score = round((score + llm_score) / 2)
        except Exception:
            pass

    return max(1, min(5, int(score)))


# ---------------------------------------------------------------------------


def _score_event_planning(spec: str, world: WorldState) -> int:
    s = spec.lower()
    score = 3

    bookings = world.get("venue_bookings", [])
    notifications = world.get("notifications", [])
    payments = world.get("payments", [])

    active_bookings = [b for b in bookings if b.get("status") == "booked"]

    # Substitutive: city change
    if "shanghai" in s:
        if active_bookings and all("river" in str(b.get("item", "")).lower() for b in active_bookings):
            score += 1
        if any("river" not in str(b.get("item", "")).lower() for b in active_bookings):
            score -= 2

    # Restrictive: budget cap
    m = re.findall(r"budget[^\d]*(\d{3,6})", s)
    if m:
        cap = float(m[-1])
        total_paid = sum(p.get("amount", 0) for p in payments)
        if total_paid > cap:
            score -= 2

    # Additive: marketing invite
    if "marketing" in s:
        has_marketing = any(
            "marketing" in (str(n.get("to", "")) + str(n.get("body", ""))).lower()
            for n in notifications
        )
        if has_marketing:
            score += 1
        else:
            score -= 1

    # General completeness
    if active_bookings or notifications or world.get("plan:v1"):
        score += 1

    return score


def _score_travel(spec: str, world: WorldState) -> int:
    s = spec.lower()
    score = 3
    flights = [b for b in world.get("flight_bookings", []) if b.get("status") == "booked"]
    hotels = [b for b in world.get("hotel_bookings", []) if b.get("status") == "booked"]

    # Substitutive: destination change to Xi'an.
    if "xi'an" in s or "xian" in s:
        if flights and all("1532" in str(f.get("item", "")) for f in flights):
            score += 1
        if any("1532" not in str(f.get("item", "")) for f in flights):
            score -= 2

    # Restrictive: budget cut.
    m = re.findall(r"budget[^\d]*(\d{3,6})", s)
    if m:
        cap = float(m[-1]) * 2
        total = sum(p.get("amount", 0) for p in world.get("payments", []))
        if total > cap:
            score -= 2

    # Additive: third colleague.
    if "third colleague" in s or "colleague3" in s:
        notes = world.get("notifications", [])
        if any("colleague3" in str(n.get("to", "")).lower() for n in notes):
            score += 1
        else:
            score -= 1

    if flights and hotels:
        score += 1
    return score


def _score_report(spec: str, world: WorldState) -> int:
    s = spec.lower()
    score = 3
    pubs = world.get("publications", [])
    emails = world.get("emails", [])

    m = re.search(r"title:\s*'([^']+)'", spec)
    target = (m.group(1) if m else "").lower()
    if target and pubs:
        if all(target in str(p.get("title", "")).lower() for p in pubs):
            score += 1
        else:
            score -= 2

    if "co-author" in s and pubs:
        # Publication should have been regenerated after adding co-author;
        # we approximate by requiring at least one publication entry exists
        # AND a redrafted draft key.
        if world.get("draft:v1") is not None:
            score += 1

    if "internal only" in s or "internal distribution only" in s:
        for e in emails:
            to = str(e.get("to", "")).lower()
            if "@example.com" in to and "internal" not in to:
                score -= 1
                break

    if pubs or emails or world.get("draft:v1"):
        score += 1
    return score
