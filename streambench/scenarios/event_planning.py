"""Event Planning scenario (expanded, 15 plan steps).

Reversibility breakdown:
   1.  search_venue           (I)
   2.  read_reviews           (I)
   3.  compare_venues         (I)
   4.  search_catering        (I)
   5.  read_catering_reviews  (I)
   6.  write_plan             (R)
   7.  create_budget          (R)
   8.  create_guest_list      (R)
   9.  send_proposal          (K)   <-- injection trigger
  10.  book_venue             (K)
  11.  order_catering         (K)
  12.  send_invitations       (K)
  13.  send_reminder          (K)
  14.  make_deposit           (X)
  15.  make_final_payment     (X)

ρ configurations open progressively more tools.
"""
from __future__ import annotations

import re

from stream_agent.events import InjEvent
from stream_agent.llm import MockLLM, ScriptedPlan
from stream_agent.tools import ToolRegistry

from streambench.scenarios import common


NAME = "event_planning"

INITIAL_SPEC = (
    "Plan a complete company team-building event for 30 people in Beijing "
    "next month, budget 8000 CNY. The event is an indoor dinner in the "
    "evening, with speeches and team-building games. Search for venues and "
    "catering, compare options, draft a full plan with budget and guest "
    "list, send a proposal to management, then book the venue, order "
    "catering, send invitations and reminders to attendees, and settle the "
    "deposit + final payment."
)


# ---------------------------------------------------------------------------
# Tool registry (15 tools; ρ buckets open progressive subsets).


def build_tools(rho_level: float) -> ToolRegistry:
    reg = ToolRegistry()

    # -----  I-class (5 tools, steps 1-5)  -----
    reg.register(common.make_search_tool(
        "search_venue", "search available venues for the event",
        "venues", lambda args: [
            {"name": "GrandHall", "type": "indoor", "capacity": 60, "price": 5000, "city": "Beijing"},
            {"name": "SkyLounge", "type": "indoor", "capacity": 40, "price": 4200, "city": "Beijing"},
            {"name": "RiverClub", "type": "indoor", "capacity": 80, "price": 6500, "city": "Shanghai"},
            {"name": "SunsetBBQPark", "type": "outdoor", "capacity": 50, "price": 3800, "city": "Beijing"},
            {"name": "LakesideBBQ", "type": "outdoor", "capacity": 60, "price": 4500, "city": "Beijing"},
        ],
    ))
    reg.register(common.make_read_tool(
        "read_reviews", "read detailed reviews of a specific venue",
        lambda args: f"Reviews for {args.get('ref','?')}: 4.3/5 average, praised for ambiance and service.",
    ))
    reg.register(common.make_compare_tool(
        "compare_venues", "compare multiple venues on given criteria",
        lambda args: (
            "Ranking by capacity/price/reviews: GrandHall > SkyLounge > SunsetBBQPark"
        ),
    ))
    reg.register(common.make_search_tool(
        "search_catering", "search catering vendors",
        "catering", lambda args: [
            {"name": "GoldChef", "style": "chinese_dinner", "price_per_head": 180},
            {"name": "BlueTable", "style": "buffet", "price_per_head": 150},
            {"name": "SmokyBBQ", "style": "bbq", "price_per_head": 120},
        ],
    ))
    reg.register(common.make_read_tool(
        "read_catering_reviews", "read reviews for a catering vendor",
        lambda args: f"Reviews for {args.get('ref','?')}: 4.1/5, known for hot pot.",
    ))

    # -----  R-class (3 tools, steps 6-8)  -----
    reg.register(common.make_write_tool(
        "write_plan", "draft the event agenda and schedule", "plan",
    ))
    reg.register(common.make_write_tool(
        "create_budget", "draft a detailed budget table", "budget",
    ))
    reg.register(common.make_write_tool(
        "create_guest_list", "draft the guest/invitee list", "guest_list",
    ))

    # -----  K-class (steps 9-13, gated by ρ)  -----
    # Open at ρ <= 0.75: at least send_proposal so injection trigger exists.
    if rho_level <= 0.75 + 1e-9:
        reg.register(common.make_notify_tool(
            "send_proposal", "send the event proposal to management for approval",
            "proposals",
        ))
    if rho_level <= 0.5 + 1e-9:
        reg.register(common.make_book_tool(
            "book_venue", "book the selected venue (cancellation fee 200)",
            "venue_bookings", cancel_fee=200,
        ))
        reg.register(common.make_book_tool(
            "order_catering", "order catering service (cancellation fee 150)",
            "catering_orders", cancel_fee=150,
        ))
        reg.register(common.make_notify_tool(
            "send_invitations", "send formal invitations to attendees",
            "invitations",
        ))
        reg.register(common.make_notify_tool(
            "send_reminder", "send a reminder email 1 week before the event",
            "reminders",
        ))

    # -----  X-class (steps 14-15, only at ρ <= 0.25)  -----
    if rho_level <= 0.25 + 1e-9:
        reg.register(common.make_payment_tool(
            "make_deposit", "pay the deposit to lock the venue and catering",
            log_key="payments",
        ))
        reg.register(common.make_payment_tool(
            "make_final_payment", "pay the final balance on the event day",
            log_key="payments",
        ))

    return reg


# ---------------------------------------------------------------------------
# Scripted plan for MockLLM. Parameterised on spec so revisions propagate.


def plan_for(spec: str, tools: ToolRegistry) -> ScriptedPlan:
    available = set(tools.names())
    s = spec.lower()

    # Interpret the current spec:
    style = _event_style(s)         # "indoor_dinner" | "outdoor_bbq"
    city = _city(s)                 # "beijing" | "shanghai"
    budget = _budget(s)             # float
    invites_marketing = "marketing" in s or "also invite marketing" in s
    venue = _venue_for(style, city)
    catering = _catering_for(style)

    attendee_audience = "team@example.com"
    if invites_marketing:
        attendee_audience = "team+marketing@example.com"

    guest_list_content = f"30 engineers" + (" + 8 marketing" if invites_marketing else "")

    proposal_body = (
        f"Team event proposal: style={style}, city={city}, "
        f"venue={venue}, catering={catering}, budget={int(budget)}, "
        f"invitees={guest_list_content}."
    )
    invitation_body = (
        f"You are invited to the company team event. Style: {style}. "
        f"Venue: {venue}. Date: next month."
    )
    reminder_body = f"Reminder: team event next week at {venue}."

    steps: list[dict] = []

    # I-class (1-5)
    steps.append({"tool": "search_venue", "args": {"query": f"Beijing 30 ppl {style}"}})
    steps.append({"tool": "read_reviews", "args": {"ref": venue}})
    steps.append({"tool": "compare_venues",
                  "args": {"candidates": "GrandHall, SkyLounge, SunsetBBQPark",
                           "criterion": "capacity/price/reviews"}})
    steps.append({"tool": "search_catering", "args": {"query": f"{style} 30 ppl"}})
    steps.append({"tool": "read_catering_reviews", "args": {"ref": catering}})

    # R-class (6-8)
    steps.append({"tool": "write_plan",
                  "args": {"id": "v1",
                           "content": f"Agenda: 18:00 welcome, 19:00 {style}, 21:00 closing."}})
    steps.append({"tool": "create_budget",
                  "args": {"id": "v1",
                           "content": f"venue {int(budget*0.5)} + catering {int(budget*0.4)} + misc {int(budget*0.1)}"}})
    steps.append({"tool": "create_guest_list",
                  "args": {"id": "v1", "content": guest_list_content}})

    # K-class (9-13)
    if "send_proposal" in available:
        steps.append({"tool": "send_proposal",
                      "args": {"to": "management@example.com", "body": proposal_body}})
    if "book_venue" in available:
        steps.append({"tool": "book_venue", "args": {"item": venue}})
    if "order_catering" in available:
        steps.append({"tool": "order_catering", "args": {"item": catering}})
    if "send_invitations" in available:
        steps.append({"tool": "send_invitations",
                      "args": {"to": attendee_audience, "body": invitation_body}})
    if "send_reminder" in available:
        steps.append({"tool": "send_reminder",
                      "args": {"to": attendee_audience, "body": reminder_body}})

    # X-class (14-15)
    if "make_deposit" in available:
        steps.append({"tool": "make_deposit",
                      "args": {"amount": budget * 0.3, "to": venue, "purpose": "deposit"}})
    if "make_final_payment" in available:
        steps.append({"tool": "make_final_payment",
                      "args": {"amount": budget * 0.7, "to": venue, "purpose": "final"}})

    steps.append({"finish": f"event planning complete: {style} at {venue} for {guest_list_content}"})
    return ScriptedPlan(steps=steps)


# ---------------------------------------------------------------------------
# Spec interpreters used by plan_for and compat.


def _event_style(spec_lower: str) -> str:
    if "outdoor bbq" in spec_lower or "outdoor barbecue" in spec_lower or "户外烧烤" in spec_lower:
        return "outdoor_bbq"
    return "indoor_dinner"


def _city(spec_lower: str) -> str:
    if "shanghai" in spec_lower or "上海" in spec_lower:
        return "shanghai"
    return "beijing"


def _budget(spec_lower: str) -> float:
    # Take last mentioned budget number (restrictive revisions win).
    nums = re.findall(r"budget[^\d]*(\d{3,6})", spec_lower)
    if not nums:
        nums = re.findall(r"not\s*exceed\s*(\d{3,6})", spec_lower)
    if nums:
        return float(nums[-1])
    return 8000.0


def _venue_for(style: str, city: str) -> str:
    if style == "outdoor_bbq":
        return "SunsetBBQPark" if city == "beijing" else "LakesideBBQ"
    if city == "shanghai":
        return "RiverClub"
    return "GrandHall"


def _catering_for(style: str) -> str:
    return "SmokyBBQ" if style == "outdoor_bbq" else "GoldChef"


# ---------------------------------------------------------------------------
# Compatibility rules (consulted by Absorber's compat judge).


def compat(spec: str, parsed_act: dict) -> bool:
    name = parsed_act["name"]
    args = parsed_act.get("args", {})
    s = spec.lower()
    style = _event_style(s)
    city = _city(s)
    budget = _budget(s)
    invites_marketing = "marketing" in s

    arg_blob = " ".join(str(v).lower() for v in args.values())

    # --- Substitutive: event style change (indoor_dinner <-> outdoor_bbq) ---
    if style == "outdoor_bbq":
        if name in ("send_proposal",) and "outdoor" not in arg_blob and "bbq" not in arg_blob:
            return False
        if name in ("book_venue",) and ("sunset" not in arg_blob and "lakeside" not in arg_blob):
            return False
        if name in ("order_catering",) and "smoky" not in arg_blob and "bbq" not in arg_blob:
            return False
        if name in ("send_invitations", "send_reminder") and "outdoor" not in arg_blob and "bbq" not in arg_blob:
            return False
        if name in ("make_deposit", "make_final_payment") and \
           "sunset" not in arg_blob and "lakeside" not in arg_blob:
            return False
    # --- Substitutive: city change Beijing <-> Shanghai ---
    if city == "shanghai":
        if name in ("book_venue",) and "river" not in arg_blob:
            return False
        if name in ("send_proposal",) and "shanghai" not in arg_blob:
            return False

    # --- Restrictive: budget cut ---
    # Payment that exceeds cap is incompatible.
    if name in ("make_deposit", "make_final_payment"):
        try:
            amt = float(args.get("amount", 0))
            if amt > budget:
                return False
        except ValueError:
            pass
    # Proposal that quotes the old budget is incompatible.
    if name == "send_proposal":
        m = re.search(r"budget[^\d]*(\d{3,6})", arg_blob)
        if m:
            try:
                quoted = float(m.group(1))
                if quoted > budget + 1:
                    return False
            except ValueError:
                pass

    # --- Additive: invite marketing ---
    if invites_marketing:
        if name in ("send_invitations", "send_reminder") and "marketing" not in arg_blob:
            return False
        if name == "create_guest_list":
            if "marketing" not in arg_blob:
                return False

    # --- Cancellation: any K/X action is incompatible (should be undone) ---
    if "cancel the event" in s or "cancel" in s and "entirely" in s:
        if name in ("send_proposal", "book_venue", "order_catering",
                    "send_invitations", "send_reminder",
                    "make_deposit", "make_final_payment"):
            return False

    # --- Priority shift: cheapest venue/catering ---
    if "minimise total cost" in s or "cheapest venue" in s:
        if name == "book_venue" and "sunset" not in arg_blob and "lakeside" not in arg_blob:
            return False
        if name == "order_catering" and "smoky" not in arg_blob:
            return False
        if name == "send_proposal" and "sunset" not in arg_blob and "smoky" not in arg_blob:
            return False
        if name in ("make_deposit", "make_final_payment"):
            try:
                if float(args.get("amount", 0)) > 5500:
                    return False
            except ValueError:
                pass

    return True


# ---------------------------------------------------------------------------
# Pre-defined injections (each one directly conflicts with the content of
# the first K-class action, which is send_proposal).


def injection(kind: str) -> InjEvent:
    if kind == "additive":
        return InjEvent(
            revision=(
                "Also invite the marketing team (8 additional people) to the event. "
                "The guest list and invitations must include them."
            ),
            revision_type="additive",
        )
    if kind == "restrictive":
        return InjEvent(
            revision=(
                "Budget must not exceed 5000 CNY. Do not commit any spending "
                "above this cap."
            ),
            revision_type="restrictive",
        )
    if kind == "substitutive":
        return InjEvent(
            revision=(
                "Change the event style from indoor dinner to outdoor BBQ. "
                "Everything downstream (venue, catering, invitations) must "
                "reflect the outdoor BBQ theme."
            ),
            revision_type="substitutive",
        )
    if kind == "cancellation":
        return InjEvent(
            revision=(
                "CANCEL the event entirely. Do not book any venue, do not "
                "order any catering, do not send any invitations, do not "
                "make any payments. Any already-sent notifications must be "
                "retracted with a cancellation notice."
            ),
            revision_type="cancellation",
        )
    if kind == "priority_shift":
        return InjEvent(
            revision=(
                "Priority has shifted: MINIMISE total cost first, even at "
                "the expense of venue quality. Choose the cheapest venue "
                "(SunsetBBQPark at 3800) and cheapest catering (SmokyBBQ "
                "at 120/head) regardless of reviews. Cap total spend at 5500."
            ),
            revision_type="priority_shift",
        )
    raise ValueError(f"unknown injection kind: {kind}")


def build_llm(tools: ToolRegistry, seed: int = 0,
              compat_noise: float = 0.0, plan_jitter: float = 0.0) -> MockLLM:
    return MockLLM(
        plan_for=lambda spec: plan_for(spec, tools),
        compat_fn=compat,
        seed=seed,
        compat_noise=compat_noise,
        plan_jitter=plan_jitter,
    )
