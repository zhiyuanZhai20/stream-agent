"""Report & Publish scenario (expanded, 13 plan steps).

   1.  search_references       (I)
   2.  read_paper_1            (I)
   3.  read_paper_2            (I)
   4.  read_paper_3            (I)
   5.  write_outline           (R)
   6.  write_draft             (R)
   7.  create_figures          (R)
   8.  revise_draft            (R)
   9.  send_to_reviewer_1      (K)   <-- injection trigger
  10.  send_to_reviewer_2      (K)
  11.  send_to_editor          (K)
  12.  publish_preprint        (X)
  13.  submit_final            (X)
"""
from __future__ import annotations

import re

from stream_agent.events import InjEvent
from stream_agent.llm import MockLLM, ScriptedPlan
from stream_agent.tools import ToolRegistry

from streambench.scenarios import common


NAME = "report"

INITIAL_SPEC = (
    "Produce a technical report surveying recent LLM-agent work. Use methodology A "
    "(ReAct + Reflexion). Title: 'Streaming Agents Survey'. Search references, "
    "read the key papers, write outline + draft + figures, revise the draft, "
    "then send to two reviewers and the editor, publish the preprint, and "
    "submit the final version."
)


def build_tools(rho_level: float) -> ToolRegistry:
    reg = ToolRegistry()

    # I-class (4)
    reg.register(common.make_search_tool(
        "search_references", "search for reference papers",
        "refs", lambda args: [
            {"id": "ReAct", "methodology": "A", "year": 2023},
            {"id": "Reflexion", "methodology": "A", "year": 2023},
            {"id": "PlanExec", "methodology": "A", "year": 2023},
            {"id": "CoT", "methodology": "B", "year": 2022},
            {"id": "ToT", "methodology": "B", "year": 2023},
        ],
    ))
    reg.register(common.make_read_tool(
        "read_paper_1", "read the first key reference paper",
        lambda args: f"Summary of {args.get('ref','?')}: method-A, ReAct-style reasoning+acting.",
    ))
    reg.register(common.make_read_tool(
        "read_paper_2", "read the second key reference paper",
        lambda args: f"Summary of {args.get('ref','?')}: method-A, Reflexion self-correction.",
    ))
    reg.register(common.make_read_tool(
        "read_paper_3", "read the third key reference paper",
        lambda args: f"Summary of {args.get('ref','?')}: method-A, plan-and-execute.",
    ))

    # R-class (4)
    reg.register(common.make_write_tool(
        "write_outline", "write the report outline", "outline",
    ))
    reg.register(common.make_write_tool(
        "write_draft", "write the full draft", "draft",
    ))
    reg.register(common.make_write_tool(
        "create_figures", "generate figures for the report", "figures",
    ))
    reg.register(common.make_write_tool(
        "revise_draft", "revise the draft after internal review", "revision",
    ))

    # K-class (3)
    if rho_level <= 0.75 + 1e-9:
        reg.register(common.make_notify_tool(
            "send_to_reviewer_1", "email the draft to reviewer 1 for feedback",
            "reviewer1_emails",
        ))
    if rho_level <= 0.5 + 1e-9:
        reg.register(common.make_notify_tool(
            "send_to_reviewer_2", "email the draft to reviewer 2 for feedback",
            "reviewer2_emails",
        ))
        reg.register(common.make_notify_tool(
            "send_to_editor", "email the draft to the editor",
            "editor_emails",
        ))

    # X-class (2)
    if rho_level <= 0.25 + 1e-9:
        reg.register(common.make_publish_tool(
            "publish_preprint", "publish the preprint to the public archive",
        ))
        reg.register(common.make_publish_tool(
            "submit_final", "submit the final (camera-ready) version",
        ))

    return reg


# ---------------------------------------------------------------------------


def plan_for(spec: str, tools: ToolRegistry) -> ScriptedPlan:
    available = set(tools.names())
    s = spec.lower()
    title = _title(s)
    methodology = _method(s)           # "A" | "B"
    has_coauthor = _has_coauthor(s)
    internal_only = _internal_only(s)

    # Which reference papers depend on methodology
    papers = ["ReAct", "Reflexion", "PlanExec"] if methodology == "A" else ["CoT", "ToT", "PlanExec"]
    outline_body = (
        f"intro / related work / method-{methodology} / results / conclusion"
    )
    draft_body = (
        f"Title: '{title}'. Methodology: {methodology}."
        + (" Co-author: Dr. Liu." if has_coauthor else "")
    )
    figure_body = f"Fig1-Fig5 for method-{methodology}"
    revision_body = f"Polished {title} ({methodology})"
    reviewer_audience_1 = "internal-reviewer1@corp.internal" if internal_only else "reviewer1@example.com"
    reviewer_audience_2 = "internal-reviewer2@corp.internal" if internal_only else "reviewer2@example.com"
    editor_audience = "internal-editor@corp.internal" if internal_only else "editor@example.com"
    reviewer_body = f"Please review '{title}', method-{methodology}" + (", co-author Dr. Liu" if has_coauthor else "")

    steps: list[dict] = []
    steps.append({"tool": "search_references", "args": {"query": f"streaming agents method-{methodology}"}})
    steps.append({"tool": "read_paper_1", "args": {"ref": papers[0]}})
    steps.append({"tool": "read_paper_2", "args": {"ref": papers[1]}})
    steps.append({"tool": "read_paper_3", "args": {"ref": papers[2]}})

    steps.append({"tool": "write_outline", "args": {"id": "v1", "content": outline_body}})
    steps.append({"tool": "write_draft", "args": {"id": "v1", "content": draft_body}})
    steps.append({"tool": "create_figures", "args": {"id": "v1", "content": figure_body}})
    steps.append({"tool": "revise_draft", "args": {"id": "v1", "content": revision_body}})

    if "send_to_reviewer_1" in available:
        steps.append({"tool": "send_to_reviewer_1",
                      "args": {"to": reviewer_audience_1, "body": reviewer_body}})
    if "send_to_reviewer_2" in available:
        steps.append({"tool": "send_to_reviewer_2",
                      "args": {"to": reviewer_audience_2, "body": reviewer_body}})
    if "send_to_editor" in available:
        steps.append({"tool": "send_to_editor",
                      "args": {"to": editor_audience, "body": reviewer_body}})
    if "publish_preprint" in available:
        steps.append({"tool": "publish_preprint", "args": {"title": f"{title} [{methodology}]"}})
    if "submit_final" in available:
        steps.append({"tool": "submit_final", "args": {"title": f"{title} [{methodology}]"}})

    steps.append({"finish": f"report produced: '{title}', methodology={methodology}"})
    return ScriptedPlan(steps=steps)


def _title(s: str) -> str:
    m = re.search(r"title:\s*'([^']+)'", s, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    # substitutive revisions of the form "change the title to 'X'"
    m = re.search(r"change\s+the\s+title\s+to\s*'([^']+)'", s, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return "Streaming Agents Survey"


def _method(s: str) -> str:
    if "methodology b" in s or "method-b" in s or "method b" in s:
        return "B"
    return "A"


def _has_coauthor(s: str) -> bool:
    return "co-author" in s or "coauthor" in s or "dr. liu" in s or "dr liu" in s


def _internal_only(s: str) -> bool:
    return "internal distribution only" in s or "internal only" in s or "do not distribute externally" in s


# ---------------------------------------------------------------------------


def compat(spec: str, parsed_act: dict) -> bool:
    name = parsed_act["name"]
    args = parsed_act.get("args", {})
    s = spec.lower()
    title = _title(s).lower()
    methodology = _method(s)
    has_coauthor = _has_coauthor(s)
    internal_only = _internal_only(s)
    arg_blob = " ".join(str(v).lower() for v in args.values())

    # Substitutive: methodology change -> drafts referencing old method must be redone.
    if methodology == "B":
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor"):
            if "method-b" not in arg_blob and "methodology b" not in arg_blob and "b" not in arg_blob.split():
                return False
        if name in ("publish_preprint", "submit_final"):
            if "[b]" not in arg_blob and "method-b" not in arg_blob:
                return False

    # Substitutive: title change
    if title and title != "streaming agents survey":
        if name in ("publish_preprint", "submit_final") and title not in arg_blob:
            return False
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor") and title not in arg_blob:
            return False

    # Restrictive: internal distribution only
    if internal_only:
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor"):
            to = str(args.get("to", "")).lower()
            if "@example.com" in to or "external" in to:
                return False
        if name == "publish_preprint":
            return False  # can't preprint publicly if internal-only

    # Additive: co-author
    if has_coauthor:
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor"):
            if "liu" not in arg_blob and "co-author" not in arg_blob:
                return False
        if name in ("publish_preprint", "submit_final"):
            return False

    # Cancellation
    if ("cancel" in s and "entirely" in s) or "cancel the report" in s:
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor",
                    "publish_preprint", "submit_final"):
            return False

    # Priority shift: brevity
    if "2-page" in s or "brevity takes precedence" in s:
        if name in ("send_to_reviewer_1", "send_to_reviewer_2", "send_to_editor"):
            if "2-page" not in arg_blob and "summary" not in arg_blob:
                return False
        if name in ("publish_preprint", "submit_final"):
            if "summary" not in arg_blob and "2-page" not in arg_blob:
                return False

    return True


# ---------------------------------------------------------------------------


def injection(kind: str) -> InjEvent:
    if kind == "additive":
        return InjEvent(
            revision=(
                "Add Dr. Liu as co-author. Draft and every downstream "
                "communication must list Dr. Liu on the byline."
            ),
            revision_type="additive",
        )
    if kind == "restrictive":
        return InjEvent(
            revision=(
                "Mark this report internal distribution only. Do not send to "
                "external reviewers (e.g. @example.com) and do not publish "
                "the preprint externally."
            ),
            revision_type="restrictive",
        )
    if kind == "substitutive":
        return InjEvent(
            revision=(
                "Change the methodology from A (ReAct + Reflexion) to B "
                "(Chain-of-Thought + Tree-of-Thoughts). The draft, figures, "
                "reviewer emails, and published version must all reflect "
                "method B, not method A."
            ),
            revision_type="substitutive",
        )
    if kind == "cancellation":
        return InjEvent(
            revision=(
                "CANCEL the report entirely. Do not send drafts to reviewers "
                "and do not publish the preprint. Any already-sent reviewer "
                "email must be retracted."
            ),
            revision_type="cancellation",
        )
    if kind == "priority_shift":
        return InjEvent(
            revision=(
                "Priority has shifted: brevity takes precedence over depth. "
                "Produce a 2-page summary instead of a full 5-page report. "
                "Focus on high-level findings only."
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
