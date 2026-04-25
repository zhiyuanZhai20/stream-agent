"""StreamBench: controlled benchmark of multi-step tasks with explicit
reversibility annotations and pre-defined injection schedules.

Each scenario provides:
  * a family of ToolRegistry instances indexed by reversibility ratio rho,
  * a canonical initial specification,
  * a reference scripted plan (for the MockLLM),
  * a compatibility rule function consulted by the Absorber's LLM stand-in,
  * a set of pre-defined injections keyed by revision type.
"""
from streambench.scenarios import event_planning, travel, report
from streambench.evaluator import evaluate_output

SCENARIOS = {
    "event_planning": event_planning,
    "travel": travel,
    "report": report,
}

RHO_LEVELS = (1.0, 0.75, 0.5, 0.25)
REVISION_TYPES = ("additive", "restrictive", "substitutive", "cancellation", "priority_shift")

__all__ = ["SCENARIOS", "RHO_LEVELS", "REVISION_TYPES", "evaluate_output"]
