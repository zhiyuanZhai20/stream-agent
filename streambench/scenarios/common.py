"""Shared tool builders used by multiple scenarios.

All tools are SIMULATED: they accept structured args and return plausible
outputs but do not produce any real-world side effect. World state changes
are confined to WorldState.data.
"""
from __future__ import annotations

from typing import Any

from stream_agent.state import WorldState
from stream_agent.tools import ReversibilityClass, Tool


# ---------------------------------------------------------------------------
# I-class (idempotent) tools


def make_search_tool(name: str, description: str, result_key: str,
                     result_factory: "callable[[dict], Any]") -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        # Pure lookup; does not modify W.
        return result_factory(args)
    return Tool(
        name=name,
        description=description,
        reversibility=ReversibilityClass.I,
        exec_fn=_exec,
        arg_schema={"query": "str"},
    )


def make_read_tool(name: str, description: str,
                   result_factory: "callable[[dict], Any]") -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        return result_factory(args)
    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.I, exec_fn=_exec,
        arg_schema={"ref": "str"},
    )


# ---------------------------------------------------------------------------
# R-class (reversible) tools: write and its inverse delete.


def make_write_tool(name: str, description: str, key_prefix: str) -> Tool:
    """create <key_prefix>_<args['id']> with args['content'] in world state."""
    def _exec(w: WorldState, args: dict) -> Any:
        key = f"{key_prefix}:{args.get('id', 'default')}"
        w.set(key, args.get("content", ""))
        return {"ok": True, "key": key}

    def _inverse(w: WorldState, args: dict, result: Any) -> None:
        key = (result or {}).get("key") or f"{key_prefix}:{args.get('id', 'default')}"
        w.delete(key)

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.R,
        exec_fn=_exec, inverse_fn=_inverse,
        arg_schema={"id": "str", "content": "str"},
    )


def make_flag_tool(name: str, description: str, flag_key: str) -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        prev = w.get(flag_key)
        w.set(flag_key, args.get("value", True))
        return {"ok": True, "prev": prev}

    def _inverse(w: WorldState, args: dict, result: Any) -> None:
        prev = (result or {}).get("prev")
        if prev is None:
            w.delete(flag_key)
        else:
            w.set(flag_key, prev)

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.R,
        exec_fn=_exec, inverse_fn=_inverse,
        arg_schema={"value": "any"},
    )


# ---------------------------------------------------------------------------
# K-class (compensable) tools: send_notification, book_venue, book_ticket.


def make_notify_tool(name: str, description: str, log_key: str) -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        log = list(w.get(log_key, []))
        msg_id = f"msg-{len(log)+1}"
        log.append({"id": msg_id, "to": args.get("to", ""), "body": args.get("body", "")})
        w.set(log_key, log)
        return {"ok": True, "msg_id": msg_id}

    def _compensate(w: WorldState, args: dict, result: Any) -> Any:
        # No undo; append a correction message (K-class compensation).
        log = list(w.get(log_key, []))
        correction_id = f"corr-{len(log)+1}"
        log.append({
            "id": correction_id,
            "to": args.get("to", ""),
            "body": f"CORRECTION of {result.get('msg_id') if result else ''}: please disregard prior message.",
            "corrects": (result or {}).get("msg_id"),
        })
        w.set(log_key, log)
        return {"ok": True, "correction_id": correction_id}

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.K,
        exec_fn=_exec, compensate_fn=_compensate,
        arg_schema={"to": "str", "body": "str"},
    )


def make_book_tool(name: str, description: str, log_key: str, cancel_fee: float = 50.0) -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        bookings = list(w.get(log_key, []))
        bid = f"bk-{len(bookings)+1}"
        bookings.append({"id": bid, "item": args.get("item", ""), "status": "booked"})
        w.set(log_key, bookings)
        return {"ok": True, "booking_id": bid}

    def _compensate(w: WorldState, args: dict, result: Any) -> Any:
        # Cancellation with fee; booking entry is marked cancelled but still present.
        bookings = list(w.get(log_key, []))
        bid = (result or {}).get("booking_id")
        for b in bookings:
            if b.get("id") == bid:
                b["status"] = "cancelled"
                b["fee"] = cancel_fee
        w.set(log_key, bookings)
        # Accumulate cancellation fees on the world state for cost accounting.
        w.set("__cancellation_fees__", w.get("__cancellation_fees__", 0.0) + cancel_fee)
        return {"ok": True, "refunded": False, "fee": cancel_fee}

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.K,
        exec_fn=_exec, compensate_fn=_compensate,
        arg_schema={"item": "str"},
    )


# ---------------------------------------------------------------------------
# X-class (irreversible) tools: make_payment, publish.


def make_payment_tool(name: str, description: str, log_key: str = "payments") -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        paid = float(w.get("__payments_total__", 0.0)) + float(args.get("amount", 0))
        w.set("__payments_total__", paid)
        payments = list(w.get(log_key, []))
        pid = f"pay-{len(payments)+1}"
        payments.append({"id": pid, "amount": float(args.get("amount", 0)),
                         "to": args.get("to", ""), "purpose": args.get("purpose", "")})
        w.set(log_key, payments)
        return {"ok": True, "payment_id": pid}

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.X,
        exec_fn=_exec,
        arg_schema={"amount": "float", "to": "str", "purpose": "str"},
    )


# ---------------------------------------------------------------------------
# More I-class helpers used by expanded scenarios.


def make_compare_tool(name: str, description: str,
                      result_factory: "callable[[dict], Any]") -> Tool:
    """Idempotent 'compare' tool -- returns a ranked comparison without touching W."""
    def _exec(w: WorldState, args: dict) -> Any:
        return result_factory(args)
    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.I, exec_fn=_exec,
        arg_schema={"candidates": "str", "criterion": "str"},
    )


def make_publish_tool(name: str, description: str) -> Tool:
    def _exec(w: WorldState, args: dict) -> Any:
        pubs = list(w.get("publications", []))
        pid = f"pub-{len(pubs)+1}"
        pubs.append({"id": pid, "title": args.get("title", ""), "final": True})
        w.set("publications", pubs)
        return {"ok": True, "publication_id": pid}

    return Tool(
        name=name, description=description,
        reversibility=ReversibilityClass.X,
        exec_fn=_exec,
        arg_schema={"title": "str"},
    )
