"""
The story of one case as data: each step, its time, who did it, and what happened. It only reads, and decides nothing.
case_story.py prints it.

It never holds a name, a contact detail, a customer id, the text of a message, Razorpay's error text, or any text that
the AI wrote. Of the AI there are only labels that our code knows. An action name that it made up is `unknown_action`.

Each entry has `at`, `who` (razorpay, rule, ai, bharpai or you), `what`, and the details of that kind:
  payment_failed    about, reason, error_code, error_source, error_step, effect (our_link, same_order or None), handled
  link_news, paid_elsewhere     about, event_type, handled
  repeated          about, event_type, times. The same news came again and was ignored. `at` is the last time
  case_made
  error             problem
  thought           the AI wrote something down. It is not shown
  decision          decision, note (both of the person)
  action            action, outcome, cause, approved, due_at, held_because, held_paise, limit_paise, result, why
  link_made         amount_paise, state (the state now)
  ended             status
"""
import re
from datetime import datetime
from typing import Any

import sqlalchemy as sa

from case_store import FAILED_EVENT, RAZORPAY, CaseStore
from case_tables import case_steps, cases, outbox, payment_links
from case_tables import razorpay_events as events
from schemas import CHECKOUT_ACTIONS, PAYMENT_ACTIONS

WHO = {"rule": "rule", "model": "ai", "system": "bharpai", "person": "you", None: "bharpai"}
_LABEL = re.compile(r"[a-z0-9_]+")


def _news(row: sa.RowMapping) -> list[dict[str, Any]]:
    """One saved event, and its repeats."""
    same = {"who": "razorpay", "about": row["payment_id"] or row["order_id"], "event_type": row["event_type"]}
    entry = same | {"at": row["received_at"], "handled": row["handled_at"] is not None}
    if row["event_type"] == FAILED_EVENT:
        outcome = row["outcome"] or ""
        effect = ("our_link" if outcome.startswith("a failed try through")
                  else "same_order" if outcome.endswith("starts nothing") else None)
        entry |= {"what": "payment_failed", "effect": effect} | {
            name: row[name] for name in ("reason", "error_code", "error_source", "error_step")}
    else:                                       # only news about our own link belongs to a case by its number
        entry["what"] = "link_news" if row["case_id"] is not None else "paid_elsewhere"
    if not row["repeats"]:
        return [entry]
    return [entry, same | {"at": row["last_repeat_at"], "what": "repeated", "times": row["repeats"]}]


def _step(row: sa.RowMapping) -> dict[str, Any]:
    entry = {"at": row["started_at"] or row["happened_at"], "who": WHO[row["decided_by"]]}
    if row["kind"] == "error":
        return entry | {"what": "error", "problem": row["error_type"]}
    if row["kind"] == "reasoning":
        return entry | {"what": "thought"}
    if row["kind"] == "decision":
        return entry | {"what": "decision", "decision": row["outcome"], "note": row["reason"] or ""}
    outcome, approved = row["outcome"], row["approved_by"] is not None
    known = row["action"] in PAYMENT_ACTIONS or row["action"] in CHECKOUT_ACTIONS
    return entry | {
        "what": "action", "action": row["action"] if known else "unknown_action" if row["action"] else None,
        "outcome": outcome, "cause": row["cause"],
        "approved": approved, "due_at": row["due_at"] if outcome == "planned" else None,
        "held_because": row["held_because"], "held_paise": row["held_paise"], "limit_paise": row["held_limit_paise"],
        "result": str((row["result"] or {}).get("status", "no result")) if outcome == "executed" else None,
        # Our own text, from the policy. The reason of any other step may repeat what the AI said.
        "why": row["reason"] if approved and outcome == "blocked" else None}


def _next_step(case: sa.RowMapping) -> dict[str, Any] | None:
    """What an open case waits for: its time, or a worker that is busy with it. None: nothing more happens by itself."""
    if case["status"] != "open":
        return None
    return {"busy": case["claimed_by"] is not None, "due_at": case["next_run_at"]}


def find(db: sa.Connection, which: str) -> sa.RowMapping | None:
    """A case by its number or its order id. Empty: the newest one."""
    wanted = sa.select(cases)
    if which:
        wanted = wanted.where(cases.c.id == int(which) if re.fullmatch(r"[0-9]{1,18}", which)
                              else cases.c.reference == which)
    return db.execute(wanted.order_by(cases.c.id.desc()).limit(1)).mappings().one_or_none()


def timeline(store: CaseStore, which: str = "") -> dict[str, Any] | None:
    """The case, its entries in order, its next step and its payment link. None: there is no such case."""
    with store.database.begin() as db:
        case = find(db, which)
        if case is None:
            return None
        steps = db.execute(sa.select(case_steps).where(case_steps.c.case_id == case["id"])
                           .order_by(case_steps.c.position)).mappings().all()
        news = db.execute(sa.select(events).where(sa.or_(
            events.c.case_id == case["id"], events.c.order_id == case["reference"],
            events.c.payment_id == case["reference"])).order_by(events.c.id)
            ).mappings().all() if case["source"] == RAZORPAY else []
        link = db.execute(sa.select(payment_links).where(
            payment_links.c.case_id == case["id"])).mappings().one_or_none()
        messages = db.scalar(sa.select(sa.func.count()).where(outbox.c.case_id == case["id"])) or 0

    # (its place among entries of the same moment, the entry)
    found: list[tuple[int, dict[str, Any]]] = [(1, {"at": case["created_at"], "who": "bharpai", "what": "case_made"})]
    found += [(0, entry) for row in news for entry in _news(row)]
    found += [(2, _step(row)) for row in steps]
    if link is not None:
        # It was made by the action with the same key, so it is shown right after it.
        made_at: datetime | None = next((s["started_at"] for s in steps if s["action_key"] == link["reference"]), None)
        found.append((3, {"at": made_at or link["created_at"], "who": "bharpai", "what": "link_made",
                          "amount_paise": link["amount_paise"], "state": link["state"]}))
    if case["status"] != "open":
        found.append((4, {"at": case["updated_at"], "who": "bharpai", "what": "ended", "status": case["status"]}))
    found.sort(key=lambda one: (one[1]["at"], one[0]))

    reason = case["close_reason"]
    return {
        **{name: case[name] for name in ("id", "kind", "reference", "mode", "amount_paise", "status", "created_at")},
        "close_reason": reason if _LABEL.fullmatch(reason) else None,           # a label of ours, never a free text
        "entries": [entry for _, entry in found], "next_step": _next_step(case), "messages_saved": messages,
        # The address only while the link can be paid.
        "link": None if link is None else {
            "state": link["state"], "amount_paise": link["amount_paise"],
            "url": link["url"] if link["state"] == "created" else None},
    }
