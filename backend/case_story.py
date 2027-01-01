"""
Prints the story of one case in plain words: each step, the time, who decided, and the final status. It only reads.

    python case_story.py            the newest case
    python case_story.py 3          case 3
    python case_story.py order_...  the case of this order

It never shows keys, names, contact details, the texts of the messages, or free text that the AI wrote. The address of
our payment link is shown while the link is open, because a test needs it.
"""
import re
import sys
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from dotenv import load_dotenv

from case_store import (
    CONTACTED,
    FAILED_EVENT,
    LIMIT_NOT_READ,
    NEEDS_CHECK,
    PAID,
    PAID_BY_LINK,
    RAZORPAY,
    RAZORPAY_TEST,
    CaseStore,
    DatabaseNotSetUp,
    connect,
)
from case_tables import case_steps, cases, outbox, payment_links
from case_tables import razorpay_events as events

WHO = {"rule": "a fixed rule", "model": "the AI", "system": "the program", "person": "a person"}
ACTIONS = {"retry_payment": "ask for the payment again", "send_recovery_message": "write to the customer",
           "offer_alt_method": "offer another way to pay", "escalate_to_human": "hand the case to a person",
           "mark_unresolved": "give up and close the case"}
STATUS = {"open": "OPEN", "resolved": "RECOVERED", PAID: "CLOSED, PAID WITHOUT BHARPAI", "unresolved": "NOT RECOVERED",
          "pending_approval": "HELD, A PERSON MUST DECIDE", "escalated": "HANDED TO A PERSON",
          NEEDS_CHECK: "A PERSON MUST CHECK"}
RESULTS = {CONTACTED: "a message with our payment link was saved in the outbox. It was not sent",
           "still_not_paid": "Razorpay said that it is still not paid. The customer was not contacted",
           "closed_unresolved": "the case was closed"}
DECISIONS = {"approved": "Approved: the held action may run once.",
             "rejected": "Rejected: the held action must not run.",
             "found_paid": "Closed after a look: the customer had paid.",
             "found_not_paid": "Closed after a look: the customer had not paid.",
             "handled_outside": "Closed after a look: it was handled outside BharpAI."}
OTHERS = {"blocked": "The rules did not allow it. Nothing ran", "invalid": "It was not usable. Nothing ran",
          "skipped": "It was skipped. Nothing ran", "message_not_sent": "The message was not usable. Nothing ran",
          "asked_again": "The answer was not usable, so the AI was asked once more"}


def rupees(paise: int | None) -> str:
    return "no usable amount" if paise is None else f"Rs {paise // 100:,}.{paise % 100:02d}"


def _at(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%d %b %H:%M:%S") if moment else "?"


def _words(label: str) -> str:
    """A label of ours, such as paid_outside_bharpai, as words."""
    return label.replace("_", " ")


def _event(row: Mapping[str, Any]) -> tuple[str, str]:
    about = row["payment_id"] or row["order_id"]
    if row["event_type"] == FAILED_EVENT:
        why = f" Reason: {row['reason']}." if row["reason"] else ""
        text = f"The payment {about} failed.{why}"
        if (row["outcome"] or "").startswith("a failed try through"):
            text += " It was a try through our own link, so there is no new case and no new message."
        elif (row["outcome"] or "").endswith("starts nothing"):
            text += " The order already has this case, so nothing new was started."
        more = [f"{name} {row[f'error_{name}']}" for name in ("code", "source", "step") if row[f"error_{name}"]]
        if more:
            text += f" Razorpay also said: {', '.join(more)}. (No rule uses this, and the AI does not see it.)"
    elif row["case_id"] is not None:                    # only news about our own link belongs to a case this way
        text = f"{row['event_type']}: news about our own payment link."
    else:
        text = f"{row['event_type']}: the customer paid the original order."
    return "Razorpay", text if row["handled_at"] else text + " The worker has not handled it yet."


def _step(row: Mapping[str, Any], case: Mapping[str, Any]) -> tuple[str, str]:
    who = WHO[row["decided_by"]] if row["decided_by"] else "the program"
    if row["kind"] == "error":
        return who, f"This try stopped with a problem: {_words(row['error_type'])}."
    if row["kind"] == "reasoning":
        return who, "It wrote down its thoughts. (They are not shown here.)"
    if row["kind"] == "decision":
        return who, DECISIONS[row["outcome"]] + (f" Note: {row['reason']}" if row["reason"] else "")
    what = ACTIONS.get(row["action"], _words(row["action"] or "no action"))
    cause = f"The cause is {_words(row['cause'])}. " if row["cause"] else ""
    chose, outcome = f"{cause}Decision: {what}.", row["outcome"]
    approved = row["approved_by"] is not None
    if approved:
        chose += " A person approved this."
    if outcome == "planned":
        if case["status"] == "open":
            return who, f"{chose} It waits until {_at(row['due_at'])}. Nothing ran yet."
        return who, f"{chose} It was planned for {_at(row['due_at'])}, but the case was closed first. It never ran."
    if outcome == "started":
        return who, f"{chose} It was started, and nobody knows if it finished."
    if outcome == "pending_approval":
        if row["held_because"] == LIMIT_NOT_READ:
            why = "The approval limit could not be read, so the approval rule stopped it."
        else:
            what = "a discount worth " if case["kind"] == "checkout" else ""
            why = (f"The approval rule stopped it: {what}{rupees(row['held_paise'])} is above "
                   f"{rupees(row['held_limit_paise']).removesuffix('.00')}.")
        return who, f"{chose} {why} Nothing ran, and a person must decide."
    if outcome == "executed":
        status = str((row["result"] or {}).get("status", "no result"))
        done = RESULTS.get(status, _words(status))
        return who, f"{chose} The {'other ' if approved else ''}rules allowed it. Result: {done}."
    if approved and outcome == "blocked":
        return who, f"{chose} {OTHERS[outcome]}. Why: {row['reason']}"          # (our own text, from the policy)
    return who, f"{chose} {OTHERS.get(outcome, _words(outcome))}."


def _ending(case: Mapping[str, Any]) -> str:
    reason = case["close_reason"]
    if case["status"] == "open":
        if case["claimed_by"] is not None:
            return "A worker is busy with it now."
        return f"The next step is due at {_at(case['next_run_at'])}. A worker must be running."
    if reason == PAID_BY_LINK:
        return "Razorpay confirmed that our payment link was paid."
    if case["status"] == PAID:
        return "The customer paid another way, so BharpAI stopped."
    # Only a label of ours. A free text may come from the AI.
    return f"{_words(reason).capitalize()}." if re.fullmatch(r"[a-z0-9_]+", reason) else ""


def find(db: sa.Connection, which: str) -> sa.RowMapping | None:
    wanted = sa.select(cases)
    if which:
        wanted = wanted.where(cases.c.id == int(which) if re.fullmatch(r"[0-9]{1,18}", which)
                              else cases.c.reference == which)
    return db.execute(wanted.order_by(cases.c.id.desc()).limit(1)).mappings().one_or_none()


def story(store: CaseStore, which: str = "") -> list[str] | None:
    """The lines to print. None: there is no such case."""
    with store.database.begin() as db:
        found = find(db, which)
        if found is None:
            return None
        case = dict(found)
        steps = db.execute(sa.select(case_steps).where(case_steps.c.case_id == case["id"])
                           .order_by(case_steps.c.position)).mappings().all()
        news = db.execute(sa.select(events).where(sa.or_(
            events.c.case_id == case["id"], events.c.order_id == case["reference"],
            events.c.payment_id == case["reference"])).order_by(events.c.id)
            ).mappings().all() if case["source"] == RAZORPAY else []
        link = db.execute(sa.select(payment_links).where(
            payment_links.c.case_id == case["id"])).mappings().one_or_none()
        messages = db.scalar(sa.select(sa.func.count()).where(outbox.c.case_id == case["id"])) or 0

    ended = case["status"] != "open"
    lines = [(case["created_at"], 1, "BharpAI", "The case was made.")]
    lines += [(row["received_at"], 0, *_event(dict(row))) for row in news]
    lines += [(row["started_at"] or row["happened_at"], 2, *_step(dict(row), case)) for row in steps]
    if link is not None:
        # It was made by the action with the same key, so it is shown right after it.
        made_at = next((row["started_at"] for row in steps if row["action_key"] == link["reference"]), None)
        lines.append((made_at or link["created_at"], 3, "BharpAI",
                      f"Our payment link for {rupees(link['amount_paise'])}. Its status now: {_words(link['state'])}."))
    if ended:
        lines.append((case["updated_at"], 4, "BharpAI", f"The case is now: {STATUS[case['status']]}."))
    lines.sort(key=lambda line: line[:2])

    mode = "Razorpay test mode" if case["mode"] == RAZORPAY_TEST else "simulated"
    said = [f"CASE {case['id']}: {case['kind']} {case['reference']}, {rupees(case['amount_paise'])} ({mode})", ""]
    said += [f"  {_at(at)}  {who[:1].upper() + who[1:]}: {text}" for at, _, who, text in lines]
    said += ["", f"STATUS: {STATUS[case['status']]}. {_ending(case)}".rstrip(),
             f"Payment links: {0 if link is None else 1}. Messages saved: {messages}. Messages sent: 0."]
    if link is not None and link["state"] == "created" and link["url"]:
        said.append(f"The open link: {link['url']}")
    return said


def main(args: list[str]) -> int:
    load_dotenv()
    if len(args) > 1 or (args and not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", args[0])):
        print("Give one case number or one order id, or nothing for the newest case.")
        return 2
    try:
        store = CaseStore(connect())
        store.check()
    except DatabaseNotSetUp as problem:
        print(problem)
        return 1
    said = story(store, *args)
    print("\n".join(said) if said else "There is no such case.")
    return 0 if said else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main(sys.argv[1:]))
