"""
Prints the story of one case in plain words: each step, the time, who decided, and the final status. It only reads.
What happened comes from case_timeline.py. Here are only the words.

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

from dotenv import load_dotenv

from case_store import (
    CONTACTED,
    LIMIT_NOT_READ,
    NEEDS_CHECK,
    PAID,
    PAID_BY_LINK,
    RAZORPAY_TEST,
    CaseStore,
    DatabaseNotSetUp,
    connect,
)
from case_timeline import timeline

WHO = {"rule": "A fixed rule", "ai": "The AI", "bharpai": "The program", "you": "A person"}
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


def _event(entry: Mapping[str, Any]) -> str:
    if entry["what"] == "payment_failed":
        why = f" Reason: {entry['reason']}." if entry["reason"] else ""
        text = f"The payment {entry['about']} failed.{why}"
        if entry["effect"] == "our_link":
            text += " It was a try through our own link, so there is no new case and no new message."
        elif entry["effect"] == "same_order":
            text += " The order already has this case, so nothing new was started."
        more = [f"{name} {entry[f'error_{name}']}" for name in ("code", "source", "step") if entry[f"error_{name}"]]
        if more:
            text += f" Razorpay also said: {', '.join(more)}. (No rule uses this, and the AI does not see it.)"
    elif entry["what"] == "link_news":
        text = f"{entry['event_type']}: news about our own payment link."
    else:
        text = f"{entry['event_type']}: the customer paid the original order."
    return text if entry["handled"] else text + " The worker has not handled it yet."


def _action(entry: Mapping[str, Any], case: Mapping[str, Any]) -> str:
    name, outcome = entry["action"] or "no action", entry["outcome"]
    what = ACTIONS.get(name, _words(name))
    cause = f"The cause is {_words(entry['cause'])}. " if entry["cause"] else ""
    chose = f"{cause}Decision: {what}."
    if entry["approved"]:
        chose += " A person approved this."
    if outcome == "planned":
        if case["status"] == "open":
            return f"{chose} It waits until {_at(entry['due_at'])}. Nothing ran yet."
        return f"{chose} It was planned for {_at(entry['due_at'])}, but the case was closed first. It never ran."
    if outcome == "started":
        return f"{chose} It was started, and nobody knows if it finished."
    if outcome == "pending_approval":
        if entry["held_because"] == LIMIT_NOT_READ:
            why = "The approval limit could not be read, so the approval rule stopped it."
        else:
            what = "a discount worth " if case["kind"] == "checkout" else ""
            why = (f"The approval rule stopped it: {what}{rupees(entry['held_paise'])} is above "
                   f"{rupees(entry['limit_paise']).removesuffix('.00')}.")
        return f"{chose} {why} Nothing ran, and a person must decide."
    if outcome == "executed":
        done = RESULTS.get(entry["result"], _words(entry["result"]))
        return f"{chose} The {'other ' if entry['approved'] else ''}rules allowed it. Result: {done}."
    if entry["why"] is not None:
        return f"{chose} {OTHERS[outcome]}. Why: {entry['why']}"
    return f"{chose} {OTHERS.get(outcome, _words(outcome))}."


def _line(entry: Mapping[str, Any], case: Mapping[str, Any]) -> tuple[str, str]:
    """(who, what happened)."""
    what = entry["what"]
    if entry["who"] == "razorpay":
        return "Razorpay", _event(entry)
    if what == "case_made":
        return "BharpAI", "The case was made."
    if what == "link_made":
        return "BharpAI", (f"Our payment link for {rupees(entry['amount_paise'])}. "
                           f"Its status now: {_words(entry['state'])}.")
    if what == "ended":
        return "BharpAI", f"The case is now: {STATUS[entry['status']]}."
    who = WHO[entry["who"]]
    if what == "error":
        return who, f"This try stopped with a problem: {_words(entry['problem'])}."
    if what == "thought":
        return who, "It wrote down its thoughts. (They are not shown here.)"
    if what == "decision":
        return who, DECISIONS[entry["decision"]] + (f" Note: {entry['note']}" if entry["note"] else "")
    return who, _action(entry, case)


def _ending(case: Mapping[str, Any]) -> str:
    reason, following = case["close_reason"], case["next_step"]
    if following is not None:
        if following["busy"]:
            return "A worker is busy with it now."
        return f"The next step is due at {_at(following['due_at'])}. A worker must be running."
    if reason == PAID_BY_LINK:
        return "Razorpay confirmed that our payment link was paid."
    if case["status"] == PAID:
        return "The customer paid another way, so BharpAI stopped."
    return f"{_words(reason).capitalize()}." if reason else ""


def story(store: CaseStore, which: str = "") -> list[str] | None:
    """The lines to print. None: there is no such case."""
    case = timeline(store, which)
    if case is None:
        return None
    mode = "Razorpay test mode" if case["mode"] == RAZORPAY_TEST else "simulated"
    said = [f"CASE {case['id']}: {case['kind']} {case['reference']}, {rupees(case['amount_paise'])} ({mode})", ""]
    for entry in case["entries"]:
        if entry["what"] == "repeated":
            continue                                # (only the dashboard shows a repeat)
        who, text = _line(entry, case)
        said.append(f"  {_at(entry['at'])}  {who}: {text}")
    link = case["link"]
    said += ["", f"STATUS: {STATUS[case['status']]}. {_ending(case)}".rstrip(),
             f"Payment links: {0 if link is None else 1}. Messages saved: {case['messages_saved']}. Messages sent: 0."]
    if link is not None and link["url"]:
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
