"""
What a person decides about a saved case: approve or reject a held action, or close a case that was handed to a person.
Nothing here runs an action, calls Razorpay or calls Gemini. The worker runs an approved action (case_runner.py).

  approve    the exact held action is planned, once, and the case is open again. Right before it runs, everything is
             checked again: Razorpay is asked if the customer paid, and every other limit is applied. The approval limit
             is not asked about again, also if it was changed or could not be read. A later held
             action needs an approval of its own
  reject     nothing runs, and the case is closed
  close      a person looked, and says what was found. Nothing runs, and nothing is repeated

Only one decision per held action can win. The case row is locked while it is saved, and the database also has a unique
rule for it, so two programs at the same moment cannot both decide.

Two times, both measured by the clock of the database:
  APPROVE_WITHIN_HOURS (case_store.py)    a held action can be approved this long. After that it can only be rejected:
                                          the customer may have bought elsewhere, and the action was meant for that day
  START_WITHIN_HOURS                      an approval that no worker used in this time is not used any more
"""
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import sqlalchemy as sa

from audit_log import log_event
from case_store import (
    APPROVE_WITHIN_HOURS,
    NEEDS_CHECK,
    PAID,
    PAID_SAYS_A_PERSON,
    RAZORPAY_TEST,
    CaseStore,
    close_if_paid,
    how_paid,
)
from case_tables import case_steps, cases
from engine import NotSaved

START_WITHIN_HOURS = 24
LONGEST_NOTE = 300

# What a person found: (how it is saved in the history, the new status, the close reason).
# None of them counts as recovered by BharpAI. Only Razorpay can say that.
FOUND = {
    "paid": ("found_paid", PAID, PAID_SAYS_A_PERSON),
    "not_paid": ("found_not_paid", "unresolved", "a_person_found_that_it_is_not_paid"),
    "outside": ("handled_outside", "unresolved", "a_person_handled_it_outside_bharpai"),
}
_PRIVATE = re.compile(r"\S\s?@\s?\S|\d(?:[\s().+-]{0,3}\d){7,}")          # an email, a UPI ID, a phone or card number


class NoSuchCase(Exception):
    """There is no case with this number."""


class NotPossible(Exception):
    """Nothing was decided. The message says why, in plain words."""


def _clean_note(note: str) -> str:
    """The note as it was written, or NotPossible. It is never cut or changed."""
    if len(note) > LONGEST_NOTE:
        raise NotPossible(f"The note is longer than {LONGEST_NOTE} characters.")
    if any(ord(c) < 32 or ord(c) == 127 for c in note):
        raise NotPossible("The note must be one line of plain text.")
    if _PRIVATE.search(note):
        raise NotPossible("The note seems to hold an email, a UPI ID or a long number. Leave such details out.")
    return note.strip()


def _decide(store: CaseStore, case_id: int, work: Callable[[sa.Connection, sa.RowMapping], str]) -> str:
    """Lock the case, make sure that nobody works on it and that it is not paid, then do `work`. All or nothing."""
    try:
        with store.database.begin() as db:
            row = db.execute(sa.select(cases).where(cases.c.id == case_id).with_for_update()).mappings().one_or_none()
            if row is None:
                raise NoSuchCase
            if row["claimed_by"] is not None and db.scalar(sa.select(sa.literal(row["claim_ends_at"]) > store.now())):
                raise NotPossible("A worker is busy with this case right now. Try again in a moment.")
            paid = row["status"] == "pending_approval" and how_paid(db, case_id, row["source"], row["reference"]) != ""
            if paid:
                close_if_paid(db, case_id)          # (this is saved, and then the decision is refused)
            else:
                said = work(db, row)
    except (NoSuchCase, NotPossible):
        raise
    except sa.exc.IntegrityError:
        raise NotPossible("Somebody else decided about this action at the same moment. Nothing was changed.") from None
    except Exception as problem:
        raise NotSaved(f"the decision was not saved ({type(problem).__name__})") from None
    if paid:
        raise NotPossible("The customer has already paid, so nothing runs. The case is closed now.")
    return said


def _held(db: sa.Connection, row: sa.RowMapping, held_step: int) -> sa.RowMapping:
    """The action that is held now, if it is the one that the person saw."""
    if row["status"] != "pending_approval":
        raise NotPossible(f"No action of this case is held. Its status is {row['status'].replace('_', ' ')}.")
    held = db.execute(sa.select(case_steps).where(
        case_steps.c.case_id == row["id"], case_steps.c.outcome == "pending_approval").order_by(
        case_steps.c.position.desc()).limit(1)).mappings().one()
    if held["position"] != held_step:
        raise NotPossible(f"Another action is held now (step {held['position']}). Read the case again first.")
    return held


def _write_down(db: sa.Connection, case_id: int, outcome: str, note: str, turn: int = 0,
                decides: int | None = None) -> int:
    """Save the decision in the history. Returns its position."""
    last = db.scalar(sa.select(sa.func.max(case_steps.c.position)).where(case_steps.c.case_id == case_id)) or 0
    db.execute(sa.insert(case_steps).values(
        case_id=case_id, position=last + 1, kind="decision", turn=turn, happened_at=datetime.now(timezone.utc),
        decided_by="person", outcome=outcome, reason=note, decides=decides))
    return last + 1


def _set_case(db: sa.Connection, case_id: int, status: str, reason: str, next_run_at: Any = None) -> None:
    db.execute(sa.update(cases).where(cases.c.id == case_id).values(
        status=status, close_reason=reason, next_run_at=next_run_at, tries=0, claimed_by=None, claim_ends_at=None,
        updated_at=sa.func.now()))


def approve(store: CaseStore, case_id: int, held_step: int, note: str = "") -> str:
    """Allow exactly this held action, once. Returns what happens next."""
    note = _clean_note(note)

    def work(db: sa.Connection, row: sa.RowMapping) -> str:
        held = _held(db, row, held_step)
        until = held["valid_until"]
        if until is None or db.scalar(sa.select(sa.literal(until) <= store.now())):
            raise NotPossible(f"This action was held more than {APPROVE_WITHIN_HOURS} hours ago, so it can no longer "
                              "be approved. You can reject it.")
        position = _write_down(db, case_id, "approved", note, held["turn"], held["position"])
        # "Retry in 5 minutes" counts from the moment it was held, so after a longer hold it is due at once.
        wait = timedelta(minutes=held["input"].get("delay_minutes", 0))
        due = sa.func.greatest(store.now(), sa.literal(until - timedelta(hours=APPROVE_WITHIN_HOURS) + wait))
        copied = {name: held[name] for name in ("turn", "decided_by", "action", "input", "cause", "cause_from")}
        db.execute(sa.insert(case_steps).values(
            case_id=case_id, position=position + 1, kind="action", outcome="planned", reason="",
            happened_at=datetime.now(timezone.utc), due_at=due, approved_by=position,
            valid_until=store.now() + timedelta(hours=START_WITHIN_HOURS), **copied))
        _set_case(db, case_id, "open", "", due)
        where = " that runs with PAYMENT_ACTIONS=razorpay_test" if row["mode"] == RAZORPAY_TEST else ""
        return (f"Approved. Nothing ran yet. A worker{where} checks everything again and then runs it, within "
                f"{START_WITHIN_HOURS} hours.")

    return _logged(store, case_id, "approved", work)


def reject(store: CaseStore, case_id: int, held_step: int, note: str = "") -> str:
    note = _clean_note(note)

    def work(db: sa.Connection, row: sa.RowMapping) -> str:
        held = _held(db, row, held_step)
        _write_down(db, case_id, "rejected", note, held["turn"], held["position"])
        _set_case(db, case_id, "unresolved", "a_person_rejected_the_held_action")
        return "Rejected. Nothing ran, and the case is closed."

    return _logged(store, case_id, "rejected", work)


def close(store: CaseStore, case_id: int, found: str, note: str = "") -> str:
    """Close a case that was handed to a person or needs a check. `found` is one of FOUND."""
    note = _clean_note(note)
    if found not in FOUND:
        raise NotPossible(f"Choose what you found: {', '.join(FOUND)}.")
    outcome, status, reason = FOUND[found]

    def work(db: sa.Connection, row: sa.RowMapping) -> str:
        if row["status"] == "pending_approval":
            raise NotPossible("An action of this case is held. Approve or reject it.")
        if row["status"] not in ("escalated", NEEDS_CHECK):
            raise NotPossible(f"This case does not wait for a person. Its status is {row['status'].replace('_', ' ')}.")
        _write_down(db, case_id, outcome, note)
        _set_case(db, case_id, status, reason)
        return "Closed. Nothing ran."

    return _logged(store, case_id, outcome, work)


def _logged(store: CaseStore, case_id: int, outcome: str, work: Callable[[sa.Connection, sa.RowMapping], str]) -> str:
    said = _decide(store, case_id, work)
    log_event(f"case {case_id}", "person_decided", {"decision": outcome})       # (the note is only in the database)
    return said


def held_actions(store: CaseStore) -> dict[int, dict[str, Any]]:
    """The held action of every case that waits for approval, by case number."""
    steps = case_steps.c
    with store.database.begin() as db:
        rows = db.execute(sa.select(
            steps.case_id, steps.position, steps.action, steps.input, steps.valid_until, steps.held_because,
            (steps.valid_until > store.now()).label("in_time")).join(cases, cases.c.id == steps.case_id).where(
            cases.c.status == sa.literal_column("'pending_approval'"), steps.outcome == "pending_approval")
            .order_by(steps.position)).mappings().all()
    return {row["case_id"]: {
        "held_step": row["position"], "action": row["action"], "input": row["input"],
        "held_because": row["held_because"],
        "approve_until": row["valid_until"].isoformat() if row["valid_until"] else None,
        "can_be_approved": bool(row["in_time"])} for row in rows}           # (the last held step counts)
