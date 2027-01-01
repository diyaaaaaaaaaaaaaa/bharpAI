"""
The approval limit that a person chooses: a retry, or an offer of another payment method, on a payment above it waits
for a person. 0 means that every one of them waits. Messages to customers never wait, whatever the limit is.

It is saved in PostgreSQL (the table approval_limits). The newest row is the limit, and the other rows are the history.
The worker reads it again for every action it checks: nothing is remembered. If it cannot be read, or is not valid, the
action waits for a person. There is no other amount to fall back to.

Only saved cases use it. Evaluations, the attack test, the simulator and the frozen prompts keep the fixed
limits.APPROVAL_THRESHOLD_AMOUNT, which is also the first saved limit. So old results stay comparable. The AI is never
told the limit, and nothing it says can change it.
"""
from typing import Any

import sqlalchemy as sa

from audit_log import log_event
from case_store import CaseStore
from case_tables import approval_limits, cases
from decisions import NotPossible
from engine import NotSaved
from limits import valid_amount
from policy_engine import MONEY_MOVING_ACTIONS

LOWEST, HIGHEST = 0, 100_000            # whole rupees. The database checks the same (migration 0008)


def valid_limit(value: object) -> bool:
    return type(value) is int and LOWEST <= value <= HIGHEST            # (True and 5000.0 are not whole rupees)


def in_words(rupees: int) -> str:
    return f"Rs {rupees:,}"


def _newest(db: sa.Connection) -> int | None:
    found = db.scalar(sa.select(approval_limits.c.new_rupees).order_by(approval_limits.c.id.desc()).limit(1))
    return found if valid_limit(found) else None


def read(database: sa.Engine) -> int | None:
    """The limit that is saved right now. None: there is none that can be used, so the action must wait."""
    try:
        with database.begin() as db:
            found, problem = _newest(db), "missing_or_not_valid"
    except Exception as error:
        found, problem = None, type(error).__name__
    if found is None:
        log_event("worker", "approval_limit_not_read", {"problem": problem})
    return found


def needs_approval(case: Any, action: str, limit: int | None) -> bool:
    """policy_engine.check_requires_approval, with the limit that was read. A broken amount or no limit: always True."""
    if action not in MONEY_MOVING_ACTIONS:
        return False
    amount = case.transaction.amount
    return limit is None or not valid_amount(amount) or bool(amount > limit)


def _held_payments(db: sa.Connection) -> int:
    return db.scalar(sa.select(sa.func.count()).where(
        cases.c.kind == "payment", cases.c.status == sa.literal_column("'pending_approval'"))) or 0


def _still_waiting(count: int) -> str:
    if count == 0:
        return "No payment is waiting for your approval now."
    return (f"{count} payment{'' if count == 1 else 's'} already wait{'s' if count == 1 else ''} for your approval, "
            f"and will keep waiting.")


def overview(store: CaseStore) -> dict[str, Any]:
    """The limit now (None: it cannot be used), how many payments are held, and every change, oldest first."""
    with store.database.begin() as db:
        rows = db.execute(sa.select(approval_limits).order_by(approval_limits.c.id)).mappings().all()
        limit, waiting = _newest(db), _held_payments(db)
    return {"limit": limit, "waiting": waiting, "waiting_in_words": _still_waiting(waiting), "history": [
        {"old": row["old_rupees"], "new": row["new_rupees"], "changed_at": row["changed_at"].isoformat()}
        for row in rows]}


def change(store: CaseStore, seen: int, new: int) -> dict[str, Any]:
    """Save a new limit, if `seen` is still the saved one. It changes no case: what waits keeps waiting."""
    if not valid_limit(new):
        raise NotPossible(f"The limit must be a whole number of rupees from {LOWEST} to {HIGHEST:,}.")
    try:
        with store.database.begin() as db:
            # One change at a time: a second one waits here, and then sees the first. Reading is never blocked.
            db.execute(sa.text("LOCK TABLE approval_limits IN SHARE ROW EXCLUSIVE MODE"))
            now = _newest(db)
            if now is None:
                raise NotPossible("The saved limit is missing or not valid, so it cannot be changed here. Until it is "
                                  "repaired, every retry and every offer of another payment method waits for you.")
            if now != seen:
                raise NotPossible(f"The limit is {in_words(now)} now, and not the one you saw. Look again first.")
            if now == new:
                raise NotPossible(f"The limit is already {in_words(now)}.")
            db.execute(sa.insert(approval_limits).values(old_rupees=now, new_rupees=new))
            waiting = _held_payments(db)
    except NotPossible:
        raise
    except Exception as problem:
        raise NotSaved(f"the limit was not saved ({type(problem).__name__})") from None
    log_event("admin", "approval_limit_changed", {"old": now, "new": new})
    return {"old": now, "new": new, "waiting": waiting,
            "said": f"Changed. Old limit: {in_words(now)}. New limit: {in_words(new)}. {_still_waiting(waiting)}"}
