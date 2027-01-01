"""
Saves cases and their steps in PostgreSQL, and loads them again. It decides nothing: the engine, the rules and the
limits do not import this file, and they work the same without a database.

  store = CaseStore(connect())         reads DATABASE_URL
  store.receive(case, source)          a new case is saved with its first job, before any work starts
  recorder = store.claim_next()        take the next job that is due, or a case whose program crashed
  ...                                  the engine calls recorder.starting() before each action and recorder.save() after
  recorder.finish(case)                the last save. It gives the claim back
  store.load(case_id)                  the case with its full history

It fails closed. Every problem while saving raises engine.NotSaved, which stops the run, so no further action runs.
An action is saved as `started` before it runs. If the program stops before the result is saved, it stays `started`:
nobody knows whether it ran, and that is never read as a failure.

Duplicates are stopped by the database, not only by this code:
  the same event    a unique rule on (source, kind, outside id) allows one case
  the same action   each action has a fixed key, <key_base>-<number>, saved before it runs. It is unique, and a case can
                    have only one action without a result
  two programs      a program claims a case for CLAIM_SECONDS. Every save locks the row, checks that the claim is still
                    its own, and extends it. A program that lost its claim can save nothing, so it can run nothing

The queue: an open case has either a next job (`next_run_at`) or a program that holds it, and the database checks that.
  a planned wait    "retry in 5 minutes" is saved as a `planned` step with its time. The claim is given back, so nobody
                    is blocked, and at that time any worker goes on from the saved history. All checks are made again
  after an action   the result and the next job are saved in one transaction, and the claim is given back
  a crash           the claim was NOT given back, and it ran out. That is how a crash is told apart from a wait. If an
                    action has no result, or some action already ran, the case becomes `needs_check`, for a person. Only
                    a case on which no action ever started runs again
  a try             is counted when a case is taken, so a crash counts too. After MAX_TRIES in a row that reached no
                    action, the case becomes `needs_check`

Every case has a mode that never changes: `simulated`, or `razorpay_test`, where actions make payment links at Razorpay
(razorpay_actions.py). A store without Razorpay never takes a case of that mode, so it can never pretend to act on it.

A person can approve or reject a held action, or close a case (decisions.py). An approved action is a `planned` step
that names the decision. The worker takes it like every other job, and case_runner.py runs exactly that action.

Never saved: API keys, prompts, the messages sent to Gemini. Error messages never repeat what is in a row.
"""
import copy
import math
import os
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from case_tables import WAITING, case_steps, cases, payment_links, razorpay_events
from checkout_trigger import CheckoutCase, CheckoutSession
from engine import NotSaved
from limits import DISCOUNT_VALUE_APPROVAL_THRESHOLD, valid_amount
from models import RecoveryCase, Transaction

PAISE = 100
CONNECT_SECONDS, STATEMENT_MS, LOCK_MS = 5, 10_000, 5_000      # a stuck database must not hang a run
MAX_OUTSIDE_TEXT = 2_000          # longest field from outside; the database checks it too

# How long a claim lasts without a save. It only sets how soon a crashed case can be taken over, not what is safe.
CLAIM_SECONDS = 600
NEEDS_CHECK = "needs_check"

RAZORPAY = "razorpay"               # the source of a case that came from a Razorpay event
FAILED_EVENT, PAID_EVENTS = "payment.failed", ("payment.authorized", "payment.captured", "order.paid")
PAID = "paid_outside"               # the customer paid, but not through an action of BharpAI
PAID_SAYS_A_PERSON = "a_person_found_that_it_is_paid"
PAID_BY_LINK = "razorpay_confirmed_that_our_payment_link_was_paid"
DOUBLE = "recovered_and_also_paid_outside_bharpai_so_check_for_a_double_payment"
SIMULATED, RAZORPAY_TEST = "simulated", "razorpay_test"            # the modes
CONTACTED = "message_saved"         # the status of an action after which the customer gets time to pay

ABOVE_THE_LIMIT, LIMIT_NOT_READ = "above_the_limit", "limit_not_read"       # why an action is held
APPROVE_WITHIN_HOURS = 72           # how long a held action can be approved (decisions.py). Also in migration 0007

MAX_TRIES = 5
WAIT_AFTER_TRY = (1, 4, 16, 64)     # minutes to wait after a failed try. After the fifth there is no other
MAX_PAISE = 10 ** 15

# Which counter of a case each action moves. They are counted from the steps, so the two can never disagree.
_PAYMENT_COUNTERS = {"retry_payment": "attempts_made", "send_recovery_message": "messages_sent",
                     "offer_alt_method": "alt_method_offers"}
_CHECKOUT_COUNTERS = {"send_cart_reminder": "reminders_sent", "offer_discount_code": "discounts_offered",
                      "send_retarget_ad": "ads_sent"}


class DatabaseNotSetUp(Exception):
    """DATABASE_URL is missing or is not a PostgreSQL address."""


class CaseRefused(ValueError):
    """The case cannot be saved exactly as it is, so it is not started. The message never repeats the bad value."""


class Paused(NotSaved):
    """Not a problem: the case gave its claim back and has a next job. The engine stops, as for every NotSaved."""


class SameEvent(Exception):
    """This event is already saved, with the same content. Nothing was changed. `case_id` is its case."""

    def __init__(self, case_id: int) -> None:
        super().__init__(f"this event is already saved as case {case_id}")
        self.case_id = case_id


class DifferentContent(Exception):
    """This event is already saved, but with other content. Nothing was changed. Only field names are given."""

    def __init__(self, case_id: int, fields: list[str]) -> None:
        super().__init__(f"case {case_id} is already saved for this event, with a different {', '.join(fields)}")
        self.case_id, self.fields = case_id, fields


# ---- connection ---------------------------------------------------------------------------------------------------

def database_url(text: str | None = None) -> sa.URL:
    """The address in `text`, or in DATABASE_URL. The error never repeats it: it holds a password."""
    text = text or os.environ.get("DATABASE_URL")
    if not text:
        raise DatabaseNotSetUp("DATABASE_URL is not set (see .env.example)")
    try:
        url = sa.make_url(text)
    except sa.exc.ArgumentError:
        raise DatabaseNotSetUp("DATABASE_URL is not a valid address (see .env.example)") from None
    if url.get_backend_name() != "postgresql":
        raise DatabaseNotSetUp("DATABASE_URL must be a PostgreSQL address (see .env.example)")
    return url.set(drivername="postgresql+psycopg")


def connect(url: str | None = None, schema: str | None = None) -> sa.Engine:
    """`schema` is for the tests: each run works in a schema of its own."""
    options = f"-c timezone=UTC -c statement_timeout={STATEMENT_MS} -c lock_timeout={LOCK_MS}"
    if schema:
        options += f" -c search_path={schema}"
    return sa.create_engine(database_url(url), pool_pre_ping=True, hide_parameters=True,
                            connect_args={"connect_timeout": CONNECT_SECONDS, "options": options})


# ---- exact values -------------------------------------------------------------------------------------------------

def to_paise(rupees: object) -> int:
    """Exact whole paise. Never rounded: 10.005 rupees is refused, and so is anything that is not a real amount."""
    if not valid_amount(rupees):
        raise CaseRefused("the amount is missing or is not a valid positive number")
    paise = (Decimal(repr(rupees)) if isinstance(rupees, float) else Decimal(rupees)) * PAISE   # type: ignore[arg-type]
    if paise != paise.to_integral_value():
        raise CaseRefused("the amount has more than two decimals")
    return int(paise)


def _amount(rupees: object) -> dict[str, Any]:
    """The two amount columns: the paise, or what is wrong with the amount."""
    paise: int | None
    try:
        paise = to_paise(rupees)
        problem = "too_large" if paise > MAX_PAISE else None
    except CaseRefused:
        paise = None
        if rupees is None:
            problem = "missing"
        elif isinstance(rupees, bool) or not isinstance(rupees, (int, float, Decimal)) or not math.isfinite(rupees):
            problem = "not_a_number"
        else:
            problem = "zero" if rupees == 0 else "negative" if rupees < 0 else "too_many_decimals"
    return {"amount_paise": None if problem else paise, "amount_problem": problem}


def to_rupees(paise: int) -> float:
    """What the agents work with. Dividing by 100 gives the closest float, the same one the amount came in as."""
    return paise / PAISE


def _utc(value: str) -> datetime | None:
    """An ISO time as UTC. Empty stays empty. A time without a zone is refused: guessing could be hours wrong."""
    if value == "":
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        raise CaseRefused("the payment time is not a valid time") from None
    if moment.tzinfo is None:
        raise CaseRefused("the payment time has no time zone")
    return moment.astimezone(timezone.utc)


def _iso(moment: datetime | None) -> str:
    return moment.astimezone(timezone.utc).isoformat() if moment else ""


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or len(value) > MAX_OUTSIDE_TEXT or "\x00" in value:
        raise CaseRefused(f"{name} is not text that can be saved")
    return value


# ---- a case as a row ----------------------------------------------------------------------------------------------

def _case_row(case: Any) -> dict[str, Any]:
    if isinstance(case, RecoveryCase):
        t = case.transaction
        return {
            "kind": "payment", "reference": _text("transaction_id", t.transaction_id),
            "customer_id": _text("customer_id", t.customer_id), **_amount(t.amount),
            "gateway_response": _text("gateway_response", t.gateway_response),
            "customer_name": _text("customer_name", t.customer_name),
            "payment_method": _text("payment_method", t.payment_method), "failed_at": _utc(t.created_at),
        }
    if isinstance(case, CheckoutCase):
        s = case.session
        return {
            "kind": "checkout", "reference": _text("session_id", s.session_id),
            "customer_id": _text("customer_id", s.customer_id), **_amount(s.cart_value),
            "drop_off_stage": _text("drop_off_stage", s.drop_off_stage),
            "device_type": _text("device_type", s.device_type), "minutes_since_dropoff": s.minutes_since_dropoff,
            "session_signal": _text("session_signal", s.session_signal),
        }
    raise CaseRefused("this is not a payment or checkout case")


def _new_case(row: sa.RowMapping) -> Any:
    amount: Any = None if row["amount_paise"] is None else to_rupees(row["amount_paise"])
    if row["kind"] == "payment":
        return RecoveryCase(Transaction(
            row["reference"], row["customer_id"], amount, row["gateway_response"],
            row["customer_name"], row["payment_method"], _iso(row["failed_at"])))
    return CheckoutCase(CheckoutSession(
        row["reference"], row["customer_id"], amount, row["drop_off_stage"],
        row["device_type"], row["minutes_since_dropoff"], row["session_signal"]))


# ---- a step as a row ----------------------------------------------------------------------------------------------

def _step_row(case: Any, entry: Mapping[str, Any], result: dict | None) -> dict[str, Any]:
    """One entry of case.trail as a row of case_steps."""
    row: dict[str, Any] = {"kind": entry["kind"], "turn": entry["turn"],
                           "happened_at": datetime.fromisoformat(entry["time"])}
    if entry["kind"] == "error":
        return {**row, "error_type": entry["error_type"]}
    row["decided_by"] = entry.get("decided_by", "model")       # checkouts do not say it: there the model always decides
    if entry["kind"] == "reasoning":
        return {**row, "reasoning": entry["text"], "reasoning_cut": entry["truncated"]}
    row |= {name: entry.get(name) for name in ("action", "input", "outcome", "reason", "cause", "cause_from")}
    if entry["outcome"] == "executed":
        row["result"] = result if result is not None else {"status": entry["result"]}
    if entry["outcome"] == "pending_approval":
        held = case.approval_flags[-1]
        row["held_paise"] = to_paise(held["amount"] if "amount" in held else held["discount_value"])
    return row


def _put_back(case: Any, row: sa.RowMapping) -> None:
    """Adds one saved step to a case, with what the engine derives from it. The status comes from the case row."""
    if row["kind"] == "decision":
        case.pending_action = None          # nothing is held any more. (SavedCase.decisions has what was decided)
        return
    payment = isinstance(case, RecoveryCase)
    entry: dict[str, Any] = {"kind": row["kind"], "turn": row["turn"], "time": _iso(row["happened_at"])}
    if row["kind"] == "error":
        case.trail.append({**entry, "error_type": row["error_type"]})
        return
    source = {"decided_by": row["decided_by"]} if payment else {}
    if row["kind"] == "reasoning":
        case.trail.append({**entry, "text": row["reasoning"], "truncated": row["reasoning_cut"], **source})
        return
    if row["cause"] is not None:
        source |= {"cause": row["cause"], "cause_from": row["cause_from"]}
    action, args, outcome = row["action"], row["input"], row["outcome"]
    if outcome == "planned":
        return
    if outcome in ("started", "executed"):
        # A started action may have run, so it counts against the limits.
        counter = (_PAYMENT_COUNTERS if payment else _CHECKOUT_COUNTERS).get(action)
        if counter:
            setattr(case, counter, getattr(case, counter) + 1)
    if outcome == "started":
        return
    ran = row["result"] or {}
    status = ran.get("status")
    case.trail.append({**entry, "action": action, "input": args, "outcome": outcome, "reason": row["reason"],
                       "result": status if isinstance(status, str) else None, **source})
    if outcome == "executed":
        case.history.append({"action": action, "result": ran})
    elif outcome == "blocked":
        case.guardrail_blocks.append({"action": action, "input": args, "reason": row["reason"]})
    elif outcome == "pending_approval":
        money = {"amount" if payment else "discount_value": to_rupees(row["held_paise"])}
        case.approval_flags.append({"action": action, "input": args, **money})
        case.pending_action = {"action": action, "input": copy.deepcopy(args)}
        case.history.append({"action": action, "result": {"status": "pending_approval"}, "requires_approval": True})


# ---- saving while a case runs -------------------------------------------------------------------------------------

@dataclass
class CaseRecorder:
    """Saves ONE case while the engine runs it (see engine.Recorder). Each call is one transaction: all or nothing.
    It holds the claim on the case: see the top of this file. A case from the queue pauses for a planned wait and, if it
    is a payment, after each action. Then Paused is raised, which stops the engine."""

    database: sa.Engine
    case_id: int
    case: Any
    _claim: uuid.UUID
    _key_base: uuid.UUID
    _now: Callable[[], Any]
    _how_paid: Callable[[sa.Connection], str]
    from_queue: bool = False
    actions: Any = None                         # razorpay_actions.CaseActions, or None: the actions are simulated
    planned: dict[str, Any] | None = None       # the action that waited, now that its time has come
    limit_read: int | None = None       # the approval limit (rupees) that the last check read. None: not read
    _tries: int = 1
    _trail_saved: int = 0               # entries of case.trail that are already in the database
    _last_position: int = 0             # position of the last saved step
    _started: int | None = None         # position of the action that is running now
    _actions: int = 0                   # actions started so far
    _status: str = "open"               # the status in the database
    _running: str = ""                  # its name
    _stopped: bool = False
    _closed: str = ""                   # why this recorder closed the case before or after an action

    def starting(self, case: Any, turn: int, action: str, args: dict, source: dict[str, str]) -> None:
        wait = args.get("delay_minutes") if self.from_queue and self.planned is None else None
        # Ask Razorpay right before the action. No row is locked meanwhile, and nothing is saved as started yet.
        seen = self.actions.look() if self.actions is not None and wait is None else None
        later = seen is not None and seen.wait_because
        said = f"{action} waits for {wait} minutes" if wait is not None else ""

        def write(db: sa.Connection) -> None:
            nonlocal said
            if self._status != "open":
                raise NotSaved("the saved case is not open, so no action may run")
            self._add_new_steps(db, case, None)
            if self._close_if_paid(db, case, outside=seen is not None and seen.paid_outside):
                return
            if seen is not None and seen.close_because:
                self._close(db, case, "unresolved", seen.close_because)
                return
            now = datetime.now(timezone.utc)
            row = {"kind": "action", "turn": turn, "happened_at": now, "action": action, "input": args, "reason": "",
                   "decided_by": source.get("decided_by", "model"), "cause": source.get("cause"),
                   "cause_from": source.get("cause_from")}
            if wait is not None:
                due = self._now() + timedelta(minutes=wait)
                self._put(db, row | {"outcome": "planned", "due_at": due})
                self._give_back(db, due)
                return
            if later:
                if self._tries >= MAX_TRIES:
                    self._close(db, case, NEEDS_CHECK, f"{later}_{MAX_TRIES}_times_so_nothing_was_done")
                    return
                due = self._now() + timedelta(minutes=WAIT_AFTER_TRY[self._tries - 1])
                self._put(db, row | {"outcome": "planned", "due_at": due})
                self._give_back(db, due, tries=self._tries)
                said = f"{action} waits, because {later.replace('_', ' ')}"
                return
            key = f"{self._key_base.hex}-{self._actions + 1}"
            problem = self.actions.reserve(db, action, key) if self.actions is not None else ""
            if problem:
                self._close(db, case, NEEDS_CHECK, problem)
                return
            self._actions += 1
            self._started = self._put(db, row | {"outcome": "started", "started_at": now, "action_key": key})
            self._running = action

        self._write(case, write)
        self._stop_if_closed()
        if said:
            raise Paused(said)

    def save(self, case: Any, result: dict | None = None) -> None:
        pause = (self.from_queue and result is not None and case.status == "open" and isinstance(case, RecoveryCase))

        outside = self._paid_before_hold(case)

        def write(db: sa.Connection) -> None:
            was_open = self._status == "open"
            self._save_case(db, case, result)
            if was_open and self._close_if_paid(db, case, outside):
                return
            if pause:
                contacted = self.actions is not None and result is not None and result.get("status") == CONTACTED
                self._give_back(db, self._now() + self.actions.wait_after_contact if contacted else self._now())

        self._write(case, write)
        self._stop_if_closed()
        if pause:
            raise Paused("one action done, the next step is in the queue")

    def _paid_before_hold(self, case: Any) -> bool:
        """Only when an action is about to be held: whether the customer paid already. No row is locked meanwhile."""
        about_to_hold = case.status == "pending_approval" and self._status == "open"
        return about_to_hold and self.actions is not None and self.actions.paid_before_a_hold()

    def finish(self, case: Any) -> None:
        """
        The last save of a run. An action that crashed has no result, so a person must check the case. A case from the
        queue never just ends as an error, where nobody would see it: it is tried again later, or a person gets it.
        """
        again: timedelta | None = None
        if self._started is not None:
            problem = self.actions.problem if self.actions is not None else ""
            case.status = NEEDS_CHECK
            case.close_reason = f"{problem}_during_{self._running}" if problem else _unknown_action(self._running)
        elif self.from_queue and case.status == "error":
            problem = next(e["error_type"] for e in reversed(case.trail) if e["kind"] == "error")
            if _ran(case):
                case.status, case.close_reason = NEEDS_CHECK, f"stopped_by_{problem}_after_an_action_ran"
            elif not _is_temporary(problem):
                case.status, case.close_reason = NEEDS_CHECK, case.close_reason or f"stopped_by_{problem}"
            elif self._tries >= MAX_TRIES:
                case.status, case.close_reason = NEEDS_CHECK, f"gemini_failed_{MAX_TRIES}_times_last_{problem}"
            else:
                case.status, case.close_reason = "open", ""
                again = timedelta(minutes=WAIT_AFTER_TRY[self._tries - 1])

        outside = self._paid_before_hold(case)

        def write(db: sa.Connection) -> None:
            was_open = self._status == "open"
            self._save_case(db, case, None)
            if not (was_open and self._close_if_paid(db, case, outside)):
                self._give_back(db, self._now() + again if again else None, tries=self._tries)

        self._write(case, write)

    def postpone(self, case: Any, until: datetime) -> None:
        """The Gemini limit is reached. That is not the fault of this case, so it does not count as a try."""
        if _ran(case):
            case.status, case.close_reason = NEEDS_CHECK, "stopped_by_the_gemini_limit_after_an_action_ran"

        def write(db: sa.Connection) -> None:
            self._save_case(db, case, None)
            if not self._close_if_paid(db, case):
                self._give_back(db, until if case.status == "open" else None, tries=self._tries - 1)

        self._write(case, write)

    def _close_if_paid(self, db: sa.Connection, case: Any, outside: bool = False) -> bool:
        """If a paid event came in the meantime, close the case in this transaction. An action that ran keeps its
        result in the history. `outside`: Razorpay just said that the order itself was paid."""
        how = self._how_paid(db)
        if outside:
            how = "both" if how in ("link", "both") else "outside"
        if not how:
            return False
        self._close(db, case, *_status_when_paid(
            how, self._running if self._started is not None else None, recovered=case.status == "resolved"))
        return True

    def _close(self, db: sa.Connection, case: Any, status: str, reason: str) -> None:
        case.status, case.close_reason = status, reason
        db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
            status=status, close_reason=reason, claimed_by=None, claim_ends_at=None, next_run_at=None,
            updated_at=sa.func.now()))
        self._status, self._closed = status, reason

    def _stop_if_closed(self) -> None:
        if self._closed:
            raise Paused(f"nothing more runs: {self._closed.replace('_', ' ')}")

    def _save_case(self, db: sa.Connection, case: Any, result: dict | None) -> None:
        self._add_new_steps(db, case, result)
        db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
            status=case.status, close_reason=case.close_reason, updated_at=sa.func.now()))
        self._status = case.status

    def _give_back(self, db: sa.Connection, next_run_at: Any, tries: int = 0) -> None:
        """Give the claim back. In the same transaction, an open case gets its next job."""
        db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
            claimed_by=None, claim_ends_at=None, next_run_at=next_run_at, tries=tries))

    def _put(self, db: sa.Connection, row: dict[str, Any]) -> int:
        """Save one step, and return its position. An action that waited keeps the place it was planned in."""
        if self.planned is not None and row["kind"] == "action":
            position, self.planned = self.planned["position"], None
            saved = db.execute(sa.update(case_steps).where(
                case_steps.c.case_id == self.case_id, case_steps.c.position == position,
                case_steps.c.outcome == "planned").values(**row))
            if saved.rowcount != 1:
                raise NotSaved("the planned action is not there any more")
            return position
        self._last_position += 1
        db.execute(sa.insert(case_steps).values(case_id=self.case_id, position=self._last_position, **row))
        return self._last_position

    def _add_new_steps(self, db: sa.Connection, case: Any, result: dict | None) -> None:
        for entry in case.trail[self._trail_saved:]:
            row = _step_row(case, entry, result)
            if entry["kind"] == "action" and entry["outcome"] == "executed":
                if self._started is None:
                    raise NotSaved("an action ran that was not saved first")
                saved = db.execute(sa.update(case_steps).where(
                    case_steps.c.case_id == self.case_id, case_steps.c.position == self._started,
                    case_steps.c.outcome == "started").values(**row))
                if saved.rowcount != 1:
                    raise NotSaved("the action that ran is not the one that was saved")
                self._started = None
            else:
                if row.get("outcome") == "pending_approval":
                    row["valid_until"] = self._now() + timedelta(hours=APPROVE_WITHIN_HOURS)
                    limit = self.limit_read if isinstance(case, RecoveryCase) else DISCOUNT_VALUE_APPROVAL_THRESHOLD
                    row["held_because"] = LIMIT_NOT_READ if limit is None else ABOVE_THE_LIMIT
                    row["held_limit_paise"] = None if limit is None else int(limit * PAISE)
                self._put(db, row)
            self._trail_saved += 1

    def _write(self, case: Any, work: Any) -> None:
        if case is not self.case:
            raise NotSaved("a recorder saves one case: create a new one")
        if self._stopped:
            raise NotSaved("saving failed earlier in this run, so nothing more may run")
        try:
            with self.database.begin() as db:
                now = db.execute(sa.select(cases.c.status, cases.c.claimed_by).where(
                    cases.c.id == self.case_id).with_for_update()).one()        # locked until this is saved
                if now.claimed_by != self._claim:
                    raise NotSaved("this program no longer holds the case, so nothing more may run")
                if now.status != self._status:
                    raise NotSaved("the saved case was changed by somebody else, so nothing more may run")
                db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
                    claim_ends_at=claim_end(self._now)))
                work(db)
        except Exception as problem:
            self._stopped = True        # the counters above may be ahead of the database now
            raise _not_saved(problem) from None


def claim_end(now: Callable[[], Any]) -> Any:
    return now() + timedelta(seconds=CLAIM_SECONDS)


def _ran(case: Any) -> bool:
    return any(entry.get("outcome") == "executed" for entry in case.trail)


def _is_temporary(error_type: str) -> bool:
    """Gemini is busy, down or too slow. A wrong key or a wrong request would only fail again."""
    code = error_type.removeprefix("model_api_error_")
    return error_type in ("timeout", "network_error") or code in ("408", "429") or (len(code) == 3 and code[0] == "5")


def _unknown_action(action: str) -> str:
    return f"stopped_during_{action}_so_check_if_it_ran"


def _status_when_paid(how: str, unknown_action: str | None, recovered: bool = False) -> tuple[str, str]:
    """(status, close reason) of a paid case. `how`: "outside" BharpAI, through our own "link", or "both". Where the
    customer may have paid twice, a person checks."""
    if how == "both" or (how == "outside" and recovered):
        return NEEDS_CHECK, DOUBLE
    if how == "link":
        return "resolved", PAID_BY_LINK
    if unknown_action is not None:
        return NEEDS_CHECK, f"paid_outside_bharpai_but_{_unknown_action(unknown_action)}"
    return PAID, "paid_outside_bharpai"


def _same_ids(db: sa.Connection, *ids: str | None) -> set[str]:
    """These payment or order ids, and the ids that a failure ties to them: its payment and its order."""
    given = {one for one in ids if one is not None}         # "no order" is never the same order
    failed = razorpay_events
    rows = db.execute(sa.select(failed.c.payment_id, failed.c.order_id).where(
        failed.c.event_type == FAILED_EVENT, sa.or_(failed.c.payment_id.in_(given), failed.c.order_id.in_(given))))
    return given | {one for row in rows for one in row if one is not None}


def is_paid(db: sa.Connection, reference: str) -> bool:
    """Whether any saved Razorpay event says that this payment or order was authorized, captured or paid."""
    ids, events = _same_ids(db, reference), razorpay_events
    return bool(db.scalar(sa.select(sa.exists().where(
        events.c.event_type.in_(PAID_EVENTS), sa.or_(events.c.payment_id.in_(ids), events.c.order_id.in_(ids))))))


def how_paid(db: sa.Connection, case_id: int, source: str, reference: str) -> str:
    """ "" (not paid, as far as we know), "outside", "link" or "both". Only Razorpay cases have events and links."""
    if source != RAZORPAY:
        return ""
    link = db.scalar(sa.select(payment_links.c.id).where(
        payment_links.c.case_id == case_id, payment_links.c.state == "paid")) is not None
    outside = is_paid(db, reference)
    return "both" if link and outside else "link" if link else "outside" if outside else ""


def close_paid(db: sa.Connection, payment_id: str | None, order_id: str | None) -> str:
    """Close every Razorpay case of this payment or order, and say what was done."""
    found = db.scalars(sa.select(cases.c.id).where(
        cases.c.source == RAZORPAY, cases.c.kind == "payment",
        cases.c.reference.in_(_same_ids(db, payment_id, order_id))).order_by(cases.c.id)).all()
    done = [close_if_paid(db, case_id) for case_id in found]
    return (f"paid. {len(done)} cases, {done.count(PAID)} closed now, {done.count('held')} left to the worker that "
            "holds them")


def close_if_paid(db: sa.Connection, case_id: int) -> str:
    """
    Close this case if it was paid. Returns its new status, or "held" or "unchanged". A case that a worker holds now is
    left to that worker: it asks the same before the next action and after a running one, and closes the case itself.
    """
    row = db.execute(sa.select(cases).where(cases.c.id == case_id).with_for_update()).mappings().one()
    how = how_paid(db, case_id, row["source"], row["reference"])
    if row["status"] == PAID and how == "link" and row["close_reason"] != PAID_SAYS_A_PERSON:
        how = "both"                    # Razorpay said "paid" when it was asked, and that left no event
    if not how or (row["status"] == PAID and how == "outside") or (row["status"] == "resolved" and how != "both"):
        return "unchanged"
    if row["status"] == "open" and row["claimed_by"] is not None:
        return "held"
    unknown = db.scalar(sa.select(case_steps.c.action).where(
        case_steps.c.case_id == case_id, case_steps.c.outcome == "started"))
    status, reason = _status_when_paid(how, unknown)
    db.execute(sa.update(cases).where(cases.c.id == case_id).values(
        status=status, close_reason=reason, next_run_at=None, claimed_by=None, claim_ends_at=None,
        updated_at=sa.func.now()))
    return status


def _paid_question(case_id: int, source: str, reference: str) -> Callable[[sa.Connection], str]:
    """What a recorder asks before and after each action."""
    return lambda db: how_paid(db, case_id, source, reference)


STOPPED_BETWEEN = "stopped_after_an_action_ran_so_check_what_is_left"
APPROVAL_TOO_OLD = "the_approval_was_not_used_in_time_so_nothing_was_done"
NOT_THE_APPROVED_ACTION = "the_planned_action_is_not_the_approved_one_so_nothing_was_done"
STOPPED_TOO_OFTEN = f"stopped_{MAX_TRIES}_times_before_an_action"


def _not_saved(problem: Exception) -> NotSaved:
    """Only the kind of problem: a database error repeats the whole row, with customer data in it."""
    if isinstance(problem, NotSaved):
        return problem
    return NotSaved(f"the database did not save ({type(problem).__name__})")


# ---- the store ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SavedCase:
    """`unfinished` is an action that was started and has no saved result: it may or may not have run.
    `planned` is an action that waits for its time: it has not run. `decisions` is what a person decided, oldest first.
    `events` is the news from Razorpay about this case, oldest first: every failed payment of its order, and our
    link."""

    id: int
    case: Any
    unfinished: dict[str, Any] | None
    planned: dict[str, Any] | None = None
    events: tuple[dict[str, Any], ...] = ()
    decisions: tuple[dict[str, Any], ...] = ()


class CaseStore:
    def __init__(self, database: sa.Engine, clock: Callable[[], datetime] | None = None, razorpay: Any = None) -> None:
        """Without `clock`, the clock of the database is used, so the clocks of two computers do not matter. Tests hand
        over a clock of their own. `razorpay` (razorpay_actions.Razorpay) switches the Razorpay test mode on: new cases
        from Razorpay get that mode. Without it, everything is simulated."""
        self.database, self._clock, self.razorpay = database, clock, razorpay

    def now(self) -> Any:
        if self._clock is None:
            return sa.func.clock_timestamp()
        return sa.literal(self._clock(), sa.DateTime(timezone=True))

    def check(self) -> None:
        """Raises DatabaseNotSetUp, with what to do, if the database does not answer or is not up to date."""
        try:
            with self.database.begin() as db:
                db.execute(sa.select(razorpay_events.c.repeats).limit(1))           # from the newest migration
        except sa.exc.OperationalError:
            raise DatabaseNotSetUp("PostgreSQL did not answer at DATABASE_URL. Is it running?") from None
        except sa.exc.ProgrammingError:
            raise DatabaseNotSetUp("The tables are missing or old. Run: python -m alembic upgrade head") from None

    def receive(self, case: Any, source: str, in_rupees: bool = True, mode: str = SIMULATED) -> int:
        """
        Save a NEW case with its first job. Raises like `create`. A case whose amount cannot be used, or is not in
        rupees, is saved too, as `needs_check`: no action ever runs on it.
        """
        return self._insert(case, source, None, in_rupees, mode)[0]

    def create(self, case: Any, source: str) -> CaseRecorder:
        """
        Save a NEW case and claim it, before any work on it. `source` says who sent the event: the same outside id from
        the same source is the same event. Raises SameEvent, DifferentContent, CaseRefused or NotSaved: then nothing
        may run.
        """
        claim = uuid.uuid4()
        case_id, key_base = self._insert(case, source, claim)
        paid = _paid_question(case_id, source, _case_row(case)["reference"])
        return CaseRecorder(self.database, case_id, case, claim, key_base, self.now, paid)

    def _insert(self, case: Any, source: str, claim: uuid.UUID | None, in_rupees: bool = True,
                mode: str = SIMULATED) -> tuple[int, uuid.UUID]:
        """With a claim, the case is held. Without one, it gets its first job."""
        if not isinstance(source, str) or not re.fullmatch(r"[a-z0-9_]{1,50}", source):
            raise CaseRefused("the source must be a short name: small letters, digits and _")
        if case.status != "open" or case.trail or case.history:
            raise CaseRefused("only a new, open case can be started")
        row = _case_row(case) | {"source": source}
        if not in_rupees and row["amount_problem"] is None:         # every limit is in rupees
            row |= {"amount_paise": None, "amount_problem": "not_in_rupees"}
        problem = row["amount_problem"]
        if problem and claim:
            raise CaseRefused(f"the amount cannot be used: {problem}")
        state: dict[str, Any] = {"status": "open", "close_reason": ""}
        if problem:
            state = {"status": NEEDS_CHECK, "close_reason": f"the_amount_is_{problem}_so_nothing_was_tried"}
        elif claim:
            state |= {"claimed_by": claim, "claim_ends_at": claim_end(self.now), "tries": 1}
        else:
            state |= {"next_run_at": self.now()}
        try:
            with self.database.begin() as db:
                # If another program is saving the same event now, this waits for it, and then adds nothing.
                new = db.execute(insert(cases).values(mode=mode, **state, **row).on_conflict_do_nothing(
                    constraint="one_case_per_event").returning(cases.c.id, cases.c.key_base)).one_or_none()
                if new is None:
                    old = db.execute(sa.select(cases).where(
                        *(cases.c[name] == row[name] for name in ("source", "kind", "reference")))).mappings().one()
        except Exception as problem:
            raise _not_saved(problem) from None
        if new is None:
            changed = [name for name, value in row.items() if old[name] != value]
            raise DifferentContent(old["id"], changed) if changed else SameEvent(old["id"])
        return new.id, new.key_base

    def claim(self, case_id: int) -> CaseRecorder | None:
        """
        Take the job of this case (`recorder.case`). None: there is nothing to run, because it is closed, it is not due
        yet, another program holds it, or it now needs a person. KeyError if there is no such case.
        """
        with self.database.begin() as db:
            if db.scalar(sa.select(cases.c.id).where(cases.c.id == case_id)) is None:
                raise KeyError(case_id)
        return self._take(cases.c.id == case_id)[1]

    def claim_next(self) -> CaseRecorder | None:
        """Take the job that is due the longest, or a case whose program crashed. None: there is none now."""
        while True:
            found, recorder = self._take(sa.true(), skip_locked=True)
            if recorder is not None or not found:
                return recorder             # (a case that was given to a person is not a job: look for the next one)

    def _take(self, which: Any, skip_locked: bool = False) -> tuple[bool, CaseRecorder | None]:
        """(was there a job, the claimed case). No recorder although there was a job: a person must look at the case."""
        claim = uuid.uuid4()
        due = sa.func.coalesce(cases.c.claim_ends_at, cases.c.next_run_at)
        modes = [SIMULATED] if self.razorpay is None else [SIMULATED, RAZORPAY_TEST]
        try:
            with self.database.begin() as db:
                # The row stays locked until the claim is saved. Another worker skips it and takes the next job.
                row = db.execute(sa.select(cases).where(which, cases.c.status == sa.literal_column("'open'"),
                                                        cases.c.mode.in_(modes), due <= self.now())
                                 .order_by(due, cases.c.id).limit(1)
                                 .with_for_update(skip_locked=skip_locked)).mappings().one_or_none()
                if row is None:
                    return False, None
                saved, steps = self._read(db, row)
                crashed = row["claimed_by"] is not None         # a pause gives the claim back, a crash does not
                status, reason = NEEDS_CHECK, ""
                if how := how_paid(db, row["id"], row["source"], row["reference"]):
                    status, reason = _status_when_paid(how, saved.unfinished["action"] if saved.unfinished else None)
                elif saved.unfinished is not None:
                    reason = _unknown_action(saved.unfinished["action"])
                elif crashed and _ran(saved.case):
                    reason = STOPPED_BETWEEN
                elif row["tries"] >= MAX_TRIES:
                    reason = STOPPED_TOO_OFTEN
                elif saved.planned is not None and saved.planned["approved_by"] is not None:
                    reason = self._problem_with_approval(db, steps, saved.planned)
                change = ({"status": status, "close_reason": reason, "claimed_by": None, "claim_ends_at": None}
                          if reason else {"claimed_by": claim, "claim_ends_at": claim_end(self.now),
                                          "tries": row["tries"] + 1})
                db.execute(sa.update(cases).where(cases.c.id == row["id"]).values(
                    updated_at=sa.func.now(), next_run_at=None, **change))
        except Exception as problem:
            raise _not_saved(problem) from None
        if reason:
            return True, None
        return True, CaseRecorder(
            self.database, row["id"], saved.case, claim, row["key_base"], self.now,
            _paid_question(row["id"], row["source"], row["reference"]), from_queue=True,
            actions=self.razorpay.for_case(self, row) if row["mode"] == RAZORPAY_TEST else None,
            planned=saved.planned, _tries=row["tries"] + 1, _trail_saved=len(saved.case.trail),
            _last_position=len(steps), _actions=sum(step["started_at"] is not None for step in steps))

    def _problem_with_approval(self, db: sa.Connection, steps: Sequence[sa.RowMapping], planned: dict[str, Any]) -> str:
        """Why an approved action must not run, or "". It must be exactly the held one, and the approval not too old."""
        at = {step["position"]: step for step in steps}
        decision = at[planned["approved_by"]]
        held = at.get(decision["decides"])
        if decision["outcome"] != "approved" or held is None or any(
                held[name] != planned[name] for name in ("action", "input", "turn")):
            return NOT_THE_APPROVED_ACTION
        until = planned["valid_until"]
        if until is None or db.scalar(sa.select(sa.literal(until) <= self.now())):
            return APPROVAL_TOO_OLD
        return ""

    def load(self, case_id: int) -> SavedCase:
        """The case with its full history. KeyError if there is none."""
        with self.database.begin() as db:
            row = db.execute(sa.select(cases).where(cases.c.id == case_id)).mappings().one_or_none()
            if row is None:
                raise KeyError(case_id)
            return self._read(db, row)[0]

    @staticmethod
    def _read(db: sa.Connection, row: sa.RowMapping) -> tuple[SavedCase, Sequence[sa.RowMapping]]:
        """(the case with its history, its rows in case_steps)."""
        steps = db.execute(sa.select(case_steps).where(case_steps.c.case_id == row["id"])
                           .order_by(case_steps.c.position)).mappings().all()
        case, unfinished, planned = _new_case(row), None, None
        for step in steps:
            _put_back(case, step)
            if step["outcome"] == "started":
                unfinished = {"action": step["action"], "input": step["input"], "action_key": step["action_key"],
                              "started_at": _iso(step["started_at"])}
            if step["outcome"] == "planned":
                planned = {name: step[name] for name in ("action", "input", "position", "turn", "due_at", "cause",
                                                         "cause_from", "decided_by", "approved_by", "valid_until")}
        case.status, case.close_reason = row["status"], row["close_reason"]
        shown = [razorpay_events.c[name] for name in ("event_type", "payment_id", "reason", "happened_at")]
        events = db.execute(sa.select(*shown).where(razorpay_events.c.case_id == row["id"])
                            .order_by(razorpay_events.c.id)).mappings().all() if row["source"] == RAZORPAY else []
        decided = tuple({"decision": step["outcome"], "note": step["reason"], "time": _iso(step["happened_at"]),
                         "held_step": step["decides"]} for step in steps if step["kind"] == "decision")
        return SavedCase(row["id"], case, unfinished, planned, tuple(dict(e) for e in events), decided), steps

    def waiting_for_a_person(self) -> list[int]:
        """The ids of the cases that are held, escalated or need a check, oldest first."""
        with self.database.begin() as db:
            return list(db.scalars(sa.select(cases.c.id).where(cases.c.status.in_(
                [sa.literal_column(f"'{s}'") for s in WAITING])).order_by(cases.c.created_at, cases.c.id)))

    def waiting(self) -> list[dict[str, Any]]:
        """The same cases, with what a person needs to know: id, kind, reference, amount, status and reason."""
        place = sa.select(case_steps.c.case_id, sa.func.max(case_steps.c.position).label("position")).where(
            case_steps.c.outcome.in_(("executed", "pending_approval"))).group_by(case_steps.c.case_id).subquery()
        last = sa.select(case_steps.c.case_id, case_steps.c.action, case_steps.c.input,
                         case_steps.c.held_because).join(place, sa.and_(
            place.c.case_id == case_steps.c.case_id, place.c.position == case_steps.c.position)).subquery()
        with self.database.begin() as db:
            rows = db.execute(sa.select(cases, last.c.action, last.c.input, last.c.held_because).outerjoin(
                last, last.c.case_id == cases.c.id).where(cases.c.status.in_(
                    [sa.literal_column(f"'{s}'") for s in WAITING])).order_by(
                cases.c.created_at, cases.c.id)).mappings().all()
        found = []
        for row in rows:
            reason = row["close_reason"].replace("_", " ")
            if row["status"] == "pending_approval":
                reason = f"{row['action']} {row['input']} is held and has not run"
                if row["held_because"] == LIMIT_NOT_READ:
                    reason += ", because the approval limit could not be read"
            elif row["status"] == "escalated" and row["input"]:
                reason = row["input"].get("reason") or reason
            found.append({"id": row["id"], "kind": row["kind"], "reference": row["reference"], "status": row["status"],
                          "amount": None if row["amount_paise"] is None else to_rupees(row["amount_paise"]),
                          "reason": reason})
        return found

    def waiting_for_razorpay_mode(self) -> int:
        """How many cases can only go on in a worker that runs in Razorpay test mode."""
        with self.database.begin() as db:
            return db.scalar(sa.select(sa.func.count()).where(
                cases.c.status == "open", cases.c.mode == RAZORPAY_TEST)) or 0

    def still_open(self) -> tuple[int, datetime | None]:
        """(how many cases are not finished, when the next one is due)."""
        with self.database.begin() as db:
            count, first = db.execute(sa.select(sa.func.count(), sa.func.min(cases.c.next_run_at)).where(
                cases.c.status == "open")).one()
        return count, first
