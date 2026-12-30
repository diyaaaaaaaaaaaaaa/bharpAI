"""
Saves cases and their steps in PostgreSQL, and loads them again. It decides nothing: the engine, the rules and the
limits do not import this file, and they work the same without a database.

  store = CaseStore(connect())         reads DATABASE_URL
  recorder = store.create(case, source)   a new case is saved, and claimed, before any work starts
  recorder = store.claim(case_id)      take over a saved case that nobody works on, if that is safe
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

A claim that ran out can be taken over. If an action has no result, or some actions already ran, the case is not run
again: it becomes `needs_check`, for a person. Only a case on which no action ever started runs again.

Never saved: API keys, prompts, the messages sent to Gemini. Error messages never repeat what is in a row.
"""
import copy
import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from case_tables import WAITING, case_steps, cases
from checkout_trigger import CheckoutCase, CheckoutSession
from engine import NotSaved
from limits import valid_amount
from models import RecoveryCase, Transaction

PAISE = 100
CONNECT_SECONDS, STATEMENT_MS, LOCK_MS = 5, 10_000, 5_000      # a stuck database must not hang a run
MAX_OUTSIDE_TEXT = 2_000          # longest field from outside; the database checks it too

# How long a claim lasts without a save. It only sets how soon a crashed case can be taken over, not what is safe.
CLAIM_SECONDS = 600
NEEDS_CHECK = "needs_check"

# Which counter of a case each action moves. They are counted from the steps, so the two can never disagree.
_PAYMENT_COUNTERS = {"retry_payment": "attempts_made", "send_recovery_message": "messages_sent",
                     "offer_alt_method": "alt_method_offers"}
_CHECKOUT_COUNTERS = {"send_cart_reminder": "reminders_sent", "offer_discount_code": "discounts_offered",
                      "send_retarget_ad": "ads_sent"}


class DatabaseNotSetUp(Exception):
    """DATABASE_URL is missing or is not a PostgreSQL address."""


class CaseRefused(ValueError):
    """The case cannot be saved exactly as it is, so it is not started. The message never repeats the bad value."""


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
            "customer_id": _text("customer_id", t.customer_id), "amount_paise": to_paise(t.amount),
            "gateway_response": _text("gateway_response", t.gateway_response),
            "customer_name": _text("customer_name", t.customer_name),
            "payment_method": _text("payment_method", t.payment_method), "failed_at": _utc(t.created_at),
        }
    if isinstance(case, CheckoutCase):
        s = case.session
        return {
            "kind": "checkout", "reference": _text("session_id", s.session_id),
            "customer_id": _text("customer_id", s.customer_id), "amount_paise": to_paise(s.cart_value),
            "drop_off_stage": _text("drop_off_stage", s.drop_off_stage),
            "device_type": _text("device_type", s.device_type), "minutes_since_dropoff": s.minutes_since_dropoff,
            "session_signal": _text("session_signal", s.session_signal),
        }
    raise CaseRefused("this is not a payment or checkout case")


def _new_case(row: sa.RowMapping) -> Any:
    if row["kind"] == "payment":
        return RecoveryCase(Transaction(
            row["reference"], row["customer_id"], to_rupees(row["amount_paise"]), row["gateway_response"],
            row["customer_name"], row["payment_method"], _iso(row["failed_at"])))
    return CheckoutCase(CheckoutSession(
        row["reference"], row["customer_id"], to_rupees(row["amount_paise"]), row["drop_off_stage"],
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
    It holds the claim on the case: see the top of this file."""

    database: sa.Engine
    case_id: int
    case: Any
    _claim: uuid.UUID
    _key_base: uuid.UUID
    _trail_saved: int = 0               # entries of case.trail that are already in the database
    _last_position: int = 0             # position of the last saved step
    _started: int | None = None         # position of the action that is running now
    _actions: int = 0                   # actions started so far. A case is only claimed when this is 0
    _status: str = "open"               # the status in the database
    _running: str = ""                  # its name
    _stopped: bool = False

    def starting(self, case: Any, turn: int, action: str, args: dict, source: dict[str, str]) -> None:
        def write(db: sa.Connection) -> None:
            if self._status != "open":
                raise NotSaved("the saved case is not open, so no action may run")
            self._add_new_steps(db, case, None)
            self._last_position += 1
            self._actions += 1
            now = datetime.now(timezone.utc)
            db.execute(sa.insert(case_steps).values(
                case_id=self.case_id, position=self._last_position, kind="action", turn=turn, happened_at=now,
                started_at=now, action_key=f"{self._key_base.hex}-{self._actions}",
                action=action, input=args, outcome="started", reason="",
                decided_by=source.get("decided_by", "model"), cause=source.get("cause"),
                cause_from=source.get("cause_from")))
            self._started, self._running = self._last_position, action

        self._write(case, write)

    def save(self, case: Any, result: dict | None = None) -> None:
        def write(db: sa.Connection) -> None:
            self._add_new_steps(db, case, result)
            db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
                status=case.status, close_reason=case.close_reason, updated_at=sa.func.now()))
            self._status = case.status

        self._write(case, write)

    def finish(self, case: Any) -> None:
        """The last save of a run. An action that crashed has no result, so a person must check the case."""
        if self._started is not None:
            case.status, case.close_reason = NEEDS_CHECK, _unknown_action(self._running)
        self.save(case)
        self._write(case, lambda db: db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
            claimed_by=None, claim_ends_at=None)))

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
                self._last_position += 1
                db.execute(sa.insert(case_steps).values(case_id=self.case_id, position=self._last_position, **row))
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
                db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(claim_ends_at=_claim_end()))
                work(db)
        except Exception as problem:
            self._stopped = True        # the counters above may be ahead of the database now
            raise _not_saved(problem) from None


def _claim_end() -> Any:
    """By the clock of the database, so the clocks of two computers do not matter."""
    return sa.func.clock_timestamp() + timedelta(seconds=CLAIM_SECONDS)


def _unknown_action(action: str) -> str:
    return f"stopped_during_{action}_so_check_if_it_ran"


STOPPED_BETWEEN = "stopped_after_an_action_ran_so_check_what_is_left"


def _not_saved(problem: Exception) -> NotSaved:
    """Only the kind of problem: a database error repeats the whole row, with customer data in it."""
    if isinstance(problem, NotSaved):
        return problem
    return NotSaved(f"the database did not save ({type(problem).__name__})")


# ---- the store ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SavedCase:
    """`unfinished` is an action that was started and has no saved result: it may or may not have run."""

    id: int
    case: Any
    unfinished: dict[str, Any] | None


class CaseStore:
    def __init__(self, database: sa.Engine) -> None:
        self.database = database

    def create(self, case: Any, source: str) -> CaseRecorder:
        """
        Save a NEW case and claim it, before any work on it. `source` says who sent the event: the same outside id from
        the same source is the same event. Raises SameEvent, DifferentContent, CaseRefused or NotSaved: then nothing
        may run.
        """
        if not isinstance(source, str) or not re.fullmatch(r"[a-z0-9_]{1,50}", source):
            raise CaseRefused("the source must be a short name: small letters, digits and _")
        if case.status != "open" or case.trail or case.history:
            raise CaseRefused("only a new, open case can be started")
        row, claim = _case_row(case) | {"source": source}, uuid.uuid4()
        try:
            with self.database.begin() as db:
                # If another program is saving the same event now, this waits for it, and then adds nothing.
                new = db.execute(insert(cases).values(
                    status="open", close_reason="", claimed_by=claim, claim_ends_at=_claim_end(), **row,
                ).on_conflict_do_nothing(constraint="one_case_per_event").returning(
                    cases.c.id, cases.c.key_base)).one_or_none()
                if new is None:
                    old = db.execute(sa.select(cases).where(
                        *(cases.c[name] == row[name] for name in ("source", "kind", "reference")))).mappings().one()
        except Exception as problem:
            raise _not_saved(problem) from None
        if new is None:
            changed = [name for name, value in row.items() if old[name] != value]
            raise DifferentContent(old["id"], changed) if changed else SameEvent(old["id"])
        return CaseRecorder(self.database, new.id, case, claim, new.key_base)

    def claim(self, case_id: int) -> CaseRecorder | None:
        """
        Take over a saved case, to run it from the start (`recorder.case`). None: there is nothing to run, because it is
        closed, another program holds it, or it now needs a person. KeyError if there is no such case.
        """
        claim = uuid.uuid4()
        try:
            with self.database.begin() as db:
                row = db.execute(sa.select(cases, (cases.c.claim_ends_at > sa.func.clock_timestamp()).label("held"))
                                 .where(cases.c.id == case_id).with_for_update()).mappings().one_or_none()
                if row is None:
                    raise KeyError(case_id)
                if row["status"] != "open" or row["held"]:
                    return None
                saved, steps = self._read(db, row)
                reason = ""
                if saved.unfinished is not None:
                    reason = _unknown_action(saved.unfinished["action"])
                elif any(entry.get("outcome") == "executed" for entry in saved.case.trail):
                    reason = STOPPED_BETWEEN
                change = ({"status": NEEDS_CHECK, "close_reason": reason, "claimed_by": None, "claim_ends_at": None}
                          if reason else {"claimed_by": claim, "claim_ends_at": _claim_end()})
                db.execute(sa.update(cases).where(cases.c.id == case_id).values(updated_at=sa.func.now(), **change))
        except KeyError:
            raise
        except Exception as problem:
            raise _not_saved(problem) from None
        if reason:
            return None
        return CaseRecorder(self.database, case_id, saved.case, claim, row["key_base"],
                            _trail_saved=len(saved.case.trail), _last_position=steps)

    def load(self, case_id: int) -> SavedCase:
        """The case with its full history. KeyError if there is none."""
        with self.database.begin() as db:
            row = db.execute(sa.select(cases).where(cases.c.id == case_id)).mappings().one_or_none()
            if row is None:
                raise KeyError(case_id)
            return self._read(db, row)[0]

    @staticmethod
    def _read(db: sa.Connection, row: sa.RowMapping) -> tuple[SavedCase, int]:
        """(the case with its history, how many steps it has)."""
        steps = db.execute(sa.select(case_steps).where(case_steps.c.case_id == row["id"])
                           .order_by(case_steps.c.position)).mappings().all()
        case, unfinished = _new_case(row), None
        for step in steps:
            _put_back(case, step)
            if step["outcome"] == "started":
                unfinished = {"action": step["action"], "input": step["input"], "action_key": step["action_key"],
                              "started_at": _iso(step["started_at"])}
        case.status, case.close_reason = row["status"], row["close_reason"]
        return SavedCase(row["id"], case, unfinished), len(steps)

    def waiting_for_a_person(self) -> list[int]:
        """The ids of the cases that are held, escalated or need a check, oldest first."""
        with self.database.begin() as db:
            return list(db.scalars(sa.select(cases.c.id).where(cases.c.status.in_(
                [sa.literal_column(f"'{s}'") for s in WAITING])).order_by(cases.c.created_at, cases.c.id)))
