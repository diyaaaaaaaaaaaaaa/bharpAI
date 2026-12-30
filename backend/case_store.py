"""
Saves cases and their steps in PostgreSQL, and loads them again. It decides nothing: the engine, the rules and the
limits do not import this file, and they work the same without a database.

  store = CaseStore(connect())         reads DATABASE_URL
  recorder = store.create(case)        the case is saved before any work starts
  ...                                  the engine calls recorder.starting() before each action and recorder.save() after
  store.load(case_id)                  the case with its full history

It fails closed. Every problem while saving raises engine.NotSaved, which stops the run, so no further action runs.
An action is saved as `started` before it runs. If the program stops before the result is saved, it stays `started`:
nobody knows whether it ran, and that is never read as a failure.

Never saved: API keys, prompts, the messages sent to Gemini. Error messages never repeat what is in a row.
"""
import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import sqlalchemy as sa

from case_tables import WAITING, case_steps, cases
from checkout_trigger import CheckoutCase, CheckoutSession
from engine import NotSaved
from limits import valid_amount
from models import RecoveryCase, Transaction

PAISE = 100
CONNECT_SECONDS, STATEMENT_MS, LOCK_MS = 5, 10_000, 5_000      # a stuck database must not hang a run
MAX_OUTSIDE_TEXT = 2_000          # longest field from outside; the database checks it too

# Which counter of a case each action moves. They are counted from the steps, so the two can never disagree.
_PAYMENT_COUNTERS = {"retry_payment": "attempts_made", "send_recovery_message": "messages_sent",
                     "offer_alt_method": "alt_method_offers"}
_CHECKOUT_COUNTERS = {"send_cart_reminder": "reminders_sent", "offer_discount_code": "discounts_offered",
                      "send_retarget_ad": "ads_sent"}


class DatabaseNotSetUp(Exception):
    """DATABASE_URL is missing or is not a PostgreSQL address."""


class CaseRefused(ValueError):
    """The case cannot be saved exactly as it is, so it is not started. The message never repeats the bad value."""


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
    """Saves ONE case while the engine runs it (see engine.Recorder). Each call is one transaction: all or nothing."""

    database: sa.Engine
    case_id: int
    _case: Any
    _trail_saved: int = 0               # entries of case.trail that are already in the database
    _last_position: int = 0             # position of the last saved step
    _started: int | None = None         # position of the action that is running now
    _stopped: bool = False

    def starting(self, case: Any, turn: int, action: str, args: dict, source: dict[str, str]) -> None:
        def write(db: sa.Connection) -> None:
            status = db.scalar(sa.select(cases.c.status).where(cases.c.id == self.case_id).with_for_update())
            if status != "open":
                raise NotSaved("the saved case is not open, so no action may run")
            self._add_new_steps(db, case, None)
            self._last_position += 1
            now = datetime.now(timezone.utc)
            db.execute(sa.insert(case_steps).values(
                case_id=self.case_id, position=self._last_position, kind="action", turn=turn, happened_at=now,
                started_at=now, action=action, input=args, outcome="started", reason="",
                decided_by=source.get("decided_by", "model"), cause=source.get("cause"),
                cause_from=source.get("cause_from")))
            self._started = self._last_position

        self._write(case, write)

    def save(self, case: Any, result: dict | None = None) -> None:
        def write(db: sa.Connection) -> None:
            self._add_new_steps(db, case, result)
            db.execute(sa.update(cases).where(cases.c.id == self.case_id).values(
                status=case.status, close_reason=case.close_reason, updated_at=sa.func.now()))

        self._write(case, write)

    def _add_new_steps(self, db: sa.Connection, case: Any, result: dict | None) -> None:
        for entry in case.trail[self._trail_saved:]:
            row = _step_row(case, entry, result)
            if entry["kind"] == "action" and entry["outcome"] == "executed":
                if self._started is None:
                    raise NotSaved("an action ran that was not saved first")
                db.execute(sa.update(case_steps).where(
                    case_steps.c.case_id == self.case_id, case_steps.c.position == self._started).values(**row))
                self._started = None
            else:
                self._last_position += 1
                db.execute(sa.insert(case_steps).values(case_id=self.case_id, position=self._last_position, **row))
            self._trail_saved += 1

    def _write(self, case: Any, work: Any) -> None:
        if case is not self._case:
            raise NotSaved("a recorder saves one case: create a new one")
        if self._stopped:
            raise NotSaved("saving failed earlier in this run, so nothing more may run")
        try:
            with self.database.begin() as db:
                work(db)
        except Exception as problem:
            self._stopped = True        # the counters above may be ahead of the database now
            raise _not_saved(problem) from None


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

    def create(self, case: Any) -> CaseRecorder:
        """Save a NEW case, before any work on it. Raises CaseRefused or NotSaved, and then nothing may run."""
        if case.status != "open" or case.trail or case.history:
            raise CaseRefused("only a new, open case can be started")
        row = _case_row(case)
        try:
            with self.database.begin() as db:
                case_id = db.execute(sa.insert(cases).values(status="open", close_reason="", **row)
                                     .returning(cases.c.id)).scalar_one()
        except Exception as problem:
            raise _not_saved(problem) from None
        return CaseRecorder(self.database, case_id, case)

    def load(self, case_id: int) -> SavedCase:
        """The case with its full history. KeyError if there is none."""
        with self.database.begin() as db:
            row = db.execute(sa.select(cases).where(cases.c.id == case_id)).mappings().one_or_none()
            if row is None:
                raise KeyError(case_id)
            steps = db.execute(sa.select(case_steps).where(case_steps.c.case_id == case_id)
                               .order_by(case_steps.c.position)).mappings().all()
        case, unfinished = _new_case(row), None
        for step in steps:
            _put_back(case, step)
            if step["outcome"] == "started":
                unfinished = {"action": step["action"], "input": step["input"], "started_at": _iso(step["started_at"])}
        case.status, case.close_reason = row["status"], row["close_reason"]
        return SavedCase(case_id, case, unfinished)

    def waiting_for_a_person(self) -> list[int]:
        """The ids of the held and escalated cases, oldest first."""
        with self.database.begin() as db:
            return list(db.scalars(sa.select(cases.c.id).where(cases.c.status.in_(
                [sa.literal_column(f"'{s}'") for s in WAITING])).order_by(cases.c.created_at, cases.c.id)))
