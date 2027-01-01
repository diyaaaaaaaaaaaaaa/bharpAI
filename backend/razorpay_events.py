"""
Razorpay events. webhooks.py checks and saves them, the worker handles them. Nothing here calls Razorpay.

One order is one case. A new failed payment of an order that has a case is added to the history of that case, and starts
nothing. Without an order id, the payment is the case.
News about one of our own payment links belongs to the case of that link: a failed try never makes a new case, and a
paid link means that the case is recovered.

  read_event     take the few fields we need out of a body whose signature was already checked
  save_event     save them, once. The same event, or the same news about the same payment, is saved only once. Its
                 row counts the repeats, for a person to read (case_timeline.py). Nothing else uses the count
  handle_next    (worker) turn the oldest saved event into a case, or close the cases of a payment that was paid

Never saved: card details, email, phone number, UPI ID, names, notes, and the body itself. An error text is cleaned of
all of these first. For a paid event only the ids and the time are saved.

error_code, error_source and error_step are saved for a person to read (case_story.py). They are not a part of the case,
so no rule reads them and the AI never sees them.

Events can come late, twice or in the wrong order. So "was it paid?" is never remembered in one place only: the store
asks the saved events again before every action (case_store.is_paid). A late failure can therefore never reopen a case.
"""
import json
import re
import unicodedata
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from audit_log import log_event
from case_store import (
    FAILED_EVENT,
    PAID_EVENTS,
    RAZORPAY,
    RAZORPAY_TEST,
    SIMULATED,
    CaseRefused,
    CaseStore,
    DifferentContent,
    SameEvent,
    close_paid,
    is_paid,
)
from case_tables import razorpay_events as events
from engine import NotSaved
from models import RecoveryCase, Transaction
from razorpay_actions import find_our_link, save_link
from razorpay_reasons import gateway_text

MAX_DESCRIPTION = 500
SAVE_MS = 3_000                 # Razorpay waits 5 seconds for the answer, then it counts as failed
_LARGEST = 2 ** 63 - 1          # the largest amount the database can hold
_EVENT_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
_PAYMENT_ID, _ORDER_ID = re.compile(r"pay_[A-Za-z0-9]{1,90}"), re.compile(r"order_[A-Za-z0-9]{1,90}")
LINK_EVENT = "payment_link.paid"
_LINK_ID = re.compile(r"plink_[A-Za-z0-9]{1,90}")
_REFERENCE = re.compile(r"[0-9a-f]{32}-[0-9]{1,4}")             # the key of one of our actions
_CODE = re.compile(r"[a-z][a-z0-9_]{0,99}")
_ANY_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,99}")           # error_code is in capitals, such as GATEWAY_ERROR
_MORE_ABOUT_THE_ERROR = ("error_code", "error_source", "error_step")
_METHODS = {"card": "Card", "netbanking": "Netbanking", "wallet": "Wallet", "upi": "UPI", "emi": "EMI",
            "cardless_emi": "Cardless EMI", "paylater": "Pay Later"}


class BadEvent(ValueError):
    """The body is not a Razorpay event. The message never repeats what was in it."""


class EventIdReused(Exception):
    """This event id is already saved, for other news. Nothing was changed."""


# ---- reading ------------------------------------------------------------------------------------------------------

_LINK = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_ADDRESS = re.compile(r"[^\s@<>(),;:]+\s?@\s?[^\s@<>(),;:]+")          # an email or a UPI ID
_NUMBER = re.compile(r"\+?\(?\d(?:[\s().\-/*xX]{0,3}\d){3,}")          # four digits or more: a card, phone or account


def clean_text(text: Any, private: Mapping[str, Any]) -> str | None:
    """The text without links, addresses, long numbers, and the private values that came with the same payment."""
    if not isinstance(text, str):
        return None
    if len(text) > 4 * MAX_DESCRIPTION:                             # cut between two words, never inside an address
        text = text[:4 * MAX_DESCRIPTION].rpartition(" ")[0]
    plain = unicodedata.normalize("NFKC", text)
    plain = "".join(" " if c.isspace() else c for c in plain if c.isspace() or unicodedata.category(c)[0] != "C")
    known = {word for value in private.values() if isinstance(value, str)
             for whole in [unicodedata.normalize("NFKC", value).strip()] for word in (whole, *whole.split())}
    for word in sorted((w for w in known if len(w) >= 3), key=len, reverse=True):
        plain = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", "[removed]", plain, flags=re.IGNORECASE)
    for pattern in (_LINK, _ADDRESS, _NUMBER):
        plain = pattern.sub("[removed]", plain)
    return " ".join(plain.split())[:MAX_DESCRIPTION] or None


def _object(value: Any, *path: str) -> Mapping[str, Any]:
    for name in path:
        value = value.get(name) if isinstance(value, dict) else None
    return value if isinstance(value, dict) else {}


def _match(pattern: re.Pattern[str], value: Any) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _time(value: Any) -> datetime | None:
    """Razorpay's times are seconds since 1970."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 32_503_680_000:         # (year 3000)
        return None
    return datetime.fromtimestamp(value, timezone.utc)


def read_event(body: bytes, event_id: str | None) -> dict[str, Any] | None:
    """
    The row to save. None: news we do not use, such as a refund. Call it only after the signature was checked.
    `event_id` comes from a header, and Razorpay does not sign headers. So it only helps to find repeats.
    """
    try:
        event = json.loads(body)
    except (ValueError, RecursionError):
        raise BadEvent("the body is not JSON") from None
    if not isinstance(event, dict) or not isinstance(event.get("event"), str):
        raise BadEvent("the body is not an event")
    kind = event["event"]
    if kind not in (FAILED_EVENT, LINK_EVENT, *PAID_EVENTS):
        return None
    if _match(_EVENT_ID, event_id) is None:
        raise BadEvent("the event id is missing or unusable")
    payment = _object(event, "payload", "payment", "entity")
    order = _object(event, "payload", "order", "entity")
    link = _object(event, "payload", "payment_link", "entity")
    row = {"event_id": event_id, "event_type": kind, "payment_id": _match(_PAYMENT_ID, payment.get("id")),
           "order_id": _match(_ORDER_ID, payment.get("order_id")) or _match(_ORDER_ID, order.get("id")),
           "happened_at": _time(event.get("created_at")), **_our_link(payment, link)}
    if row["payment_id"] is None and (kind == FAILED_EVENT or row["order_id"] is None):
        raise BadEvent("the event has no usable payment id")
    if kind != FAILED_EVENT:
        return row
    # Only to clean the text below. None of these is saved.
    card, upi = _object(payment, "card"), _object(payment, "upi")
    private = {"email": payment.get("email"), "contact": payment.get("contact"), "vpa": payment.get("vpa"),
               "upi": upi.get("vpa"), "name": card.get("name"), "last4": card.get("last4"), "iin": card.get("iin")}
    amount, currency, method = payment.get("amount"), payment.get("currency"), payment.get("method")

    def label(pattern: re.Pattern[str], name: str) -> str | None:
        """A field that is one word. None if it has another shape, or repeats something private."""
        word = _match(pattern, payment.get(name))
        return word if word is not None and clean_text(word, private) == word else None

    description = clean_text(payment.get("error_description"), private)
    return row | {
        "amount_paise": amount if type(amount) is int and abs(amount) <= _LARGEST else None,
        "currency": currency if isinstance(currency, str) and re.fullmatch("[A-Z]{3}", currency) else None,
        "payment_method": _METHODS.get(method, "") if isinstance(method, str) else "",
        "reason": label(_CODE, "error_reason"), "description": description,
        **{name: label(_ANY_CODE, name) for name in _MORE_ABOUT_THE_ERROR},
        "failed_at": _time(payment.get("created_at"))}


def _our_link(payment: Mapping[str, Any], link: Mapping[str, Any]) -> dict[str, str | None]:
    """
    What may say that this is about one of our links. Only text in the exact shape of a link id or of our own keys is
    taken. A payment through a link has the link in its description, as "#" and the id, and carries the notes we gave.
    """
    said = payment.get("description")
    return {"link_id": _match(_LINK_ID, link.get("id")) or _match(
                _LINK_ID, "plink_" + said[1:] if isinstance(said, str) and re.fullmatch("#[A-Za-z0-9]{14}", said)
                else None),
            "link_reference": _match(_REFERENCE, link.get("reference_id")) or _match(
                _REFERENCE, _object(payment, "notes").get("bharpai"))}


# ---- saving -------------------------------------------------------------------------------------------------------

def save_event(database: sa.Engine, row: Mapping[str, Any]) -> bool:
    """True: saved now. False: it was already there, and only its repeats were counted. EventIdReused, or NotSaved."""
    try:
        with database.begin() as db:
            db.execute(sa.text(f"SET LOCAL statement_timeout = {SAVE_MS}"))
            db.execute(sa.text(f"SET LOCAL lock_timeout = {SAVE_MS}"))
            # If the same event is being saved now, this waits for it, and then adds nothing.
            if db.scalar(insert(events).values(**row).on_conflict_do_nothing().returning(events.c.id)) is not None:
                return True
            old = db.execute(sa.select(events.c.event_type, events.c.payment_id, events.c.order_id).where(
                events.c.event_id == row["event_id"])).one_or_none()
            reused = old is not None and tuple(old) != (row["event_type"], row["payment_id"], row["order_id"])
            if not reused:
                # Without a row of this event id, the same news about the same payment came under another one.
                same = events.c.event_id == row["event_id"] if old is not None else sa.and_(
                    events.c.payment_id == row["payment_id"], events.c.event_type == row["event_type"])
                db.execute(sa.update(events).where(same).values(
                    repeats=events.c.repeats + 1, last_repeat_at=sa.func.clock_timestamp()))
    except Exception as problem:
        raise NotSaved(f"the event was not saved ({type(problem).__name__})") from None
    if reused:
        raise EventIdReused
    return False


# ---- handling (the worker) ----------------------------------------------------------------------------------------

def handle_next(store: CaseStore) -> str | None:
    """Handle the oldest event that nobody handled yet, and say what was done. None: there is none."""
    try:
        with store.database.begin() as db:
            # Locked until it is marked as handled. Another worker takes the next one. After a crash it is simply
            # handled again: a case that is already there is not made twice.
            event = db.execute(sa.select(events).where(events.c.handled_at.is_(None)).order_by(events.c.id).limit(1)
                               .with_for_update(skip_locked=True)).mappings().one_or_none()
            if event is None:
                return None
            case_id: int | None = None
            link = find_our_link(db, event)
            if link is not None:
                case_id, outcome = link["case_id"], _through_our_link(db, store, event, link)
            elif event["event_type"] == FAILED_EVENT:
                case_id, outcome = _new_case(db, store, event)
            else:
                outcome = close_paid(db, event["payment_id"], event["order_id"])
            db.execute(sa.update(events).where(events.c.id == event["id"]).values(
                handled_at=sa.func.now(), outcome=outcome, case_id=case_id))
    except NotSaved:
        raise
    except Exception as problem:
        raise NotSaved(f"an event was not handled ({type(problem).__name__})") from None
    about = event["payment_id"] or event["order_id"]
    log_event(about, "razorpay_event", {"type": event["event_type"], "outcome": outcome})
    return f"{event['event_type']} {about}: {outcome}"


def _through_our_link(db: sa.Connection, store: CaseStore, event: sa.RowMapping, link: sa.RowMapping) -> str:
    whose = f"our link of case {link['case_id']}" if link["case_id"] is not None else "our test link"
    known = {"order_id": event["order_id"], "link_id": link["link_id"] or event["link_id"]}
    if event["event_type"] == FAILED_EVENT:
        save_link(db, store, link, **known)
        return f"a failed try through {whose}. No new case"
    if event["event_type"] == "payment.authorized":         # the money is not ours before it is captured
        save_link(db, store, link, **known)
        return f"a payment through {whose} was authorized. It is not confirmed yet"
    now = save_link(db, store, link, state="paid", **known)
    return f"{whose} was paid" + (f" ({now})" if now else "")


def _new_case(db: sa.Connection, store: CaseStore, event: sa.RowMapping) -> tuple[int | None, str]:
    """(the case it belongs to, what was done)."""
    reference = event["order_id"] or event["payment_id"]
    if is_paid(db, reference):
        return None, "already paid, so no case was made"
    paise, failed_at = event["amount_paise"], event["failed_at"]
    amount: Any = None if paise is None else paise / 100            # (without one, the case goes to a person)
    case = RecoveryCase(Transaction(
        transaction_id=reference, customer_id="", amount=amount,
        gateway_response=gateway_text(event["reason"], event["description"]),
        payment_method=event["payment_method"], created_at=failed_at.isoformat() if failed_at else ""))
    try:
        case_id = store.receive(case, RAZORPAY, in_rupees=event["currency"] == "INR",
                                mode=RAZORPAY_TEST if store.razorpay is not None else SIMULATED)
    except (SameEvent, DifferentContent) as same:
        return same.case_id, f"case {same.case_id} was already there. The failure is in its history and starts nothing"
    except CaseRefused as problem:
        return None, f"no case was made: {problem}"
    return case_id, f"case {case_id} was made"
