"""
What an allowed payment action does in Razorpay TEST MODE. The rules, the limits and the approval hold come first and
are the same as in the simulation. Nothing here decides whether an action may run.

  before every action   ask Razorpay for the real status (`look`). Paid: the case closes. Unknown: nothing runs, and it
                        is tried again later. After five tries a person gets the case
  retry_payment         the first one makes the payment link and saves a message with it. Later ones only ask for the
                        status, so they never contact the customer
  send_recovery_message, offer_alt_method
                        save a message with the same link. The link is made if there is none yet
  escalate_to_human, mark_unresolved
                        close the case. The link is then cancelled (`tidy_next`)

One case has at most one link, and the database checks that. A failed payment cannot simply be charged again: the
customer has to pay again, and the link is how. Making a link is not a recovery. The case is recovered only when
Razorpay says that the link was paid: in an event, or when it is asked.

The link row is saved before the link is made, together with the action that makes it. The key of that action is the
reference id at Razorpay, which Razorpay accepts only once. So after a timeout or a crash the link can be looked up, and
a second one can never be made.

Nothing is ever sent. The messages are only saved in the table `outbox`.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import sqlalchemy as sa

import tools
from case_store import (
    CONTACTED,
    MAX_TRIES,
    NEEDS_CHECK,
    PAID,
    WAIT_AFTER_TRY,
    CaseStore,
    claim_end,
    close_if_paid,
)
from case_tables import cases, outbox, payment_links, razorpay_events
from engine import NotSaved
from messages import BUSINESS_NAME, TEMPLATES, Template, fill
from razorpay_api import LINK_HOSTS, Link, NoAnswer, RazorpayApi, Refused

# Razorpay allows 30 links per test account. Links made by hand in the dashboard count there too, but not here.
MAX_TEST_LINKS = 25
LIMIT_REACHED = f"the_limit_of_{MAX_TEST_LINKS}_test_links_is_reached_so_nothing_was_done"
_LINK_LOCK = 7_305_001                      # any fixed number: two programs never count the links at the same time

CONTACTS = ("retry_payment", "send_recovery_message", "offer_alt_method")
RETRY_CHANNEL, RETRY_TEMPLATE = "sms", "PAY_TRY_AGAIN"
OFFER_CHANNEL = "sms"
_METHODS = {"upi": "UPI", "card": "a card", "netbanking": "netbanking", "wallet": "a wallet", "emi": "EMI"}
_PAID, _RUNNING = ("authorized", "captured", "refunded"), ("created", "authorized")
_SOME_LINK = "https://rzp.io/rzp/xxxxxxxxxxxx"              # only to check a message before anything is made

ENDED = ("resolved", PAID, "unresolved", "escalated")
LOOK_PAUSES = (0, 2, 5)                     # seconds to wait before each look for a link that may have been made


class LinkProblem(Exception):
    """No link can be used now. The message is a short label."""


@dataclass(frozen=True)
class Seen:
    """What Razorpay said right before an action. All empty: not paid, so the action may run."""

    paid_outside: bool = False
    wait_because: str = ""
    close_because: str = ""


# ---- the links we made --------------------------------------------------------------------------------------------

def links_made(db: sa.Connection) -> int:
    """Links that exist or may exist. Only one that Razorpay refused does not count."""
    return db.scalar(sa.select(sa.func.count()).where(payment_links.c.state != "refused")) or 0


def reserve_link(db: sa.Connection, store: CaseStore, reference: str, paise: int, case_id: int | None) -> bool:
    """Save a link that will be made now. False: the limit is reached."""
    db.execute(sa.select(sa.func.pg_advisory_xact_lock(_LINK_LOCK)))
    if links_made(db) >= MAX_TEST_LINKS:
        return False
    # Nobody tidies it up while the program that makes it may still be at work.
    db.execute(sa.insert(payment_links).values(
        case_id=case_id, reference=reference, amount_paise=paise, look_at=claim_end(store.now)))
    return True


def find_our_link(db: sa.Connection, event: sa.RowMapping) -> sa.RowMapping | None:
    """The link of ours that this event is about: by its id, by our reference, or by the order of the link."""
    links = payment_links.c
    known = [links.link_id == event["link_id"]] if event["link_id"] else []
    known += [links.reference == event["link_reference"]] if event["link_reference"] else []
    known += [links.order_id == event["order_id"]] if event["order_id"] else []
    return db.execute(sa.select(payment_links).where(sa.or_(*known)).order_by(links.id).limit(1)
                      ).mappings().one_or_none() if known else None


def save_link(db: sa.Connection, store: CaseStore, row: Any, **new: Any) -> str:
    """Save what is new about a link. If it was paid, its case is recovered. The case is always locked first, as
    everywhere, so two programs never wait for each other."""
    if row["case_id"] is not None:
        db.execute(sa.select(cases.c.id).where(cases.c.id == row["case_id"]).with_for_update())
    if new.get("state") not in (None, "paid"):          # paid is final
        new["state"] = sa.case((payment_links.c.state == "paid", "paid"), else_=new["state"])
    db.execute(sa.update(payment_links).where(payment_links.c.id == row["id"]).values(
        **{name: value for name, value in new.items() if value is not None}, look_at=store.now(), looks=0))
    if new.get("state") == "paid" and row["case_id"] is not None:
        return close_if_paid(db, row["case_id"])
    return ""


def link_news(link: Link) -> dict[str, Any]:
    """A link from Razorpay as columns. A part payment cannot happen: our links do not allow it."""
    if link.status == "partially_paid":
        raise NoAnswer("the link was paid in part")
    return {"state": link.status, "link_id": link.id, "url": link.url, "order_id": link.order_id}


def make_link(api: RazorpayApi, reference: str, paise: int, pause: Callable[[float], None] = time.sleep) -> Link:
    """
    Make one link. If Razorpay does not answer, look for it by its reference before anything else. Only if Razorpay says
    that there is none is it asked once more, with the SAME reference: Razorpay takes a reference only once.
    Refused: there is no link. NoAnswer: there may be one.
    """
    unclear = False
    for _ in range(2):
        refused: Refused | None = None
        try:
            return api.make_link(reference, paise, f"Payment to {BUSINESS_NAME}")
        except Refused as problem:
            refused = problem               # this may also mean that the reference is taken: by our own first try
        except NoAnswer:
            unclear = True
        for seconds in LOOK_PAUSES:
            pause(seconds)
            try:
                found = api.find_link(reference)
            except (NoAnswer, Refused):
                raise NoAnswer("the link could not be looked up") from None
            if found is not None:
                if found.amount_paise != paise:
                    raise NoAnswer("the link has another amount")
                return found
        if refused is not None:
            raise NoAnswer("nobody knows if there is a link") if unclear else refused
    raise NoAnswer("nobody knows if there is a link")


# ---- the actions of one case --------------------------------------------------------------------------------------

@dataclass
class CaseActions:
    """What the actions of ONE case do. case_store.CaseRecorder calls `look` and `reserve`, in this order, right before
    an action is saved as started. The engine calls `prepare` and `execute`."""

    store: CaseStore
    api: RazorpayApi
    pause: Callable[[float], None]
    wait_after_contact: timedelta
    case_id: int
    reference: str                  # the order id, or the payment id if there is no order
    amount_paise: int
    problem: str = ""               # why an action stopped, if we know more than "it stopped"
    _key: str = ""
    _new_link: bool = False

    def paid_before_a_hold(self) -> bool:
        """A held action waits for a person, so nobody would look at the link that this case has already. Look once now:
        saves a paid link, and says if the order was paid another way. Without an answer the hold stays, and Razorpay is
        asked again before an approved action runs."""
        return self._link() is not None and self.look().paid_outside

    def look(self) -> Seen:
        """Ask Razorpay for the real status. No database row is locked meanwhile."""
        link, unknown = self._link(), Seen(wait_because="the_razorpay_status_could_not_be_read")
        try:
            status, receipt = "", ""
            if self.reference.startswith("order_"):
                status, receipt = self.api.order(self.reference)
                payments = self.api.payments_of(self.reference)
            else:
                payments = [self.api.payment(self.reference)]
        except (NoAnswer, Refused):
            return unknown
        outside = status == "paid" or any(one in _PAID for one in payments)
        try:
            through_link = self._look_at_link(link) if link is not None and link["link_id"] else []
        except (NoAnswer, Refused):
            return Seen(paid_outside=True) if outside else unknown
        if outside:
            return Seen(paid_outside=True)
        if any(one in _RUNNING for one in payments + through_link):
            return Seen(wait_because="a_payment_was_still_running")
        if other := self._made_by_our_link(receipt):
            return Seen(close_because=f"it_was_a_try_through_the_payment_link_of_case_{other}")
        return Seen()

    def _look_at_link(self, link: sa.RowMapping) -> list[str]:
        """Save the state of our link. Returns the statuses of the payments that were tried through it."""
        found = self.api.link(link["link_id"])
        payments = self.api.payments_of(found.order_id) if found.order_id and found.status != "paid" else []
        news = link_news(found) | ({"state": "paid"} if "captured" in payments else {})
        with self.store.database.begin() as db:
            save_link(db, self.store, link, **news)
        return payments

    def _made_by_our_link(self, receipt: str) -> int | None:
        """The case whose link has this receipt. The events are checked first (razorpay_events.py). This is a net below
        that, for a failed payment that did not say which link it came through."""
        if not receipt:
            return None
        with self.store.database.begin() as db:
            found = db.execute(sa.select(payment_links).where(
                payment_links.c.reference == receipt, payment_links.c.case_id != self.case_id)).mappings().one_or_none()
            if found is None:
                return None
            save_link(db, self.store, found, order_id=self.reference)
            db.execute(sa.update(razorpay_events).where(razorpay_events.c.case_id == self.case_id).values(
                case_id=found["case_id"]))
            return found["case_id"]

    def reserve(self, db: sa.Connection, action: str, key: str) -> str:
        """In the transaction that saves the action as started: save the link that it will make. Returns why the action
        must not run, or ""."""
        self._key, self._new_link = key, False
        if action not in CONTACTS:
            return ""
        state = db.scalar(sa.select(payment_links.c.state).where(payment_links.c.case_id == self.case_id))
        if state is None:
            self._new_link = reserve_link(db, self.store, key, self.amount_paise, self.case_id)
            return "" if self._new_link else LIMIT_REACHED
        if state != "created" and action != "retry_payment":
            return f"our_payment_link_is_{state}_so_no_message_was_saved"
        return ""

    def prepare(self, case: Any, name: str, args: dict) -> dict:
        """Check the message before anything is made. The real link is not known yet."""
        if name in CONTACTS:
            _message(case, name, args, _SOME_LINK)
        return args

    def execute(self, name: str, args: dict, case: Any) -> dict:
        if name not in CONTACTS:
            return tools.execute_tool(name, args, case)     # these two only close the case
        if name == "retry_payment" and not self._new_link:
            return {"status": "still_not_paid", "delay_minutes": args["delay_minutes"]}
        url = self._make() if self._new_link else self._link_url()
        channel, message = _message(case, name, args, url)
        with self.store.database.begin() as db:
            db.execute(sa.insert(outbox).values(
                case_id=self.case_id, action_key=self._key, action=name, channel=channel, message=message))
        return {**args, "status": CONTACTED, "channel": channel, "message": message}

    def _make(self) -> str:
        row = self._link()
        assert row is not None
        try:
            link = make_link(self.api, self._key, self.amount_paise, self.pause)
            news = link_news(link)
        except Refused:
            self.problem = "razorpay_refused_to_make_the_payment_link"
            news = {"state": "refused"}
        except NoAnswer:
            self.problem = "razorpay_did_not_say_if_the_payment_link_was_made"
            raise LinkProblem(self.problem) from None
        with self.store.database.begin() as db:
            save_link(db, self.store, row, **news)
        if news["state"] == "refused":
            raise LinkProblem(self.problem)
        return news["url"]

    def _link(self) -> sa.RowMapping | None:
        with self.store.database.begin() as db:
            return db.execute(sa.select(payment_links).where(
                payment_links.c.case_id == self.case_id)).mappings().one_or_none()

    def _link_url(self) -> str:
        row = self._link()
        assert row is not None and row["url"]
        return row["url"]


def _message(case: Any, action: str, args: dict, url: str) -> tuple[str, str]:
    """(channel, text). The approved wording of messages.py. An offer names the methods, but the link shows every method
    of the account: Razorpay can only limit them when a link is made, and one link serves every message of a case."""
    template, channel = TEMPLATES[RETRY_TEMPLATE], RETRY_CHANNEL
    if action == "send_recovery_message":
        template, channel = TEMPLATES[args["template_id"]], args["channel"]
    elif action == "offer_alt_method":
        names = [_METHODS[one] for one in args["methods"]]
        some = " or ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
        template = Template("PAY_OFFER", "payment", (OFFER_CHANNEL,), "Your payment to {business} did not go through. "
                            f"You can pay with {some} here: {{link}}", "")
        channel = OFFER_CHANNEL
    return channel, fill(template, channel, business=BUSINESS_NAME, link=url, amount=case.transaction.amount,
                         link_hosts=LINK_HOSTS)


# ---- for the worker -----------------------------------------------------------------------------------------------

class Razorpay:
    """Razorpay test mode. Give it to a CaseStore to switch it on."""

    def __init__(self, api: RazorpayApi, minutes_after_contact: int,
                 pause: Callable[[float], None] = time.sleep) -> None:
        self.api, self._pause, self._wait = api, pause, timedelta(minutes=minutes_after_contact)

    def for_case(self, store: CaseStore, row: sa.RowMapping) -> CaseActions:
        return CaseActions(store, self.api, self._pause, self._wait, row["id"], row["reference"], row["amount_paise"])

    def tidy_next(self, store: CaseStore) -> str | None:
        """
        Do one thing that is left to do with a link, and say what. None: nothing is left now.
          the case has ended, or the customer paid another way    cancel the link
          nobody knows if the link was made                       look it up
        If Razorpay does not answer, it is tried again later, for as long as it takes.
        """
        links, over = payment_links.c, sa.or_(
            cases.c.id.is_(None), cases.c.status.in_(ENDED),
            sa.and_(cases.c.status == NEEDS_CHECK, cases.c.close_reason.startswith("paid_outside")))
        try:
            with store.database.begin() as db:
                row = db.execute(sa.select(payment_links).outerjoin(cases, cases.c.id == links.case_id).where(
                    links.look_at <= store.now(),
                    sa.or_(links.state == "creating", sa.and_(links.state == "created", over)))
                    .order_by(links.look_at, links.id).limit(1)
                    .with_for_update(of=payment_links, skip_locked=True)).mappings().one_or_none()
                if row is None:
                    return None
                # Set the next time first. So another worker, or a crash, never makes this a fast endless loop.
                again = WAIT_AFTER_TRY[min(row["looks"], len(WAIT_AFTER_TRY) - 1)]
                db.execute(sa.update(payment_links).where(links.id == row["id"]).values(
                    looks=links.looks + 1, look_at=store.now() + timedelta(minutes=again)))
            return f"link {row['id']}: " + (
                self._look_up(store, row) if row["state"] == "creating" else self._cancel(store, row))
        except Exception as problem:
            raise NotSaved(f"a link was not tidied up ({type(problem).__name__})") from None

    def _look_up(self, store: CaseStore, row: sa.RowMapping) -> str:
        try:
            found = self.api.find_link(row["reference"])
            news = link_news(found) if found is not None else {"state": "not_found"}
        except (NoAnswer, Refused):
            return "Razorpay could not say if it was made. It is asked again later"
        if found is None and row["looks"] + 1 < MAX_TRIES:
            return "it is not there. Razorpay is asked again later"
        with store.database.begin() as db:
            save_link(db, store, row, **news)
        return "it was made" if found is not None else "it was never made"

    def _cancel(self, store: CaseStore, row: sa.RowMapping) -> str:
        try:
            try:
                link = self.api.cancel_link(row["link_id"])
            except Refused:                 # perhaps it was paid in this moment, or is cancelled already
                link = self.api.link(row["link_id"])
            news = link_news(link)
        except (NoAnswer, Refused):
            return "it could not be cancelled. It is tried again later"
        if link.status == "created":
            return "it is not cancelled yet. It is tried again later"
        with store.database.begin() as db:
            save_link(db, store, row, **news)
        return f"it is {link.status}"
