"""
Talks to Razorpay, in TEST MODE only: reads the status of orders, payments and links, and makes, finds and cancels
payment links. It also makes the orders of the test shop (local_shop.py). It decides nothing and saves nothing (see
razorpay_actions.py).

  settings()      reads the environment. The simulated mode is the default. Razorpay needs PAYMENT_ACTIONS=razorpay_test
                  and a key that starts with rzp_test_. A live key, or anything else, stops the program.
  RazorpayApi     one method per question. The keys are never printed, saved or put into an error

Two kinds of problem, and the difference matters:
  Refused     Razorpay answered "no", so nothing was done
  NoAnswer    a timeout, a broken connection, a server error, too many requests, or an answer we cannot read. After
              making something, this means UNKNOWN, never "it failed"
"""
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from limits import MAX_LINK_LENGTH

ADDRESS = "https://api.razorpay.com/v1"
LINK_HOSTS = frozenset({"rzp.io"})              # where Razorpay's short links live
TIMEOUT = httpx.Timeout(10, connect=5)

SIMULATED, RAZORPAY_TEST = "simulated", "razorpay_test"
ACTIONS_NAME, WAIT_NAME = "PAYMENT_ACTIONS", "MINUTES_AFTER_CONTACT"
KEY_NAME, KEY_SECRET_NAME = "RAZORPAY_TEST_KEY_ID", "RAZORPAY_TEST_KEY_SECRET"
EXAMPLE_KEY, EXAMPLE_KEY_SECRET = "rzp_test_made-up-example", "made-up-test-key-secret"     # from .env.example
WAIT_AFTER_CONTACT = 24 * 60                    # minutes. The setting MINUTES_AFTER_CONTACT changes it
LONGEST_WAIT = 30 * 24 * 60

_TEST_KEY = re.compile(r"rzp_test_[A-Za-z0-9]{4,60}")
_LINK_ID, _ORDER_ID = re.compile(r"plink_[A-Za-z0-9]{1,90}"), re.compile(r"order_[A-Za-z0-9]{1,90}")


class SettingsRefused(Exception):
    """The settings are not safe, so the program does not start. The message never repeats a key."""


class Refused(Exception):
    """Razorpay answered that it did not do it. `said` is Razorpay's own text: never save or print it unclean."""

    def __init__(self, status: int, said: str = "") -> None:
        super().__init__(f"Razorpay answered {status}")
        self.status, self.said = status, said


class NoAnswer(Exception):
    """Nobody knows. The message only says what kind of problem it was."""


@dataclass(frozen=True)
class Settings:
    mode: str = SIMULATED
    minutes_after_contact: int = WAIT_AFTER_CONTACT
    key: str = field(default="", repr=False)
    secret: str = field(default="", repr=False)


@dataclass(frozen=True)
class Link:
    id: str
    reference: str
    url: str
    status: str                 # created, partially_paid, paid, cancelled or expired
    amount_paise: int
    order_id: str | None        # the link has an order of its own


def read_keys(environ: Mapping[str, str] | None = None) -> tuple[str, str]:
    """(key, secret), or SettingsRefused."""
    environ = os.environ if environ is None else environ
    key, secret = environ.get(KEY_NAME, "").strip(), environ.get(KEY_SECRET_NAME, "").strip()
    if not key or not secret:
        raise SettingsRefused(f"{KEY_NAME} and {KEY_SECRET_NAME} are not both set (see .env.example)")
    if not _TEST_KEY.fullmatch(key):
        raise SettingsRefused(f"{KEY_NAME} is not a usable test key. Only keys that start with rzp_test_ are accepted, "
                              "never a live key, and not the made-up example")
    if secret == EXAMPLE_KEY_SECRET or not secret.isascii() or any(c.isspace() for c in secret):
        raise SettingsRefused(f"{KEY_SECRET_NAME} is not usable (it may still be the made-up example)")
    return key, secret


def settings(environ: Mapping[str, str] | None = None) -> Settings:
    """What the worker may do. A wrong value stops the program: it is never read as something else."""
    environ = os.environ if environ is None else environ
    mode = environ.get(ACTIONS_NAME, "").strip() or SIMULATED
    if mode not in (SIMULATED, RAZORPAY_TEST):
        raise SettingsRefused(f"{ACTIONS_NAME} must be {SIMULATED} or {RAZORPAY_TEST}")
    wait = environ.get(WAIT_NAME, "").strip() or str(WAIT_AFTER_CONTACT)
    if not re.fullmatch(r"[0-9]{1,6}", wait) or not 1 <= int(wait) <= LONGEST_WAIT:
        raise SettingsRefused(f"{WAIT_NAME} must be a whole number of minutes from 1 to {LONGEST_WAIT}")
    if mode == SIMULATED:
        key = environ.get(KEY_NAME, "").strip()
        if key and not key.startswith("rzp_test_"):
            raise SettingsRefused(f"{KEY_NAME} does not start with rzp_test_. Remove it: a live key must never be here")
        return Settings(minutes_after_contact=int(wait))
    return Settings(mode, int(wait), *read_keys(environ))


class RazorpayApi:
    def __init__(self, key: str, secret: str, transport: httpx.BaseTransport | None = None) -> None:
        """`transport` is for the tests: a fake Razorpay."""
        if not _TEST_KEY.fullmatch(key):
            raise SettingsRefused("only a test key may be used")
        self._http = httpx.Client(auth=httpx.BasicAuth(key, secret), timeout=TIMEOUT, transport=transport)

    def order(self, order_id: str) -> tuple[str, str]:
        """(status, receipt). For the order of a payment link, the receipt seems to be the reference of the link."""
        found = self._ask("GET", f"/orders/{order_id}")
        status, receipt = found.get("status"), found.get("receipt")
        if found.get("id") != order_id or status not in ("created", "attempted", "paid"):
            raise NoAnswer("the order could not be read")
        return status, receipt if isinstance(receipt, str) else ""

    def payments_of(self, order_id: str) -> list[str]:
        """The status of every payment of this order."""
        items = self._ask("GET", f"/orders/{order_id}/payments").get("items")
        if not isinstance(items, list):
            raise NoAnswer("the payments could not be read")
        return [_payment_status(item, "order_id", order_id) for item in items]

    def payment(self, payment_id: str) -> str:
        return _payment_status(self._ask("GET", f"/payments/{payment_id}"), "id", payment_id)

    def make_order(self, receipt: str, amount_paise: int) -> str:
        """The id of a new order. Only the test shop makes orders. BharpAI never does."""
        return _new_order(self._ask("POST", "/orders", {
            "amount": amount_paise, "currency": "INR", "receipt": receipt}), receipt, amount_paise)

    def find_order(self, receipt: str, amount_paise: int) -> str | None:
        """The id of the order with this receipt. None: Razorpay has none now."""
        found = self._ask("GET", "/orders", query={"receipt": receipt}).get("items")
        if not isinstance(found, list):
            raise NoAnswer("the orders could not be read")
        mine = [item for item in found if isinstance(item, dict) and item.get("receipt") == receipt]
        return _new_order(mine[0], receipt, amount_paise) if mine else None

    def make_link(self, reference: str, amount_paise: int, description: str) -> Link:
        """Razorpay sends nothing to anybody: no SMS, no email, no reminder. It gets no customer details from us."""
        return _link(self._ask("POST", "/payment_links", {
            "amount": amount_paise, "currency": "INR", "accept_partial": False, "description": description,
            "reference_id": reference, "notify": {"sms": False, "email": False}, "reminder_enable": False,
            "notes": {"bharpai": reference}}), reference=reference, amount_paise=amount_paise)

    def link(self, link_id: str) -> Link:
        return _link(self._ask("GET", f"/payment_links/{link_id}"), link_id=link_id)

    def find_link(self, reference: str) -> Link | None:
        """The link with this reference id. None: Razorpay has none now."""
        found = self._ask("GET", "/payment_links", query={"reference_id": reference}).get("payment_links")
        if not isinstance(found, list):
            raise NoAnswer("the links could not be read")
        mine = [item for item in found if isinstance(item, dict) and item.get("reference_id") == reference]
        if len(mine) > 1 or len(mine) != len(found):
            raise NoAnswer("Razorpay gave links that were not asked for")
        return _link(mine[0], reference=reference) if mine else None

    def cancel_link(self, link_id: str) -> Link:
        return _link(self._ask("POST", f"/payment_links/{link_id}/cancel"), link_id=link_id)

    def _ask(self, method: str, path: str, body: dict[str, Any] | None = None, query: dict[str, str] | None = None
             ) -> dict[str, Any]:
        try:
            answer = self._http.request(method, ADDRESS + path, json=body, params=query)
        except httpx.HTTPError as problem:
            raise NoAnswer(f"no answer ({type(problem).__name__})") from None
        try:
            found = answer.json()
        except (ValueError, RecursionError):
            found = None
        if 400 <= answer.status_code < 500 and answer.status_code not in (408, 429):
            error = found.get("error") if isinstance(found, dict) else None
            said = error.get("description") if isinstance(error, dict) else None
            raise Refused(answer.status_code, said if isinstance(said, str) else "")
        if not 200 <= answer.status_code < 300:
            raise NoAnswer(f"Razorpay answered {answer.status_code}")
        if not isinstance(found, dict):
            raise NoAnswer("the answer could not be read")
        return found


def _new_order(found: dict[str, Any], receipt: str, amount_paise: int) -> str:
    order_id = found.get("id")
    if not (isinstance(order_id, str) and _ORDER_ID.fullmatch(order_id) and found.get("receipt") == receipt
            and found.get("amount") == amount_paise and found.get("currency") == "INR"):
        raise NoAnswer("the order could not be read")
    return order_id


def _payment_status(found: Any, name: str, wanted: str) -> str:
    status = found.get("status") if isinstance(found, dict) and found.get(name) == wanted else None
    if status not in ("created", "authorized", "captured", "refunded", "failed"):
        raise NoAnswer("a payment could not be read")
    return status


def _link(found: dict[str, Any], link_id: str | None = None, reference: str | None = None,
          amount_paise: int | None = None) -> Link:
    """Every field is checked. A link that is not the one we asked for is never used."""
    order = found.get("order_id")
    link = Link(found.get("id") or "", found.get("reference_id") or "", found.get("short_url") or "",
                found.get("status") or "", found.get("amount") or 0,
                order if isinstance(order, str) and _ORDER_ID.fullmatch(order) else None)
    if not (isinstance(link.id, str) and _LINK_ID.fullmatch(link.id) and link_id in (None, link.id)
            and isinstance(link.reference, str) and reference in (None, link.reference)
            and link.status in ("created", "partially_paid", "paid", "cancelled", "expired")
            and type(link.amount_paise) is int and amount_paise in (None, link.amount_paise)
            and found.get("currency") == "INR" and _is_short_link(link.url)):
        raise NoAnswer("the link could not be read")
    return link


def _is_short_link(url: Any) -> bool:
    if not isinstance(url, str) or len(url) > MAX_LINK_LENGTH or not re.fullmatch(r"https://[A-Za-z0-9./_-]+", url):
        return False
    return urlsplit(url).netloc in LINK_HOSTS
