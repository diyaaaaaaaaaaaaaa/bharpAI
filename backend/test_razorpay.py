"""
Payment actions in Razorpay test mode (razorpay_api.py, razorpay_actions.py, check_razorpay.py), on a real PostgreSQL.

Razorpay is a fake (FakeRazorpay below), behind the real HTTP client. It answers as Razorpay's documentation says: a
reference id is taken only once, a paid link cannot be cancelled. conftest.py blocks the network. Time is a clock that
the test moves.
"""
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import sqlalchemy as sa
from alembic import command

import agent
import audit_log
import case_runner
import check_razorpay
import engine
import limits
import razorpay_actions
import razorpay_api
import waiting
import worker
from case_fixtures import _alembic, _rows
from case_store import CLAIM_SECONDS, CONTACTED, RAZORPAY, CaseStore, Paused
from case_tables import case_steps, cases, outbox, payment_links
from case_tables import razorpay_events as events
from razorpay_actions import LIMIT_REACHED, MAX_TEST_LINKS, Razorpay
from razorpay_api import RazorpayApi, SettingsRefused, read_keys, settings
from test_case_store import _payment
from test_webhooks import PRIVATE, client, event, send, without_our_own_numbers  # noqa: F401 (fixtures)
from test_worker import _model, _named, _receive, _run_all, clock, ran  # noqa: F401 (fixtures)

HERE = Path(__file__).resolve().parent
KEY, KEY_SECRET = "rzp_test_MadeUp123456", "MadeUpSecretForTests99"
RETRY, FUNDS, DECLINED = "bank_technical_error", "insufficient_funds", "card_declined"
WAIT = 24 * 60


class Crash(BaseException):
    """The program stops at this very moment. Nothing in our code catches it."""


class FakeRazorpay:
    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}
        self.payments: dict[str, dict[str, Any]] = {}
        self.links: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []
        self.sent: list[dict[str, Any]] = []            # the bodies of the requests that make a link
        self.on: dict[tuple[str, str], list[Any]] = {}  # what happens at the next calls of this kind

    def failed(self, payment: str = "pay_A1", order: str | None = "order_A1", status: str = "failed") -> None:
        if order is not None:
            self.orders.setdefault(order, {"id": order, "status": "attempted", "receipt": "shop-1"})
        self.payments[payment] = {"id": payment, "order_id": order, "status": status}

    def pay_link(self, status: str = "captured", payment: str = "pay_L1") -> dict[str, Any]:
        [link] = self.links.values()
        link["order_id"] = link["order_id"] or "order_L1"
        self.orders[link["order_id"]] = {"id": link["order_id"], "status": "attempted", "receipt": link["reference_id"]}
        self.payments[payment] = {"id": payment, "order_id": link["order_id"], "status": status}
        if status == "captured":
            link["status"] = "paid"
        return link

    def next(self, kind: str, *what: Any) -> None:
        """At the next calls: a status code, an exception, or a function that runs before the normal answer. A pair
        ("after", exception): Razorpay does it, but the answer is lost."""
        self.on.setdefault(self._kind(kind), []).extend(what)

    @staticmethod
    def _kind(kind: str) -> tuple[str, str]:
        method, path = kind.split(" ")
        return method, path

    def count(self, kind: str) -> int:
        return self.calls.count(self._kind(kind))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.razorpay.com" and request.url.scheme == "https"
        wanted = "Basic " + base64.b64encode(f"{KEY}:{KEY_SECRET}".encode()).decode()
        if request.headers["authorization"] != wanted:
            return httpx.Response(401, json={"error": {"code": "BAD_REQUEST_ERROR",
                                                       "description": "The api key provided is invalid"}})
        path = request.url.path.removeprefix("/v1/")
        kind = (request.method, re.sub(r"(order|pay|plink)_\w+", ":id", path))
        self.calls.append(kind)
        what = self.on.get(kind) or [None]
        now = what.pop(0)
        if isinstance(now, int):
            return httpx.Response(now, json={"error": {"code": "X", "description": "for asha.verma@example.com"}})
        if isinstance(now, BaseException):
            raise now
        if callable(now):
            now()
        answer = self._answer(request, path)
        if isinstance(now, tuple):
            raise now[1]
        return answer

    def _answer(self, request: httpx.Request, path: str) -> httpx.Response:
        parts = path.split("/")
        if path == "orders" and request.method == "POST":
            body = json.loads(request.content)
            order = f"order_{len(self.orders) + 1:014d}"
            self.orders[order] = body | {"id": order, "status": "created"}
            return httpx.Response(200, json=self.orders[order])
        if path == "orders":
            mine = [o for o in self.orders.values() if o["receipt"] == request.url.params["receipt"]]
            return httpx.Response(200, json={"entity": "collection", "count": len(mine), "items": mine})
        if path == "payment_links" and request.method == "POST":
            body = json.loads(request.content)
            self.sent.append(body)
            if any(link["reference_id"] == body["reference_id"] for link in self.links.values()):
                return _no("payment link creation with reference ID already attempted")
            link_id = f"plink_{len(self.links) + 1:014d}"
            self.links[link_id] = {
                "id": link_id, "reference_id": body["reference_id"], "amount": body["amount"], "currency": "INR",
                "status": "created", "short_url": f"https://rzp.io/rzp/Test{len(self.links) + 1}", "order_id": None}
            return httpx.Response(200, json=self.links[link_id])
        if path == "payment_links":
            found = [k for k in self.links.values() if k["reference_id"] == request.url.params["reference_id"]]
            return httpx.Response(200, json={"payment_links": found})
        one = {"orders": self.orders, "payments": self.payments, "payment_links": self.links}[parts[0]].get(parts[1])
        if one is None:
            return _no("The id provided does not exist")
        if parts[2:] == ["payments"]:
            mine = [p for p in self.payments.values() if p["order_id"] == parts[1]]
            return httpx.Response(200, json={"entity": "collection", "count": len(mine), "items": mine})
        if parts[2:] == ["cancel"]:
            if one["status"] != "created":
                return _no(f"cannot cancel or expire a link that is {one['status']}")
            one["status"] = "cancelled"
        return httpx.Response(200, json=one)


def _no(said: str) -> httpx.Response:
    return httpx.Response(400, json={"error": {"code": "BAD_REQUEST_ERROR", "description": said}})


TIMEOUT = httpx.ReadTimeout("no answer")


def _api(fake: FakeRazorpay, key: str = KEY, secret: str = KEY_SECRET) -> RazorpayApi:
    return RazorpayApi(key, secret, httpx.MockTransport(fake))


@pytest.fixture
def rzp():
    fake = FakeRazorpay()
    fake.failed()
    return fake


@pytest.fixture
def store(database, clock, rzp):  # noqa: F811
    return CaseStore(database, clock, Razorpay(_api(rzp), WAIT, pause=lambda _seconds: None))


@pytest.fixture(autouse=True)
def _nothing_is_simulated(request):
    """In Razorpay mode the simulated luck is never used. A test with the fixture `ran` counts simulated actions."""
    if "ran" in request.fixturenames:
        yield
        return
    with patch.object(agent, "execute_tool", side_effect=AssertionError("a simulated action ran")):
        yield


def _case(store: CaseStore, number: int = 1) -> dict[str, Any]:
    return _rows(store.database, cases)[number - 1]


def _link(store: CaseStore) -> dict[str, Any]:
    [row] = _rows(store.database, payment_links)
    return row


def _messages(store: CaseStore) -> list[str]:
    return [row["action"] for row in _rows(store.database, outbox)]


def _done(store: CaseStore) -> list[tuple[str, str]]:
    return [(row["action"], row["outcome"]) for row in _rows(store.database, case_steps) if row["kind"] == "action"]


def _to_the_end(store: CaseStore, clock: Any, client: Any = None) -> None:  # noqa: F811
    """Let the time pass until the case is closed and nothing is left to do."""
    for _ in range(40):
        _run_all(store, client)
        clock.forward(minutes=70)
        clock.forward(hours=2)
    assert _run_all(store, client) == 0


def _first_link(send: Any, store: CaseStore, clock: Any, reason: str = RETRY) -> None:  # noqa: F811
    """A failed payment, and the first message with its link."""
    send(event(error_reason=reason))
    _run_all(store)
    clock.forward(minutes=5)
    _run_all(store)
    assert _link(store)["state"] == "created" and len(_messages(store)) == 1


# ---- the keys and the mode ----------------------------------------------------------------------------------------

GOOD = {"PAYMENT_ACTIONS": "razorpay_test", "RAZORPAY_TEST_KEY_ID": KEY, "RAZORPAY_TEST_KEY_SECRET": KEY_SECRET}


def test_a_test_key_is_accepted_and_never_shown():
    chosen = settings(GOOD)
    assert (chosen.mode, chosen.key, chosen.secret, chosen.minutes_after_contact) == (
        "razorpay_test", KEY, KEY_SECRET, WAIT)
    assert KEY not in repr(chosen) and KEY_SECRET not in repr(chosen)


@pytest.mark.parametrize("change", [
    {"RAZORPAY_TEST_KEY_ID": "rzp_live_MadeUp123456"}, {"RAZORPAY_TEST_KEY_ID": "MadeUp123456"},
    {"RAZORPAY_TEST_KEY_ID": "RZP_TEST_MadeUp123456"}, {"RAZORPAY_TEST_KEY_ID": "x rzp_test_MadeUp123456"},
    {"RAZORPAY_TEST_KEY_ID": "rzp_test_"}, {"RAZORPAY_TEST_KEY_ID": "rzp_test_rzp_live_MadeUp123456"},
    {"RAZORPAY_TEST_KEY_ID": ""}, {"RAZORPAY_TEST_KEY_ID": razorpay_api.EXAMPLE_KEY},
    {"RAZORPAY_TEST_KEY_SECRET": ""}, {"RAZORPAY_TEST_KEY_SECRET": razorpay_api.EXAMPLE_KEY_SECRET},
    {"RAZORPAY_TEST_KEY_SECRET": "two words"}, {"PAYMENT_ACTIONS": "live"}, {"PAYMENT_ACTIONS": "razorpay"},
    {"PAYMENT_ACTIONS": "Razorpay_Test"}, {"MINUTES_AFTER_CONTACT": "0"}, {"MINUTES_AFTER_CONTACT": "-5"},
    {"MINUTES_AFTER_CONTACT": "1.5"}, {"MINUTES_AFTER_CONTACT": "999999"}])
def test_anything_else_stops_the_program_and_no_key_is_repeated(monkeypatch, capsys, change):
    values = GOOD | change
    with pytest.raises(SettingsRefused) as refused:
        settings(values)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with patch.object(worker, "connect", side_effect=AssertionError("the worker went on")):
        assert worker.main() == 1
    said = str(refused.value) + capsys.readouterr().out
    for word in (values["RAZORPAY_TEST_KEY_ID"], values["RAZORPAY_TEST_KEY_SECRET"]):
        assert len(word) < 10 or word not in said


@pytest.mark.parametrize("values, on", [(GOOD, True), ({}, False), ({"PAYMENT_ACTIONS": "simulated"}, False)])
def test_the_worker_only_uses_razorpay_if_it_is_switched_on(monkeypatch, database, capsys, values, on):
    for name in GOOD:
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    started: list[CaseStore] = []
    with patch.object(worker, "connect", lambda: database), patch.object(worker.signal, "signal"), patch.object(
            worker, "work", lambda store, *_: started.append(store)):
        assert worker.main() == 0
    said = capsys.readouterr().out
    assert (started[0].razorpay is not None) is on is ("Razorpay TEST MODE" in said) and KEY not in said


def test_the_simulated_mode_is_the_default_and_even_then_a_live_key_is_refused():
    assert settings({}).mode == settings({"PAYMENT_ACTIONS": " "}).mode == "simulated"
    only_keys = settings({k: v for k, v in GOOD.items() if k != "PAYMENT_ACTIONS"})
    assert only_keys.mode == "simulated" and only_keys.key == ""
    with pytest.raises(SettingsRefused, match="live key"):
        settings({"RAZORPAY_TEST_KEY_ID": "rzp_live_MadeUp123456"})


def test_the_client_itself_refuses_a_live_key(rzp):
    with pytest.raises(SettingsRefused):
        _api(rzp, "rzp_live_MadeUp123456")


def test_the_example_file_is_simulated_and_its_keys_are_refused():
    lines = (HERE / ".env.example").read_text(encoding="utf-8").splitlines()
    example = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    assert settings(example).mode == "simulated" and settings(example).minutes_after_contact == WAIT
    with pytest.raises(SettingsRefused):
        read_keys(example)


def test_a_case_keeps_the_mode_it_was_made_with(send, store, database, clock, rzp, ran):  # noqa: F811
    """A Razorpay case waits for a Razorpay worker. A simulated case stays simulated, whoever runs it."""
    simulated = CaseStore(database, clock)
    send(event())
    _run_all_events(store)
    send(event(payment="pay_B1", order="order_B1"))
    _run_all_events(simulated)
    _receive(store, _payment(1500, FUNDS))                          # a made-up sample, while Razorpay is switched on
    assert [row["mode"] for row in _rows(database, cases)] == ["razorpay_test", "simulated", "simulated"]
    _run_all(simulated)
    clock.forward(days=3)
    _run_all(simulated)
    assert _case(store)["status"] == "open" and rzp.calls == [] and simulated.waiting_for_razorpay_mode() == 1
    assert ran == ["send_recovery_message", "offer_alt_method", "mark_unresolved"] * 2
    _run_all(store)
    assert _messages(store) == ["send_recovery_message"] and len(ran) == 6
    for mode in ("simulated", "razorpay_test"):
        with pytest.raises(sa.exc.IntegrityError, match="never changes"), database.begin() as db:
            db.execute(sa.update(cases).values(mode=mode))


def _run_all_events(store: CaseStore) -> None:
    from razorpay_events import handle_next
    while handle_next(store) is not None:
        pass


# ---- what each action does ----------------------------------------------------------------------------------------

def test_a_retry_makes_one_link_and_later_retries_only_ask_for_the_status(send, store, clock, rzp):  # noqa: F811
    send(event(error_reason=RETRY))
    _run_all(store)
    assert rzp.calls == [] and _case(store)["next_run_at"] == clock.now + timedelta(minutes=5)     # it waits as planned
    clock.forward(minutes=5)
    _run_all(store)
    assert rzp.calls == [("GET", "orders/:id"), ("GET", "orders/:id/payments"), ("POST", "payment_links")]
    [body], [step] = rzp.sent, _rows(store.database)
    assert body == {
        "amount": 150_000, "currency": "INR", "accept_partial": False, "description": "Payment to Example Store",
        "reference_id": step["action_key"], "notify": {"sms": False, "email": False}, "reminder_enable": False,
        "notes": {"bharpai": step["action_key"]}}
    assert len(body["reference_id"]) <= 40
    [message] = _rows(store.database, outbox)
    assert message["channel"] == "sms" and message["message"] == (
        "Your payment of Rs. 1,500.00 to Example Store did not go through. You can try again here: "
        "https://rzp.io/rzp/Test1")
    assert _case(store)["status"] == "open" and _case(store)["next_run_at"] == clock.now + timedelta(minutes=WAIT)
    clock.forward(minutes=WAIT - 1)
    assert _run_all(store) == 0
    _to_the_end(store, clock)
    assert _done(store) == [("retry_payment", "executed")] * 3 + [("mark_unresolved", "executed")]
    assert [row["result"]["status"] for row in _rows(store.database)] == [
        CONTACTED, "still_not_paid", "still_not_paid", "closed_unresolved"]
    assert _messages(store) == ["retry_payment"] and rzp.count("POST payment_links") == 1
    assert _case(store)["status"] == "unresolved" and _link(store)["state"] == "cancelled"
    assert rzp.links[_link(store)["link_id"]]["status"] == "cancelled"


@pytest.mark.parametrize("reason, expected", [
    (FUNDS, ["send_recovery_message", "offer_alt_method"]), (DECLINED, ["offer_alt_method", "send_recovery_message"])])
def test_messages_and_offers_use_the_same_link_with_a_wait_after_each(
        send, store, clock, rzp, reason, expected):  # noqa: F811
    send(event(error_reason=reason))
    _run_all(store)
    assert _messages(store) == expected[:1]
    clock.forward(minutes=WAIT)
    _run_all(store)
    assert _messages(store) == expected and _case(store)["status"] == "open"
    clock.forward(minutes=WAIT)
    _run_all(store)
    assert _case(store)["status"] == "unresolved" and rzp.count("POST payment_links") == 1
    texts = {row["action"]: row["message"] for row in _rows(store.database, outbox)}
    assert all("https://rzp.io/rzp/Test1" in text for text in texts.values())
    offered = "UPI" if reason == FUNDS else "UPI or a wallet"
    assert texts["offer_alt_method"] == (
        f"Your payment to Example Store did not go through. You can pay with {offered} here: https://rzp.io/rzp/Test1")


def test_no_rule_can_contact_a_customer_more_than_twice(send, store, clock, rzp):  # noqa: F811
    """Every cause, with every payment failing for ever."""
    for number, reason in enumerate((RETRY, "payment_timed_out", FUNDS, DECLINED)):
        rzp.failed(f"pay_C{number}", f"order_C{number}")
        send(event(payment=f"pay_C{number}", order=f"order_C{number}", error_reason=reason))
    with _model(_named("other"))[0]:
        _to_the_end(store, clock, object())
    found = _rows(store.database, outbox)
    assert [sum(row["case_id"] == number for row in found) for number in (1, 2, 3, 4)] == [1, 1, 2, 2]
    assert [row["status"] for row in _rows(store.database, cases)] == [
        "unresolved", "escalated", "unresolved", "unresolved"]
    assert {row["state"] for row in _rows(store.database, payment_links)} == {"cancelled"}


def test_a_payment_above_the_approval_limit_is_held_and_razorpay_is_not_called(send, store, rzp):  # noqa: F811
    send(event(error_reason=DECLINED, amount=500_001))
    _run_all(store)
    assert _case(store)["status"] == "pending_approval" and rzp.calls == [] and _messages(store) == []


def test_a_bad_link_address_or_amount_is_never_used(send, store, rzp):  # noqa: F811
    real = rzp._answer

    def other(request: httpx.Request, path: str) -> httpx.Response:
        answer = real(request, path)
        if path == "payment_links":
            return httpx.Response(200, text=answer.text.replace("https://rzp.io/", "https://rzp.io.example.com/"))
        return answer

    rzp._answer = other
    send(event())
    _run_all(store)
    assert _messages(store) == [] and _case(store)["status"] == "needs_check"


# ---- the real status, before every action -------------------------------------------------------------------------

@pytest.mark.parametrize("payment", ["authorized", "captured", "refunded"])
@pytest.mark.parametrize("order", ["order_A1", None])
def test_paid_just_before_an_action_stops_it(send, store, clock, rzp, payment, order):  # noqa: F811
    """No event came, or it is late: only the question to Razorpay finds it."""
    rzp.failed(order=order)
    send(event(order=order, error_reason=RETRY))
    _run_all(store)
    rzp.failed("pay_A2" if order else "pay_A1", order, payment)
    clock.forward(minutes=5)
    _run_all(store)
    assert (_case(store)["status"], _case(store)["close_reason"]) == ("paid_outside", "paid_outside_bharpai")
    assert rzp.links == {} and _messages(store) == [] and _run_all(store) == 0


def test_the_order_itself_says_that_it_is_paid(send, store, rzp):  # noqa: F811
    rzp.orders["order_A1"]["status"] = "paid"
    send(event())
    _run_all(store)
    assert _case(store)["status"] == "paid_outside" and rzp.links == {}


def test_paid_another_way_during_the_wait_closes_the_case_and_cancels_the_link(send, store, clock, rzp):  # noqa: F811
    _first_link(send, store, clock)
    rzp.failed("pay_A2", status="captured")
    send(event("payment.captured", "pay_A2"))
    _run_all(store)                                                     # at once, not after the 24 hours
    assert _case(store)["status"] == "paid_outside" and _link(store)["state"] == "cancelled"
    clock.forward(days=3)
    assert _run_all(store) == 0 and len(_messages(store)) == 1


@pytest.mark.parametrize("last", ["mark_unresolved", "escalate_to_human"])
def test_the_status_is_also_asked_before_a_case_is_given_up(send, store, clock, rzp, last):  # noqa: F811
    send(event(error_reason=RETRY if last == "mark_unresolved" else "payment_failed"))
    with _model(_named("other"))[0]:
        while _done(store).count(("retry_payment", "executed")) < (3 if last == "mark_unresolved" else 1):
            if case_runner.run_next(store, object()) is None:
                clock.forward(minutes=5)
        rzp.pay_link()
        _to_the_end(store, clock, object())
    assert _case(store)["status"] == "resolved" and last not in str(_done(store))


BROKEN = [TIMEOUT, httpx.ConnectError("x"), 500, 503, 429, 408, 400, 401, 404]


@pytest.mark.parametrize("kind", ["GET orders/:id", "GET orders/:id/payments"])
@pytest.mark.parametrize("problem", BROKEN, ids=str)
def test_if_the_status_cannot_be_read_nothing_runs_and_it_is_tried_again(
        send, store, clock, rzp, kind, problem):  # noqa: F811
    rzp.next(kind, problem, problem)
    send(event())
    _run_all(store)
    assert rzp.links == {} and _case(store)["next_run_at"] == clock.now + timedelta(minutes=1)
    clock.forward(minutes=1)
    _run_all(store)
    assert rzp.links == {} and _case(store)["next_run_at"] == clock.now + timedelta(minutes=4)
    clock.forward(minutes=4)
    _run_all(store)
    assert _messages(store) == ["send_recovery_message"] and _done(store) == [("send_recovery_message", "executed")]


def test_after_five_tries_a_person_gets_the_case(send, store, clock, rzp):  # noqa: F811
    rzp.next("GET orders/:id", *[TIMEOUT] * 5)
    send(event())
    waits = []
    while _case(store)["status"] == "open" if _rows(store.database, cases) else True:
        _run_all(store)
        waits.append(_case(store)["next_run_at"])
        clock.forward(minutes=64)
    assert len(waits) == 5 and rzp.count("GET orders/:id") == 5 and rzp.links == {} and _messages(store) == []
    assert _case(store)["status"] == "needs_check"
    assert _case(store)["close_reason"] == "the_razorpay_status_could_not_be_read_5_times_so_nothing_was_done"
    assert "could not be read" in waiting.lines(store)[1]


def test_the_ai_is_not_asked_again_while_the_status_cannot_be_read(send, store, clock, rzp):  # noqa: F811
    rzp.next("GET orders/:id", TIMEOUT)
    send(event(error_reason="payment_failed"))
    model, calls = _model(_named("insufficient_funds"))
    with model:
        _run_all(store, object())
        clock.forward(minutes=1)
        _run_all(store, object())
    assert len(calls) == 1 and _messages(store) == ["send_recovery_message"]


def test_nothing_is_sent_while_the_customer_is_paying(send, store, clock, rzp):  # noqa: F811
    rzp.failed("pay_A2", status="created")
    send(event())
    _run_all(store)
    assert rzp.links == {} and _case(store)["status"] == "open"
    rzp.failed("pay_A2", status="failed")
    clock.forward(minutes=1)
    _run_all(store)
    assert _messages(store) == ["send_recovery_message"]


# ---- making the link ----------------------------------------------------------------------------------------------

def test_a_timeout_after_the_link_was_made_finds_it_and_makes_no_second_one(send, store, rzp):  # noqa: F811
    rzp.next("POST payment_links", ("after", TIMEOUT))
    send(event())
    _run_all(store)
    assert rzp.calls[-2:] == [("POST", "payment_links"), ("GET", "payment_links")]     # it looks at once
    assert len(rzp.links) == 1 and _link(store)["state"] == "created" and _messages(store) == ["send_recovery_message"]


def test_a_timeout_before_the_link_was_made_asks_once_more_with_the_same_reference(send, store, rzp):  # noqa: F811
    rzp.next("POST payment_links", TIMEOUT)
    send(event())
    _run_all(store)
    assert [kind for kind in rzp.calls if kind[1] == "payment_links"] == [
        ("POST", "payment_links"), *[("GET", "payment_links")] * 3, ("POST", "payment_links")]
    assert len(rzp.links) == 1 and _messages(store) == ["send_recovery_message"]


def test_a_link_that_appears_late_is_found_and_razorpay_refuses_a_second_one(send, store, rzp):  # noqa: F811
    """The first request is slow: the link is not there when we look, but it is when we ask again."""
    slow: list[Any] = []
    rzp.next("POST payment_links", TIMEOUT, lambda: slow.append(rzp._answer(
        httpx.Request("POST", "https://x", json={"reference_id": _link(store)["reference"], "amount": 150_000}),
        "payment_links")))
    send(event())
    _run_all(store)
    assert len(slow) == len(rzp.links) == 1 and _link(store)["state"] == "created" and len(_messages(store)) == 1


@pytest.mark.parametrize("made", [True, False])
def test_if_nobody_knows_whether_the_link_was_made_a_person_gets_the_case(send, store, clock, rzp, made):  # noqa: F811
    rzp.next("POST payment_links", ("after", TIMEOUT) if made else TIMEOUT)
    rzp.next("GET payment_links", TIMEOUT)
    send(event())
    _run_all(store)
    assert _case(store)["status"] == "needs_check" and _messages(store) == []
    assert _case(store)["close_reason"] == (
        "razorpay_did_not_say_if_the_payment_link_was_made_during_send_recovery_message")
    assert _link(store)["state"] == "creating" and rzp.count("POST payment_links") == 1
    _to_the_end(store, clock)                                           # it is looked up later, and never made again
    assert _link(store)["state"] == ("created" if made else "not_found") and rzp.count("POST payment_links") == 1


def test_a_refused_link_does_not_count_and_a_person_gets_the_case(send, store, rzp, database):  # noqa: F811
    rzp.next("POST payment_links", 400)
    send(event())
    _run_all(store)
    assert _case(store)["close_reason"] == "razorpay_refused_to_make_the_payment_link_during_send_recovery_message"
    assert _case(store)["status"] == "needs_check" and _link(store)["state"] == "refused"
    with database.begin() as db:
        assert razorpay_actions.links_made(db) == 0


@pytest.mark.parametrize("moment", ["before", "after"])
def test_a_crash_before_or_after_the_link_is_made(send, store, clock, rzp, moment):  # noqa: F811
    rzp.next("POST payment_links", Crash() if moment == "before" else ("after", Crash()))
    send(event())
    with pytest.raises(Crash):
        _run_all(store)
    assert _link(store)["state"] == "creating" and _done(store) == [("send_recovery_message", "started")]
    assert _run_all(store) == 0                                         # nobody touches it while it may still run
    clock.forward(seconds=CLAIM_SECONDS)
    _to_the_end(store, clock)
    assert _case(store)["status"] == "needs_check"
    assert _case(store)["close_reason"] == "stopped_during_send_recovery_message_so_check_if_it_ran"
    assert _link(store)["state"] == ("not_found" if moment == "before" else "created")
    assert rzp.count("POST payment_links") == 1 and _messages(store) == []


def test_a_crash_after_the_message_was_saved_never_saves_it_twice(send, store, clock, rzp):  # noqa: F811
    send(event())
    with patch.object(engine.trail, "add_action", side_effect=Crash), pytest.raises(Crash):
        _run_all(store)
    clock.forward(seconds=CLAIM_SECONDS)
    _to_the_end(store, clock)
    assert _messages(store) == ["send_recovery_message"] and _case(store)["status"] == "needs_check"
    assert len(rzp.links) == 1
    send(rzp_event(rzp.pay_link(), "payment_link.paid"))                # and then the customer pays
    _run_all(store)
    assert _case(store)["status"] == "resolved"


def test_a_worker_that_lost_its_case_while_it_asked_razorpay_makes_no_link(send, store, clock, rzp):  # noqa: F811
    def slow() -> None:
        clock.forward(seconds=CLAIM_SECONDS)
        assert store.claim(1) is not None                               # another worker takes the case

    rzp.next("GET orders/:id", slow)
    send(event())
    _run_all_events(store)
    with pytest.raises(engine.NotSaved):
        case_runner.work_on(store, None, 1)
    assert rzp.links == {} and _rows(store.database, payment_links) == []


def test_paid_in_the_moment_between_the_question_and_the_action(send, store, rzp):  # noqa: F811
    """The event is saved while Razorpay's older answer is on its way."""
    rzp.next("GET orders/:id/payments", lambda: send(event("payment.captured")))
    send(event())
    _run_all(store)
    assert _case(store)["status"] == "paid_outside" and rzp.links == {}


# ---- the limit of 25 ----------------------------------------------------------------------------------------------

def _fill(database: sa.Engine, clock: Any, count: int, state: str = "cancelled") -> None:  # noqa: F811
    with database.begin() as db:
        for number in range(count):
            db.execute(sa.insert(payment_links).values(
                reference=f"{state}-{number}", amount_paise=100, state=state, look_at=clock.now))


def test_the_link_after_the_25th_is_not_made_and_a_person_gets_the_case(send, store, clock, rzp):  # noqa: F811
    _fill(store.database, clock, MAX_TEST_LINKS - 1)
    _fill(store.database, clock, 3, "refused")                          # these do not count
    rzp.failed("pay_B1", "order_B1")
    send(event())
    send(event(payment="pay_B1", order="order_B1"))
    _run_all(store)
    assert MAX_TEST_LINKS == 25 and rzp.count("POST payment_links") == 1 and len(_messages(store)) == 1
    assert (_case(store, 2)["status"], _case(store, 2)["close_reason"]) == ("needs_check", LIMIT_REACHED)
    clock.forward(minutes=WAIT)
    _run_all(store)                                                     # the case that has its link can go on
    assert _messages(store) == ["send_recovery_message", "offer_alt_method"]
    assert _case(store, 2)["status"] == "needs_check" and rzp.count("POST payment_links") == 1


def test_two_workers_never_share_the_last_link(store, clock):  # noqa: F811
    _fill(store.database, clock, MAX_TEST_LINKS - 1)

    def one(number: int) -> bool:
        with store.database.begin() as db:
            return razorpay_actions.reserve_link(db, store, f"r-{number}", 100, None)

    with ThreadPoolExecutor(8) as pool:
        with store.database.begin() as db:
            assert razorpay_actions.reserve_link(db, store, "r-first", 100, None)       # taken, but not saved yet
            others = [pool.submit(one, number) for number in range(3)]
            time.sleep(0.5)
            assert not any(other.done() for other in others)                            # they wait for the count
        assert [other.result() for other in others] == [False] * 3


# ---- one case per order, and payments through our link ------------------------------------------------------------

def rzp_event(link: dict[str, Any], kind: str, payment: str = "pay_L1", **fields: Any) -> dict[str, Any]:
    """An event about a payment through our link, as in Razorpay's sample: with the link in the description, and with
    the notes of the link."""
    about = {"description": "#" + link["id"].removeprefix("plink_"), "notes": {"bharpai": link["reference_id"]}}
    about |= fields
    body = event("payment.captured" if kind == "payment_link.paid" else kind, payment, link["order_id"], **about)
    if kind == "payment_link.paid":
        body["event"] = kind
        body["payload"]["payment_link"] = {"entity": link | {"customer": {"contact": PRIVATE["contact"]}}}
    return body


@pytest.mark.parametrize("same_reason", [True, False])
def test_two_failures_on_one_order_are_one_case_and_no_extra_contact(
        send, store, clock, rzp, same_reason):  # noqa: F811
    _first_link(send, store, clock, FUNDS)
    before = _case(store)
    rzp.failed("pay_A2")
    send(event(payment="pay_A2", error_reason=FUNDS if same_reason else RETRY, amount=150_000))
    _run_all(store)
    assert _case(store) == before and len(_messages(store)) == 1
    found = store.load(1).events
    assert [(e["event_type"], e["payment_id"], e["reason"]) for e in found] == [
        ("payment.failed", "pay_A1", FUNDS), ("payment.failed", "pay_A2", FUNDS if same_reason else RETRY)]
    _to_the_end(store, clock)
    rzp.failed("pay_A3")
    send(event(payment="pay_A3"))                                       # and one more after the case was closed
    _run_all(store)
    assert _messages(store) == ["send_recovery_message", "offer_alt_method"] and len(store.load(1).events) == 3
    assert [row["status"] for row in _rows(store.database, cases)] == ["unresolved"]


def test_two_failures_on_one_order_at_the_same_moment(send, store, database, clock, rzp):  # noqa: F811
    for number in range(6):
        rzp.failed(f"pay_A{number}")
        send(event(payment=f"pay_A{number}"))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: _run_all_events(store), range(3)))
    assert len(_rows(database, cases)) == 1 and {row["case_id"] for row in _rows(database, events)} == {1}


def test_without_an_order_id_each_payment_is_a_case(send, store, rzp):  # noqa: F811
    for number in (1, 2):
        send(event(payment=f"pay_N{number}", order=None))
    _run_all_events(store)
    assert [row["reference"] for row in _rows(store.database, cases)] == ["pay_N1", "pay_N2"]


# Which part of the event tells us that it is about our link.
SIGNS: dict[str, dict[str, Any]] = {
    "all": {}, "only the description": {"notes": []}, "only the notes": {"description": None},
    "only the order": {"notes": [], "description": None}}


@pytest.mark.parametrize("sign", SIGNS)
def test_a_failed_payment_through_our_link_makes_no_new_case(send, store, clock, rzp, sign):  # noqa: F811
    _first_link(send, store, clock)
    link = rzp.pay_link("failed")
    if sign == "only the order":                                        # known from an earlier event
        send(rzp_event(link, "payment.authorized", "pay_L0"))
    send(rzp_event(link, "payment.failed", **SIGNS[sign]))
    _run_all(store)
    assert [row["status"] for row in _rows(store.database, cases)] == ["open"] and len(_messages(store)) == 1
    assert store.load(1).events[-1]["payment_id"] == "pay_L1"


def test_a_failed_payment_that_hides_its_link_is_still_stopped_before_any_contact(send, store, clock, rzp):  # noqa: F811
    """The net below: the event says nothing, but the order at Razorpay carries our reference."""
    _first_link(send, store, clock)
    send(rzp_event(rzp.pay_link("failed"), "payment.failed", notes=[], description=None))
    _run_all(store)
    assert _case(store, 2)["status"] == "unresolved" and len(_messages(store)) == 1 and len(rzp.links) == 1
    assert _case(store, 2)["close_reason"] == "it_was_a_try_through_the_payment_link_of_case_1"
    assert store.load(1).events[-1]["payment_id"] == "pay_L1" and _case(store)["status"] == "open"


@pytest.mark.parametrize("kind", ["payment_link.paid", "payment.captured", "order.paid"])
@pytest.mark.parametrize("sign", ["all", "only the description", "only the notes"])
def test_a_paid_link_recovers_its_case(send, store, clock, rzp, kind, sign):  # noqa: F811
    _first_link(send, store, clock)
    send(rzp_event(rzp.pay_link(), kind, **SIGNS[sign]))
    _run_all(store)
    assert _case(store)["status"] == "resolved" and _link(store)["state"] == "paid"
    assert _case(store)["close_reason"] == "razorpay_confirmed_that_our_payment_link_was_paid"
    clock.forward(days=3)
    send(rzp_event(rzp.pay_link(), "payment.failed", "pay_L0"))         # a late event about an earlier try
    assert _run_all(store) == 1 and rzp.count("POST payment_links/:id/cancel") == 0
    assert _case(store)["status"] == "resolved" and len(_rows(store.database, cases)) == 1


def test_making_the_link_or_an_authorized_payment_is_not_a_recovery(send, store, clock, rzp):  # noqa: F811
    _first_link(send, store, clock)
    assert _case(store)["status"] == "open"
    send(rzp_event(rzp.pay_link("authorized"), "payment.authorized"))
    _run_all(store)
    assert _case(store)["status"] == "open"
    clock.forward(minutes=WAIT + 5)
    _run_all(store)
    clock.forward(minutes=5)
    _run_all(store)
    assert _case(store)["status"] == "open" and _done(store)[-1] == ("retry_payment", "planned")
    rzp.pay_link("captured")
    clock.forward(minutes=1)
    _run_all(store)
    assert _case(store)["status"] == "resolved"


def test_a_paid_link_is_also_found_without_any_event(send, store, clock, rzp):  # noqa: F811
    """This PC cannot receive Razorpay's events yet, so the next question must be enough."""
    _first_link(send, store, clock)
    rzp.pay_link()
    _to_the_end(store, clock)
    assert _case(store)["status"] == "resolved" and len(_messages(store)) == 1


@pytest.mark.parametrize("first", ["link", "other"])
def test_paid_twice_goes_to_a_person(send, store, clock, rzp, first):  # noqa: F811
    _first_link(send, store, clock)
    both = [rzp_event(rzp.pay_link(), "payment_link.paid"), event("payment.captured", "pay_A2")]
    for body in both if first == "link" else both[::-1]:
        send(body)
        _run_all(store)
    assert _case(store)["status"] == "needs_check" and "double_payment" in _case(store)["close_reason"]


def test_a_payment_link_that_is_not_ours_changes_nothing(send, store, clock, rzp):  # noqa: F811
    _first_link(send, store, clock)
    other = {"id": "plink_" + "9" * 14, "reference_id": "shop-9", "order_id": "order_Z9"}
    send(rzp_event(other, "payment_link.paid", "pay_Z9"))
    _run_all(store)
    assert _case(store)["status"] == "open" and _link(store)["state"] == "created"


# ---- cancelling ---------------------------------------------------------------------------------------------------

def test_if_the_customer_pays_in_the_moment_of_the_cancel_the_case_is_recovered(send, store, clock, rzp):  # noqa: F811
    _first_link(send, store, clock)
    rzp.next("POST payment_links/:id/cancel", rzp.pay_link)
    _to_the_end(store, clock)
    assert _done(store)[-1] == ("mark_unresolved", "executed")
    assert _case(store)["status"] == "resolved" and _link(store)["state"] == "paid"


@pytest.mark.parametrize("problem", [TIMEOUT, ("after", TIMEOUT), 500, 429], ids=str)
def test_a_cancel_that_fails_is_tried_again_until_it_works(send, store, clock, rzp, problem):  # noqa: F811
    _first_link(send, store, clock)
    rzp.next("POST payment_links/:id/cancel", *[problem] * 6)
    rzp.next("GET payment_links/:id", *[None] * 3, *[TIMEOUT] * 3)
    send(event("payment.captured", "pay_A2"))
    _run_all(store)
    _to_the_end(store, clock)
    assert _link(store)["state"] == "cancelled" and _case(store)["status"] == "paid_outside"


def test_a_link_that_was_cancelled_by_hand_is_not_sent_again(send, store, clock, rzp):  # noqa: F811
    _first_link(send, store, clock, FUNDS)
    rzp.links[_link(store)["link_id"]]["status"] = "cancelled"
    _to_the_end(store, clock)
    assert _messages(store) == ["send_recovery_message"] and _case(store)["status"] == "needs_check"
    assert _case(store)["close_reason"] == "our_payment_link_is_cancelled_so_no_message_was_saved"


# ---- the small live check, with the fake --------------------------------------------------------------------------

@pytest.mark.parametrize("made, code, words", [
    (0, 0, ["key works", "Rs 1 was made", "status is: created", "is: cancelled", "left: 24 of 25"]),
    (25, 1, ["our limit", "left: 0 of 25"])])
def test_the_live_check_makes_one_link_and_cancels_it(store, clock, capsys, made, code, words):  # noqa: F811
    fake = FakeRazorpay()
    _fill(store.database, clock, made)
    assert check_razorpay.check(store, _api(fake)) == code
    said = capsys.readouterr().out
    assert all(word in said for word in words) and KEY not in said and KEY_SECRET not in said
    assert [(k["status"], k["amount"]) for k in fake.links.values()] == ([("cancelled", 100)] if not made else [])


def test_the_live_check_says_that_a_key_is_wrong_and_makes_no_link(store, capsys):
    fake = FakeRazorpay()
    assert check_razorpay.check(store, _api(fake, secret="AnotherSecret1")) == 1
    said = capsys.readouterr().out
    assert "secret is wrong" in said and "left: 25 of 25" in said and "AnotherSecret1" not in said and fake.links == {}


def test_a_link_that_the_live_check_left_open_is_cancelled_later(store, clock, capsys):  # noqa: F811
    fake = store.razorpay.api._http._transport.handler
    fake.next("GET payment_links/:id", TIMEOUT)
    assert check_razorpay.check(store, store.razorpay.api) == 1
    assert _link(store)["state"] == "created"
    _run_all(store)
    assert _link(store)["state"] == "cancelled"


# ---- privacy, and the database ------------------------------------------------------------------------------------

def test_no_key_and_no_private_data_is_saved_or_printed(send, store, clock, rzp, capsys):  # noqa: F811
    _first_link(send, store, clock)
    rzp.next("GET orders/:id", 500, 400)
    send(rzp_event(rzp.pay_link(), "payment_link.paid"))
    _to_the_end(store, clock)
    with store.database.begin() as db:
        tables = db.scalars(sa.text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")).all()
        seen = [str(db.execute(sa.text(f"SELECT * FROM {name}")).all()) for name in tables]
    assert {"outbox", "payment_links"} <= set(tables)
    seen += [capsys.readouterr().out, Path(audit_log.LOG_PATH).read_text(encoding="utf-8"), repr(store.razorpay)]
    for word in (KEY, KEY_SECRET, *PRIVATE.values()):
        assert word not in without_our_own_numbers(" ".join(seen)), word


def test_the_rules_and_limits_are_the_ones_from_before():
    assert (limits.MAX_MESSAGES_PER_CASE, limits.MAX_ALT_METHOD_OFFERS_PER_CASE, limits.APPROVAL_THRESHOLD_AMOUNT,
            limits.MAX_RETRY_ATTEMPTS) == (1, 1, 5000, 3)


def test_the_fifth_migration_joins_the_cases_of_one_order_and_can_be_undone(send, store, database):  # noqa: F811
    send(event())
    _run_all_events(store)
    _alembic(database, (command.downgrade, "0004"))
    with database.begin() as db:                                        # a Razorpay case can never go on simulated
        assert db.execute(sa.text("SELECT reference, status FROM cases")).all() == [("pay_A1", "needs_check")]
        db.execute(sa.text("UPDATE cases SET status = 'open', next_run_at = now()"))
        for number in (2, 3):
            order = "'order_A1'" if number == 2 else "NULL"
            db.execute(sa.text("INSERT INTO razorpay_events (event_id, event_type, payment_id, order_id) VALUES "
                               f"('evt_x{number}', 'payment.failed', 'pay_A{number}', {order})"))
            db.execute(sa.text(
                "INSERT INTO cases (kind, source, reference, customer_id, amount_paise, status, close_reason,"
                " gateway_response, customer_name, payment_method, next_run_at)"
                f" SELECT kind, source, 'pay_A{number}', customer_id, amount_paise, status, close_reason,"
                " gateway_response, customer_name, payment_method, next_run_at FROM cases WHERE id = 1"))
    _alembic(database, (command.upgrade, "head"))
    found = _rows(database, cases)
    assert [(row["reference"], row["status"], row["mode"]) for row in found] == [
        ("order_A1", "open", "simulated"), ("pay_A2", "unresolved", "simulated"), ("pay_A3", "open", "simulated")]
    assert [row["case_id"] for row in _rows(database, events)] == [1, 1, 3]


@pytest.mark.parametrize("table, bad", [
    ("payment_links", {"reference": "x" * 41}), ("payment_links", {"reference": "r-1"}),
    ("payment_links", {"case_id": 1}), ("payment_links", {"state": "created"}), ("payment_links", {"state": "sent"}),
    ("outbox", {"action_key": "k-1"}), ("outbox", {"action": "offer_alt_method"}), ("outbox", {"channel": "phone"}),
    ("outbox", {"message": ""}), ("cases", {"mode": "live"}), ("cases", {"source": "sample"})])
def test_the_database_itself_refuses_a_second_link_or_message(send, store, clock, table, bad):  # noqa: F811
    send(event())
    _run_all_events(store)
    good: dict[str, dict[str, Any]] = {
        "payment_links": {"reference": "r-2", "amount_paise": 100, "look_at": clock.now},
        "outbox": {"case_id": 1, "action_key": "k-2", "action": "retry_payment", "channel": "sms", "message": "x"},
        "cases": {"kind": "payment", "source": RAZORPAY, "reference": "order_9", "customer_id": "", "amount_paise": 1,
                  "status": "escalated", "close_reason": "", "gateway_response": "", "customer_name": "",
                  "payment_method": "", "mode": "razorpay_test"}}
    tables = {"payment_links": payment_links, "outbox": outbox, "cases": cases}
    with store.database.begin() as db:
        db.execute(sa.insert(payment_links).values(**good["payment_links"] | {"reference": "r-1", "case_id": 1}))
        db.execute(sa.insert(outbox).values(**good["outbox"] | {"action_key": "k-1", "action": "offer_alt_method"}))
    with pytest.raises(sa.exc.IntegrityError), store.database.begin() as db:
        db.execute(sa.insert(tables[table]).values(**good[table] | bad))
    with store.database.begin() as db:
        db.execute(sa.insert(tables[table]).values(**good[table]))


def test_a_paused_look_names_the_action_and_the_reason(send, store, rzp):  # noqa: F811
    rzp.next("GET orders/:id", TIMEOUT)
    send(event())
    _run_all_events(store)
    recorder = store.claim(1)
    assert recorder is not None
    with pytest.raises(Paused, match="send_recovery_message waits, because the razorpay status could not be read"):
        case_runner._payment(None, recorder)
