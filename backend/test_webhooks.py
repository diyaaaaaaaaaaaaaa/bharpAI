"""
Razorpay webhooks (webhooks.py, razorpay_events.py, razorpay_reasons.py), on a real PostgreSQL.

Every event is made up and signed here with a made-up secret. The shape is that of the sample payloads in Razorpay's
documentation. Nothing calls Razorpay or Gemini. The database fixtures and the clock are those of test_worker.py.
"""
import hashlib
import hmac
import json
import re
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic import command
from fastapi.testclient import TestClient

import agent
import audit_log
import case_runner
import case_store
import engine
import limits
import razorpay_events
import razorpay_reasons
import waiting
import webhooks
from case_fixtures import _alembic, _rows
from case_store import CLAIM_SECONDS, RAZORPAY, CaseStore
from case_tables import cases
from case_tables import razorpay_events as events
from test_case_store import MESSY, WORK, _luck, _payment
from test_worker import _model, _named, _receive, _run_all, clock, ran, store  # noqa: F401 (fixtures)

HERE = Path(__file__).resolve().parent
SECRET = "a-made-up-secret-for-the-tests"
AT = 1_798_000_000
KNOWN = "2cd7d27cc6aeaabac2e6f1f8bf93f31f84fd2fa69b39c3e17fffa1c76c78ad55"
# What must never be found anywhere after an event was received.
PRIVATE = {"email": "asha.verma@example.com", "contact": "+919876543210", "vpa": "ashav@okbank", "name": "Asha Verma",
           "last4": "0153", "iin": "411111", "notes": "leave it at the blue gate", "auth": "828553"}


def event(kind: str = "payment.failed", payment: str = "pay_A1", order: str | None = "order_A1", **fields: Any) -> dict:
    """An event as Razorpay documents it, with private data in every place where it can be."""
    entity = {
        "id": payment, "entity": "payment", "amount": 150000, "currency": "INR",
        "status": kind.split(".")[1], "order_id": order, "invoice_id": None, "international": False, "method": "card",
        "captured": False, "description": PRIVATE["notes"], "card_id": "card_X1", "bank": None, "wallet": None,
        "card": {"id": "card_X1", "entity": "card", "name": PRIVATE["name"], "last4": PRIVATE["last4"],
                 "iin": PRIVATE["iin"], "network": "Visa", "type": "debit"},
        "vpa": PRIVATE["vpa"], "upi": {"vpa": PRIVATE["vpa"], "flow": "intent"}, "email": PRIVATE["email"],
        "contact": PRIVATE["contact"], "notes": {"to": PRIVATE["notes"]}, "error_code": "BAD_REQUEST_ERROR",
        "error_description": "Payment failed", "error_source": "customer", "error_step": "payment_authorization",
        "error_reason": "insufficient_funds", "acquirer_data": {"auth_code": PRIVATE["auth"]}, "created_at": AT}
    entity |= fields
    payload: dict[str, Any] = {"payment": {"entity": entity}}
    if kind == "order.paid":
        payload["order"] = {"entity": {"id": order, "entity": "order", "status": "paid", "receipt": "r1"}}
    return {"entity": "event", "account_id": "acc_X1", "event": kind, "contains": list(payload), "payload": payload,
            "created_at": AT + 1}


def sign(body: bytes, secret: str = SECRET) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def client(monkeypatch, database):
    monkeypatch.setenv(webhooks.SECRET_NAME, SECRET)
    monkeypatch.setattr(webhooks, "_database", database)
    return TestClient(webhooks.app)


@pytest.fixture
def send(client):
    """Send one signed event. Each gets an event id of its own, unless one is given."""
    numbers = iter(range(1, 10_000))

    def post(body: dict, event_id: str | None = None) -> Any:
        raw = json.dumps(body).encode()
        return client.post("/webhooks/razorpay", content=raw, headers={
            "x-razorpay-signature": sign(raw), "x-razorpay-event-id": event_id or f"evt_{next(numbers)}"})
    return post


def _case(store: CaseStore) -> dict[str, Any]:  # noqa: F811
    [row] = _rows(store.database, cases)
    return row


# ---- the signature ------------------------------------------------------------------------------------------------

def test_a_signed_event_is_saved_and_the_case_is_made_later_by_the_worker(send, store, ran):  # noqa: F811
    answer = send(event())
    assert (answer.status_code, answer.json()) == (200, {"status": "saved"})
    [saved] = _rows(store.database, events)
    assert saved["handled_at"] is None and _rows(store.database, cases) == [] and ran == []
    done = case_runner.run_next(store, None)
    assert done is not None and done.case_id is None and "case 1 was made" in done.said
    case = _case(store)
    assert (case["source"], case["reference"], case["amount_paise"], case["gateway_response"], case["status"]) == (
        RAZORPAY, "order_A1", 150_000, "insufficient_funds", "open")
    assert case["payment_method"] == "Card" and case["failed_at"] == datetime.fromtimestamp(AT, timezone.utc)
    _run_all(store)
    assert ran == ["send_recovery_message", "offer_alt_method", "mark_unresolved"]


def test_the_signature_is_the_one_that_razorpay_documents():
    """HMAC-SHA256 of the raw body with the secret as the key, in hex. The expected value was made with openssl."""
    assert webhooks.signature_is_right(b'{"event":"payment.failed"}', KNOWN, b"a-made-up-secret")
    assert not webhooks.signature_is_right(b'{"event": "payment.failed"}', KNOWN, b"a-made-up-secret")


@pytest.mark.parametrize("signature", [
    None, "", "0" * 64, "x", "\u00e9" * 64, sign(json.dumps(event()).encode(), "another-secret"),
    sign(json.dumps(event()).encode())[:-1], sign(json.dumps(event()).encode()) + "0"])
def test_a_missing_or_wrong_signature_is_refused_and_the_body_is_never_read(client, store, signature):  # noqa: F811
    headers = {"x-razorpay-event-id": "evt_1"}
    if signature is not None:
        headers["x-razorpay-signature"] = signature.encode("latin-1")
    with patch.object(webhooks, "read_event", side_effect=AssertionError("the body was read")):
        answer = client.post("/webhooks/razorpay", content=json.dumps(event()).encode(), headers=headers)
    assert answer.status_code == 401 and _rows(store.database, events) == []


def test_a_changed_body_is_refused(client, store):  # noqa: F811
    raw = json.dumps(event()).encode()
    for changed in (raw.replace(b"150000", b"150001"), raw + b" ", raw.replace(b": ", b":"), b""):
        assert changed != raw
        answer = client.post("/webhooks/razorpay", content=changed, headers={
            "x-razorpay-signature": sign(raw), "x-razorpay-event-id": "evt_1"})
        assert answer.status_code == 401
    assert _rows(store.database, events) == []


@pytest.mark.parametrize("secret", [None, "", "   ", webhooks.EXAMPLE_SECRET])
def test_without_a_real_secret_everything_is_refused(client, store, monkeypatch, secret):  # noqa: F811
    monkeypatch.delenv(webhooks.SECRET_NAME)
    if secret is not None:
        monkeypatch.setenv(webhooks.SECRET_NAME, secret)
    raw = json.dumps(event()).encode()
    for signed_with in ("", secret or "", SECRET):
        answer = client.post("/webhooks/razorpay", content=raw, headers={
            "x-razorpay-signature": sign(raw, signed_with), "x-razorpay-event-id": "evt_1"})
        assert answer.status_code == 503
    assert _rows(store.database, events) == []


def test_the_example_secret_is_the_one_in_the_example_file():
    assert f"{webhooks.SECRET_NAME}={webhooks.EXAMPLE_SECRET}\n" in (HERE / ".env.example").read_text(encoding="utf-8")


@pytest.mark.parametrize("stated", [True, False])
def test_a_very_large_body_is_refused_and_not_read_to_the_end(client, store, stated):  # noqa: F811
    size = webhooks.MAX_BODY_BYTES
    parts: list[int] = []

    def stream() -> Any:
        for _ in range(3):
            parts.append(1)
            yield b" " * size

    body = b" " * (size + 1) if stated else stream()                    # a stream states no length
    answer = client.post("/webhooks/razorpay", content=body, headers={"x-razorpay-signature": "0" * 64})
    assert answer.status_code == 413 and _rows(store.database, events) == []
    exact = json.dumps(event()).encode().ljust(size)
    answer = client.post("/webhooks/razorpay", content=exact, headers={
        "x-razorpay-signature": sign(exact), "x-razorpay-event-id": "evt_1"})
    assert answer.status_code == 200


def test_only_one_address_exists_and_it_only_takes_events(client):
    assert client.get("/webhooks/razorpay").status_code == 405
    for path in ("/", "/docs", "/redoc", "/openapi.json", "/cases"):
        assert client.get(path).status_code == 404


# ---- what the body may be -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    b"not json", b"[]", b"{}", b"\xff", b"[" * 60_000, b'{"event": 5}', b'{"event": "payment.failed"}',
    b'{"event": "payment.failed", "payload": []}', json.dumps(event(payment="pay_A 1; x")).encode(),
    json.dumps(event("payment.captured", "x", None)).encode()])
def test_a_signed_body_that_is_not_a_usable_event_is_refused_and_not_repeated(client, store, raw):  # noqa: F811
    answer = client.post("/webhooks/razorpay", content=raw, headers={
        "x-razorpay-signature": sign(raw), "x-razorpay-event-id": "evt_1"})
    assert answer.status_code == 400 and _rows(store.database, events) == []
    assert "pay_A 1" not in answer.text


@pytest.mark.parametrize("event_id", ["", "with space", "x" * 101])
def test_an_event_without_a_usable_event_id_is_refused(client, store, event_id):  # noqa: F811
    raw = json.dumps(event()).encode()
    answer = client.post("/webhooks/razorpay", content=raw, headers={
        "x-razorpay-signature": sign(raw), "x-razorpay-event-id": event_id})
    assert answer.status_code == 400 and _rows(store.database, events) == []


def test_news_that_we_do_not_use_gets_a_200_so_razorpay_does_not_turn_the_webhook_off(send, store):  # noqa: F811
    for kind in ("refund.created", "payment.pending", "payment.downtime.started"):
        assert send(event(kind)).json() == {"status": "not used"}
    assert _rows(store.database, events) == []


def test_if_the_database_is_down_razorpay_is_asked_to_send_it_again(send, monkeypatch, capsys):
    nobody = case_store.connect("postgresql://user:hidden-word@127.0.0.1:1/none")
    monkeypatch.setattr(webhooks, "_database", nobody)
    answer = send(event())
    assert answer.status_code == 503
    assert "hidden-word" not in answer.text + capsys.readouterr().out


# ---- duplicates ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ids", ["the same event id", "a new event id each time"])
def test_the_same_event_20_times_at_once_is_one_case_with_each_action_once(send, store, ran, ids):  # noqa: F811
    start = threading.Barrier(20)

    def one(number: int) -> str:
        start.wait(timeout=30)
        return send(event(), "evt_1" if ids == "the same event id" else f"evt_new{number}").json()["status"]

    with ThreadPoolExecutor(20) as pool:
        said = sorted(pool.map(one, range(20)))
    assert said == ["already saved"] * 19 + ["saved"]
    _run_all(store)
    assert len(_rows(store.database, events)) == len(_rows(store.database, cases)) == 1
    assert ran == ["send_recovery_message", "offer_alt_method", "mark_unresolved"]
    assert send(event(), "evt_much_later").json() == {"status": "already saved"}
    assert _run_all(store) == 0


def test_a_repeat_by_payment_id_does_not_swallow_other_news_about_that_payment(send, store):  # noqa: F811
    for kind in ("payment.failed", "payment.authorized", "payment.captured", "order.paid"):
        assert send(event(kind)).json() == {"status": "saved"}
        assert send(event(kind)).json() == {"status": "already saved"}


def test_one_event_id_for_two_different_things_is_reported_and_changes_nothing(send, store):  # noqa: F811
    send(event(), "evt_1")
    before = _rows(store.database, events)
    assert send(event("payment.captured"), "evt_1").status_code == 409
    assert _rows(store.database, events) == before


def test_an_event_that_was_being_handled_in_a_crash_is_handled_again_without_a_second_case(send, store):  # noqa: F811
    send(event())
    with patch.object(razorpay_events, "log_event"), patch.object(
            razorpay_events, "_new_case", _then_crash(razorpay_events._new_case)), pytest.raises(engine.NotSaved):
        case_runner.run_next(store, None)
    assert len(_rows(store.database, cases)) == 1 and _rows(store.database, events)[0]["handled_at"] is None
    done = case_runner.run_next(store, None)
    assert done is not None and "already there" in done.said and len(_rows(store.database, cases)) == 1


def _then_crash(real: Callable[..., Any]) -> Callable[..., Any]:
    def run(*args: Any) -> Any:
        real(*args)
        raise RuntimeError("the program stops here")
    return run


# ---- paid ---------------------------------------------------------------------------------------------------------

PAID = ["payment.authorized", "payment.captured", "order.paid"]


@pytest.mark.parametrize("kind", PAID)
@pytest.mark.parametrize("handled_between", [True, False])
def test_paid_before_failed_makes_no_case(send, store, ran, kind, handled_between):  # noqa: F811
    send(event(kind))
    if handled_between:
        _run_all(store)
    send(event())
    _run_all(store)
    assert _rows(store.database, cases) == [] and ran == []
    assert _rows(store.database, events)[1]["outcome"] == "already paid, so no case was made"


@pytest.mark.parametrize("kind", PAID)
@pytest.mark.parametrize("same_payment", [True, False])
def test_paid_during_a_wait_closes_the_case_and_nothing_reopens_it(
        send, store, clock, ran, kind, same_payment):  # noqa: F811
    """The customer may pay with the same payment, or with a new one for the same order."""
    send(event(error_reason="bank_technical_error"))
    _run_all(store)
    assert _case(store)["next_run_at"] is not None and ran == []
    send(event(kind, "pay_A1" if same_payment else "pay_B2"))
    clock.forward(minutes=5)                                            # both are due now: the event goes first
    _run_all(store)
    case = _case(store)
    assert (case["status"], case["close_reason"], case["next_run_at"]) == ("paid_outside", "paid_outside_bharpai", None)
    send(event(error_reason="bank_technical_error"))                    # a late resend with a new event id
    send(event(payment="pay_C3"))                                       # and an old failure of the same order
    clock.forward(days=1)
    _run_all(store)
    assert ran == [] and _case(store) == case and waiting.lines(store) == ["0 cases waiting for a person"]


@pytest.mark.parametrize("kind", PAID)
def test_another_order_or_payment_is_not_closed(send, store, clock, ran, kind):  # noqa: F811
    send(event(error_reason="bank_technical_error"))
    send(event(payment="pay_N1", order=None, error_reason="bank_technical_error"))
    _receive(store, _payment())                                         # and a case that did not come from Razorpay
    _run_all(store)
    send(event(kind, "pay_Z9", "order_Z9"))
    if kind != "order.paid":
        send(event(kind, "pay_Z8", None))
    _run_all(store)
    assert {r["status"] for r in _rows(store.database, cases)} == {"open"}
    clock.forward(minutes=5)
    _run_all(store)
    assert ran == ["retry_payment"] * 3


def _while_an_action_runs(do: Callable[[], Any], result: dict | None = None) -> Any:
    """The next action takes a while, and this happens meanwhile."""
    real, runs = agent.execute_tool, []

    def execute(name: str, args: dict, case: Any) -> dict:
        runs.append(name)
        if len(runs) == 1:
            do()
        return result or real(name, args, case)

    return patch.object(agent, "execute_tool", execute)


@pytest.mark.parametrize("kind", PAID)
@pytest.mark.parametrize("handled", ["by another worker", "not yet"])
def test_paid_during_an_action_lets_it_finish_and_starts_nothing_new(send, store, ran, kind, handled):  # noqa: F811
    def pay() -> None:
        send(event(kind))
        if handled == "by another worker":
            done = case_runner.run_next(CaseStore(store.database, store._clock), None)
            assert done is not None and "1 left to the worker" in done.said

    send(event())
    case_runner.run_next(store, None)
    with _while_an_action_runs(pay):
        case_runner.run_next(store, None)
    assert ran == ["send_recovery_message"]
    case = _case(store)
    assert (case["status"], case["claimed_by"], case["next_run_at"]) == ("paid_outside", None, None)
    saved = store.load(case["id"])
    assert [(e["action"], e["outcome"]) for e in saved.case.trail] == [("send_recovery_message", "executed")]
    _run_all(store)
    assert ran == ["send_recovery_message"] and _case(store)["status"] == "paid_outside"


def test_paid_while_an_action_recovers_the_payment_goes_to_a_person(send, store, clock):  # noqa: F811
    """The customer may have paid twice."""
    send(event(error_reason="bank_technical_error"))
    _run_all(store)
    clock.forward(minutes=5)
    with _luck(WORK), _while_an_action_runs(lambda: send(event("payment.captured"))):
        case_runner.run_next(store, None)
    assert _case(store)["status"] == "needs_check"
    assert "check_for_a_double_payment" in _case(store)["close_reason"]


def test_paid_while_gemini_is_asked_starts_no_action(send, store, ran):  # noqa: F811
    send(event(error_reason="payment_failed"))
    case_runner.run_next(store, None)

    def ask(*_args: Any, **_kwargs: Any) -> Any:
        send(event("payment.captured"))
        return _named("insufficient_funds")

    with patch.object(engine, "call_with_retry", ask):
        case_runner.run_next(store, object())
    assert ran == [] and _case(store)["status"] == "paid_outside"


@pytest.mark.parametrize("reason", ["insufficient_funds", "bank_technical_error"])
def test_paid_after_the_worker_took_the_job_but_before_the_action(send, store, ran, reason):  # noqa: F811
    """The last possible moment: the check is in the transaction that starts, or plans, the action."""
    send(event(error_reason=reason))
    _run_all_events(store)
    recorder = store.claim_next()
    send(event("payment.captured"))
    with pytest.raises(case_store.Paused):
        case_runner.payment_agent.run_case(None, recorder.case, recorder)
    assert ran == [] and _case(store)["status"] == "paid_outside" and _rows(store.database) == []


def test_a_paid_event_that_nobody_handled_yet_already_stops_the_next_action(send, store, ran):  # noqa: F811
    """The worker takes the job without looking at the events first."""
    send(event())
    _run_all_events(store)
    send(event("payment.captured"))
    assert case_runner.work_on(store, None, _case(store)["id"]) is False
    assert ran == [] and _case(store)["status"] == "paid_outside"


def _run_all_events(store: CaseStore) -> None:  # noqa: F811
    while razorpay_events.handle_next(store) is not None:
        pass


@pytest.mark.parametrize("fields, before", [
    ({"amount": 900_000}, "pending_approval"), ({"amount": None}, "needs_check"), ({}, "unresolved")])
def test_paid_also_closes_a_case_that_waits_for_a_person_or_gave_up(send, store, ran, fields, before):  # noqa: F811
    send(event(**fields, error_reason="insufficient_funds" if before == "unresolved" else "card_declined"))
    _run_all(store)
    assert _case(store)["status"] == before
    send(event("order.paid"))
    _run_all(store)
    assert _case(store)["status"] == "paid_outside" and store.waiting() == []


def test_a_recovered_case_stays_recovered(send, store, clock):  # noqa: F811
    send(event(error_reason="bank_technical_error"))
    _run_all(store)
    clock.forward(minutes=5)
    with _luck(WORK):
        _run_all(store)
    send(event("payment.captured"))
    _run_all(store)
    assert _case(store)["status"] == "resolved"


@pytest.mark.parametrize("order", ["the claim ends first", "paid first"])
def test_an_action_with_an_unknown_result_still_goes_to_a_person_when_paid(send, store, clock, order):  # noqa: F811
    send(event())
    _run_all_events(store)
    recorder = store.claim_next()
    recorder.starting(recorder.case, 1, "send_recovery_message", {}, {"decided_by": "rule"})     # and then a crash
    if order == "the claim ends first":
        clock.forward(seconds=CLAIM_SECONDS)
        _run_all(store)
    send(event("payment.captured"))
    _run_all(store)
    clock.forward(seconds=CLAIM_SECONDS)
    _run_all(store)
    assert _case(store)["status"] == "needs_check" and _case(store)["close_reason"] == (
        "paid_outside_bharpai_but_stopped_during_send_recovery_message_so_check_if_it_ran")


# ---- the case -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fields, problem", [
    ({"amount": None}, "missing"), ({"amount": 0}, "zero"), ({"amount": -5}, "negative"),
    ({"amount": "100"}, "missing"),
    ({"amount": True}, "missing"), ({"amount": 10 ** 30}, "missing"), ({"amount": 10 ** 17}, "too_large"),
    ({"currency": "USD"}, "not_in_rupees"), ({"currency": None}, "not_in_rupees")])
def test_a_payment_without_a_usable_amount_in_rupees_goes_to_a_person(send, store, ran, fields, problem):  # noqa: F811
    send(event(**fields))
    _run_all(store)
    assert (_case(store)["status"], _case(store)["amount_problem"]) == ("needs_check", problem) and ran == []


@pytest.mark.parametrize("paise", [1, 29, 123_456, 485_152, 499_999, 500_000])
def test_the_amount_stays_exact(send, store, paise):  # noqa: F811
    send(event(amount=paise, error_reason="card_declined"))
    _run_all_events(store)
    assert _case(store)["amount_paise"] == paise


# ---- the reasons --------------------------------------------------------------------------------------------------

def test_every_mapped_reason_is_documented_and_leads_to_a_clear_code():
    documented = set((HERE / "test_data" / "razorpay_reasons.txt").read_text(encoding="utf-8").split())
    assert len(documented) > 100 and set(razorpay_reasons.CODE_FOR_REASON) <= documented
    assert set(razorpay_reasons.CODE_FOR_REASON.values()) == set(limits.RETRY_LIMIT_BY_CAUSE)
    for reason in documented:
        text = razorpay_reasons.gateway_text(reason, "Payment failed")
        clear = limits.classify_cause(text) != limits.UNKNOWN_CAUSE
        assert clear == (reason in razorpay_reasons.CODE_FOR_REASON), reason


@pytest.mark.parametrize("reason, description", [
    ("Insufficient_Funds", None), ("insufficient_funds ", None), ("insufficient funds", None), (None, "card_declined"),
    (None, None), ("payment_timed_out", None), ("payment_failed", "insufficient_funds"), ("network_timeout", None)])
def test_anything_else_is_messy_also_if_it_looks_like_a_code(send, store, reason, description):  # noqa: F811
    send(event(error_reason=reason, error_description=description))
    _run_all_events(store)
    text = _case(store)["gateway_response"]
    assert ": " in text and limits.classify_cause(text) == limits.UNKNOWN_CAUSE


def test_a_messy_reason_is_read_by_the_ai_once_with_razorpays_words(send, store, ran):  # noqa: F811
    send(event(error_reason="payment_timed_out", error_description="Payment was not completed on time."))
    model, calls = _model(_named("insufficient_funds"))
    with model:
        _run_all(store, object())
    assert _case(store)["gateway_response"] == "payment_timed_out: Payment was not completed on time."
    assert len(calls) == 1 and ran[0] == "send_recovery_message"


# ---- privacy ------------------------------------------------------------------------------------------------------

LEAKY = ("Declined for ASHA  Verma, asha.verma@example.com / other.person@mail.in, UPI ashav@okbank or x.y-9@ybl, card "
         "4111 1111 1111 1111 (4111-1111-1111-1111, ending 0153), phone +91 98765 43210 or (022) 2345-6789, "
         "\uff21\uff53\uff48\uff41 a\u200bsha\uff20okbank see https://bank-page.test/r?e=asha error 504")


def without_our_own_numbers(text: str) -> str:
    """Without our times and random ids. Their digits can look like a part of a card number by chance. No private data
    has the shape of a whole time or id, so nothing else is taken out."""
    return re.sub(r"datetime\.datetime\([0-9, ]+|\d{4}-\d\d-\d\dT[0-9:.]+|\b[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"
                  r"|\b[0-9a-f]{32}\b", " ", text)


def test_only_whole_times_and_ids_are_taken_out_before_the_search():
    private = " ".join([*PRIVATE.values(), LEAKY, "4111111111111111", "2026-12-30 4111"])
    assert without_our_own_numbers(private) == private
    ours = f"{datetime.now(timezone.utc)!r} {datetime.now(timezone.utc).isoformat()} {uuid.uuid4()} {uuid.uuid4().hex}"
    assert "4111" not in without_our_own_numbers(ours.replace(ours[-4:], "4111"))


def test_private_data_is_never_saved_logged_or_answered(send, store, ran, capsys):  # noqa: F811
    seen = [send(event(error_reason="payment_failed", error_description=LEAKY)).text]
    seen += [send(event(kind, "pay_B2", "order_B2", error_description=LEAKY)).text for kind in PAID]
    with _model(_named("insufficient_funds"))[0]:
        _run_all(store, object())
    with store.database.begin() as db:
        tables = db.scalars(sa.text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")).all()
        seen += [str(db.execute(sa.text(f"SELECT * FROM {name}")).all()) for name in tables]
    assert "razorpay_events" in tables
    seen += [capsys.readouterr().out, Path(audit_log.LOG_PATH).read_text(encoding="utf-8")]
    everything = without_our_own_numbers(" ".join(seen)).lower()
    for word in (*PRIVATE.values(), "asha", "verma", "okbank", "ybl", "other.person", "4111", "1111", "98765", "43210",
                 "2345", "0153", "bank-page", "card_x1", "acc_x1", MESSY):
        assert word.lower() not in everything, word
    text = _case(store)["gateway_response"]
    assert text.startswith("payment_failed: Declined for [removed]") and text.endswith("error 504")


def test_for_a_paid_event_only_ids_and_times_are_saved(send, store):  # noqa: F811
    send(event("payment.captured"))
    [row] = _rows(store.database, events)
    assert {name for name, value in row.items() if value is not None} == {
        "id", "event_id", "event_type", "payment_id", "order_id", "happened_at", "received_at"}


@pytest.mark.parametrize("reason", ["asha_verma", "ashav@okbank", "9876543210", "code_4111111111111111", "x" * 101])
def test_a_reason_that_is_not_a_plain_code_is_not_saved(send, store, reason):  # noqa: F811
    send(event(error_reason=reason, contact="asha_verma"))
    assert _rows(store.database, events)[0]["reason"] is None


def test_a_very_long_text_is_cut_quickly_and_never_inside_an_address():
    long = "word " * 399 + "asha.verma@example.com " + "a" * 60_000
    found = razorpay_events.clean_text(long, {})
    assert found is not None and len(found) <= razorpay_events.MAX_DESCRIPTION and "asha" not in found


# ---- the migration ------------------------------------------------------------------------------------------------

def test_the_fourth_migration_can_be_undone_and_a_paid_case_stays_closed(send, store, clock, ran):  # noqa: F811
    send(event())
    send(event(payment="pay_U1", order="order_U1", currency="USD"))
    _run_all_events(store)
    send(event("payment.captured"))
    _run_all(store)
    assert {r["status"] for r in _rows(store.database, cases)} == {"paid_outside", "needs_check"}
    _alembic(store.database, (command.downgrade, "0003"))
    with store.database.begin() as db:
        assert list(db.scalars(sa.text("SELECT status FROM cases ORDER BY id"))) == ["unresolved", "needs_check"]
    _alembic(store.database, (command.upgrade, "head"))
    assert _run_all(store) == 0 and ran == []


@pytest.mark.parametrize("change", [
    {"event_type": "refund.created"}, {"payment_id": None}, {"event_id": None}, {"description": "x" * 1001},
    {"event_type": "order.paid"}, {"handled_at": sa.func.now()}, {"event_id": "evt_1"}, {"payment_id": "pay_1"}])
def test_the_database_itself_refuses_bad_or_repeated_events(database, change):
    good = {"event_id": "evt_1", "event_type": "payment.failed", "payment_id": "pay_1", "reason": "x"}
    with database.begin() as db:
        db.execute(sa.insert(events).values(**good))
    # Another event, except for what the test changes: a repeated event id or payment id is refused by a unique rule.
    other = good | {"event_id": "evt_9", "payment_id": "pay_9"} | change
    with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
        db.execute(sa.insert(events).values(**other))
