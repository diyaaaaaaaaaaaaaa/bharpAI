"""
The test run in Razorpay's test mode, first without Razorpay: the five runs A to E, and the tools for them
(local_shop.py, check_public_address.py, event_shape.py, case_story.py).

Razorpay is the fake of test_razorpay.py. The events go through the real webhook app, signed with a made-up secret, and
the worker is the real one. The clock is moved by the test. conftest.py blocks the network.
"""
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from fastapi import FastAPI
from fastapi.testclient import TestClient

import case_story
import check_public_address
import engine
import event_shape
import local_shop
import webhooks
from case_fixtures import _alembic, _rows
from case_store import RAZORPAY, CaseStore, DatabaseNotSetUp
from case_tables import cases, outbox, payment_links, razorpay_events
from razorpay_actions import Razorpay
from razorpay_api import RazorpayApi, SettingsRefused
from test_razorpay import GOOD, KEY, KEY_SECRET, TIMEOUT, FakeRazorpay, _api, rzp_event
from test_webhooks import PRIVATE, client, event, send  # noqa: F401 (fixtures)
from test_worker import _model, _named, _run_all, clock  # noqa: F401 (fixtures)

HERE = Path(__file__).resolve().parent
WAIT = 10                                           # minutes, as in the test run
# Two clear codes that Razorpay documents, one for each kind of rule. In the real runs every failure said UNCLEAR.
DECLINED, GATEWAY, UNCLEAR = "card_declined", "gateway_technical_error", "payment_failed"


@pytest.fixture
def rzp():
    return FakeRazorpay()


@pytest.fixture
def store(database, clock, rzp):  # noqa: F811
    return CaseStore(database, clock, Razorpay(_api(rzp), WAIT, pause=lambda _seconds: None))


@pytest.fixture(autouse=True)
def _files_in_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(local_shop, "ORDERS_FILE", tmp_path / "runs" / "shop_orders.jsonl")
    monkeypatch.setattr(event_shape, "FOLDER", tmp_path / "runs" / "event_shapes")
    monkeypatch.delenv(event_shape.SWITCH, raising=False)


def _browser(app: FastAPI, address: str = "127.0.0.1", **headers: str) -> TestClient:
    return TestClient(app, base_url=f"http://{local_shop.ADDRESS}", client=(address, 50_000), headers=headers)


@pytest.fixture
def shop(rzp):
    return _browser(local_shop.shop(KEY, _api(rzp)))


def _order(shop: TestClient, size: str = "small") -> str:
    page = shop.post(f"/orders/{size}")
    assert page.status_code == 200
    [order] = set(re.findall(r"order_\d{14}", page.text))
    return order


def _fail(send: Any, rzp: FakeRazorpay, order: str, reason: str, payment: str = "pay_A1",  # noqa: F811
          paise: int = 50_000, **more: Any) -> Any:
    rzp.failed(payment, order)
    return send(event(payment=payment, order=order, error_reason=reason, amount=paise), **more)


def _story(store: CaseStore, which: str = "") -> str:
    lines = case_story.story(store, which)
    assert lines is not None
    return "\n".join(lines)


def _count(store: CaseStore, table: sa.Table) -> int:
    return len(_rows(store.database, table))


# ---- the five runs ------------------------------------------------------------------------------------------------

def test_run_a_the_link_is_paid_and_the_case_is_recovered(send, store, rzp, shop):  # noqa: F811
    order = _order(shop)
    _fail(send, rzp, order, DECLINED)
    _run_all(store)
    before = _story(store)
    assert "STATUS: OPEN. The next step is due at" in before and "The open link: https://rzp.io/rzp/Test1" in before
    assert "The cause is card declined. Decision: offer another way to pay. The rules allowed it." in before
    link = rzp.pay_link()
    for kind in ("payment.authorized", "payment.captured", "payment_link.paid"):
        send(rzp_event(link, kind))
    _run_all(store)
    after = _story(store)
    assert "STATUS: RECOVERED. Razorpay confirmed that our payment link was paid." in after
    assert "Payment links: 1. Messages saved: 1. Messages sent: 0." in after and "The open link" not in after
    assert rzp.count("POST payment_links") == 1


def _real_event(which: str, **values: Any) -> dict[str, Any]:
    """A real event of run D: the fields that Razorpay sent, with made-up values. No field may be added."""
    body = json.loads((HERE / "test_data" / "razorpay_run_d_events.json").read_text(encoding="utf-8"))[which]
    entity = body["payload"]["payment"]["entity"]
    values |= {"amount": 50_000, "currency": "INR", "status": "failed", "method": "card", "error_reason": UNCLEAR,
               "error_code": "BAD_REQUEST_ERROR", "error_description": "Payment failed", "created_at": 1_798_700_000}
    assert values.keys() <= entity.keys()
    entity |= values
    return body | {"event": "payment.failed", "created_at": 1_798_700_001}


def test_run_d_with_the_real_events_ends_with_a_person_and_no_second_message(
        send, store, clock, rzp, shop):  # noqa: F811
    order = _order(shop)
    rzp.failed("pay_D1", order)
    send(_real_event("first_failure", id="pay_D1", order_id=order))
    model, calls = _model(_named("unclear"))
    with model:
        _run_all(store, object())
        assert "The cause is unclear. Decision: ask for the payment again. It waits until" in _story(store)
        clock.forward(minutes=5)
        _run_all(store, object())
        link = rzp.pay_link("failed", "pay_D2")
        send(_real_event("failure_through_our_link", id="pay_D2", order_id=link["order_id"],
                         description="#" + link["id"].removeprefix("plink_"), notes={"bharpai": link["reference_id"]}))
        _run_all(store, object())
        assert "Reason: payment_failed. It was a try through our own link" in _story(store)
        assert _count(store, cases) == _count(store, outbox) == 1
        for _ in range(3):
            clock.forward(minutes=WAIT)
            _run_all(store, object())
    said = _story(store)
    assert "STATUS: HANDED TO A PERSON." in said and "Payment links: 1. Messages saved: 1. Messages sent: 0." in said
    assert _rows(store.database, payment_links)[0]["state"] == "cancelled" and rzp.count("POST payment_links") == 1
    assert _count(store, cases) == 1 and len(calls) == 1                # the AI was asked about the first failure only


def test_the_saved_files_of_the_real_runs_hold_no_real_id_and_nothing_private():
    files = [*(HERE / "saved_razorpay_run").iterdir(), HERE / "test_data" / "razorpay_run_d_events.json"]
    assert len(files) == 3
    for file in files:
        text = re.sub(r"\b(pay|order|card|acc)_MadeUp\d{8}\b|#MadeUp\d{8}|\b0{31}\d-1\b", "",
                      file.read_text(encoding="utf-8"))
        for private in (r"\b(pay|order|plink|acc|cust|card|inv|token|evt)_[A-Za-z0-9]{6,}", r"rzp_|rzp\.io|https?://",
                        r"\S@\S", r"\d{5,}", r"#\w"):
            found = [one for one in re.finditer(private, text) if one[0] != "card_declined"]
            assert not found, (file.name, private)


@pytest.mark.parametrize("same_id", [True])
def test_run_e_the_same_event_again_changes_nothing(send, store, rzp, shop, capsys, same_id):  # noqa: F811
    order = _order(shop, "large")
    first = _fail(send, rzp, order, DECLINED, paise=600_000, event_id="evt_E1")
    _run_all(store)
    before = _story(store)
    again = _fail(send, rzp, order, DECLINED, paise=600_000, event_id="evt_E1" if same_id else "evt_E2")
    _run_all(store)
    assert (first.json(), again.json()) == ({"status": "saved"}, {"status": "already saved"})
    said = capsys.readouterr().out
    assert "[WEBHOOK] 200: saved" in said and "[WEBHOOK] 200: already saved" in said
    assert _story(store) == before and _count(store, cases) == 1 and rzp.links == {}


# ---- the test shop ------------------------------------------------------------------------------------------------

def test_the_page_opens_razorpays_window_and_never_has_the_secret(shop, rzp, capsys):
    start, page = shop.get("/"), shop.post("/orders/small")
    assert str(page.url).endswith("/pay/order_00000000000001")
    assert '<script src="https://checkout.razorpay.com/v1/checkout.js">' in page.text
    found = re.search(r"const options = (\{.*\});", page.text)
    assert found is not None
    assert json.loads(found[1]) == {"key": KEY, "order_id": "order_00000000000001", "amount": 50_000, "currency": "INR",
                                    "name": "BharpAI test shop", "description": "Test order"}
    assert "Rs 500.00" in page.text and page.headers["cache-control"] == "no-store"
    written = local_shop.ORDERS_FILE.read_text(encoding="utf-8")
    everything = start.text + page.text + str(page.headers) + capsys.readouterr().out + written
    assert KEY_SECRET not in everything and KEY not in written
    assert json.loads(written)["receipt"] == rzp.orders["order_00000000000001"]["receipt"]


@pytest.mark.parametrize("change", [
    {"host": "some-words.share.example.com"}, {"origin": "https://bad.example"}])
def test_the_shop_refuses_everything_that_does_not_come_from_this_computer(rzp, change):
    app = local_shop.shop(KEY, _api(rzp))
    for answer in (_browser(app, **change).get("/"), _browser(app, **change).post("/orders/small"),
                   _browser(app, "192.168.1.7").get("/")):
        assert answer.status_code == 403 and KEY not in answer.text
    assert rzp.calls == [] and not local_shop.ORDERS_FILE.exists()


@pytest.mark.parametrize("key", ["rzp_live_MadeUp123456"])
def test_the_shop_only_starts_with_a_test_key(monkeypatch, capsys, key):
    for name, value in (GOOD | {"RAZORPAY_TEST_KEY_ID": key}).items():
        monkeypatch.setenv(name, value)
    with patch.object(local_shop.uvicorn, "run", side_effect=AssertionError("it started")):
        assert local_shop.main() == 1
    said = capsys.readouterr().out
    assert KEY_SECRET not in said and (not key or key not in said)
    if key.startswith("rzp_live_"):
        with pytest.raises(SettingsRefused):
            RazorpayApi(key, KEY_SECRET)


@pytest.mark.parametrize("answer, orders, status", [(("after", TIMEOUT), 1, 200), (TIMEOUT, 0, 502)])
def test_an_order_with_an_unknown_result_is_looked_up_and_never_made_twice(shop, rzp, answer, orders, status):
    rzp.next("POST orders", answer)
    page = shop.post("/orders/small")
    assert page.status_code == status and len(rzp.orders) == orders and rzp.count("POST orders") == 1
    assert rzp.count("GET orders") == (0 if answer in (400, 401) else 1) and "asha" not in page.text


# ---- the public address -------------------------------------------------------------------------------------------

ADDRESS = "https://some-words.share.example.com"


def _through(app: FastAPI | None, problem: Any = None) -> httpx.MockTransport:
    """The public address, with this app behind it."""
    inside = TestClient(app, base_url=ADDRESS, follow_redirects=False) if app is not None else None

    def answer(request: httpx.Request) -> httpx.Response:
        if inside is None:
            if isinstance(problem, Exception):
                raise problem
            return httpx.Response(problem, text="error code: 1033")
        got = inside.request(request.method, request.url.path, content=request.content)
        return httpx.Response(got.status_code, content=got.content)
    return httpx.MockTransport(answer)


def test_only_the_webhook_answers_at_the_public_address(client, capsys):  # noqa: F811
    assert check_public_address.main([ADDRESS + "/"], _through(webhooks.app)) == 0
    assert f"The address for Razorpay is: {ADDRESS}/webhooks/razorpay" in capsys.readouterr().out
    assert check_public_address.main([ADDRESS, "--closed"], _through(webhooks.app)) == 1
    assert "NOT CLOSED" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["https://localhost"]])
def test_only_a_public_https_address_is_checked(args):
    assert check_public_address.main(args, _through(None, AssertionError("it asked"))) == 2


# ---- the shape of an event ----------------------------------------------------------------------------------------


def test_the_shape_is_only_saved_if_asked_for_and_only_for_a_signed_failed_payment(
        client, send, store, monkeypatch, capsys):  # noqa: F811
    send(event())
    monkeypatch.setenv(event_shape.SWITCH, "yes")
    send(event("payment.captured", "pay_B1", "order_B1"))
    client.post("/webhooks/razorpay", content=json.dumps(event()).encode(), headers={"x-razorpay-signature": "0" * 64})
    assert not event_shape.FOLDER.exists()
    send(event(payment="pay_C1", order="order_C1"))
    [file] = event_shape.FOLDER.iterdir()
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert (saved["names_our_link_by_its_id"], saved["names_our_link_by_our_key"]) == (False, False)
    said = capsys.readouterr().out
    assert file.name in said and "does not name our link" in said
    for word in PRIVATE.values():
        assert word not in said + file.read_text(encoding="utf-8")


# ---- the story ----------------------------------------------------------------------------------------------------


def test_the_story_shows_no_private_data_and_no_free_text(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_P1", "payment_failed")
    _run_all(store)
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(customer_name=PRIVATE["name"], customer_id=PRIVATE["contact"],
                                           status="escalated", next_run_at=None, close_reason="Asha asked for a call"))
    said = _story(store)
    for word in (*PRIVATE.values(), "Asha", "Example Store", KEY, KEY_SECRET):
        assert word not in said
    assert "STATUS: HANDED TO A PERSON." in said and _rows(store.database, cases)[0]["source"] == RAZORPAY


# ---- the extra error fields of Razorpay ---------------------------------------------------------------------------

EXTRA = {"error_code": "GATEWAY_ERROR", "error_source": "issuer_bank", "error_step": "payment_authorization"}


@pytest.mark.parametrize("name", ["error_source"])
@pytest.mark.parametrize("bad", [5, "two words", PRIVATE["email"]])
def test_an_extra_field_with_another_shape_or_private_data_is_left_out(send, store, rzp, name, bad):  # noqa: F811
    assert send(event(**EXTRA | {name: bad})).json() == {"status": "saved"}
    [saved] = _rows(store.database, razorpay_events)
    assert {one: saved[one] for one in EXTRA} == EXTRA | {name: None}


@pytest.mark.parametrize("reason", [UNCLEAR])
def test_the_extra_fields_change_no_decision_and_the_ai_does_not_get_them(send, store, clock, rzp, reason):  # noqa: F811
    asked: list[str] = []

    def ask(_client: Any, contents: Any, *_: Any, **__: Any) -> Any:
        asked.append(str(contents))
        return _named("unclear")

    told: list[dict[str, Any]] = [EXTRA, dict.fromkeys(EXTRA), {
        "error_code": "insufficient_funds", "error_source": "customer", "error_step": "network_timeout"}]
    for number, more in enumerate(told, 1):
        rzp.failed(f"pay_X{number}", f"order_X{number}")
        send(event(payment=f"pay_X{number}", order=f"order_X{number}", error_reason=reason, **more))
    with patch.object(engine, "call_with_retry", ask):
        for _ in range(12):
            _run_all(store, object())
            clock.forward(minutes=WAIT)
    rows = _rows(store.database, cases)
    assert len({(row["status"], row["close_reason"], row["gateway_response"]) for row in rows}) == 1 and len(rows) == 3
    done = [[(s["action"], s["input"], s["outcome"], s["cause"]) for s in _rows(store.database)
             if s["case_id"] == row["id"]] for row in rows]
    assert done[0] == done[1] == done[2] and len(done[0]) >= 2
    assert len(asked) == (3 if reason == UNCLEAR else 0)
    assert not any(word in text for text in asked for word in EXTRA.values())


def test_the_worker_asks_for_the_new_tables_if_they_are_old(database, store):
    _alembic(database, (command.downgrade, "0005"))
    with pytest.raises(DatabaseNotSetUp, match="alembic upgrade head"):
        store.check()
    _alembic(database, (command.upgrade, "head"))
    store.check()
