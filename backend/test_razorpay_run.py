"""
The test run in Razorpay's test mode, first without Razorpay: the five runs A to E, and the tools for them
(local_shop.py, check_public_address.py, event_shape.py, case_story.py).

Razorpay is the fake of test_razorpay.py. The events go through the real webhook app, signed with a made-up secret, and
the worker is the real one. The clock is moved by the test. conftest.py blocks the network.
"""
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dotenv
import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api
import case_story
import check_public_address
import engine
import event_shape
import local_shop
import webhooks
import worker
from case_fixtures import _alembic, _rows
from case_store import RAZORPAY, CaseStore, DatabaseNotSetUp
from case_tables import cases, outbox, payment_links, razorpay_events
from razorpay_actions import Razorpay
from razorpay_api import RazorpayApi, SettingsRefused
from razorpay_events import read_event
from test_razorpay import GOOD, KEY, KEY_SECRET, TIMEOUT, FakeRazorpay, _api, rzp_event
from test_webhooks import PRIVATE, client, event, send  # noqa: F401 (fixtures)
from test_worker import _model, _named, _run_all, clock  # noqa: F401 (fixtures)

HERE = Path(__file__).resolve().parent
REAL_FOLDERS = event_shape.FOLDER, local_shop.ORDERS_FILE.parent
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


def test_run_b_paid_before_the_link_is_made_closes_the_case_without_a_link(send, store, clock, rzp, shop):  # noqa: F811
    order = _order(shop)
    _fail(send, rzp, order, GATEWAY)
    _run_all(store)
    before = _story(store)
    assert "Decision: ask for the payment again. It waits until" in before and "Payment links: 0" in before
    rzp.payments["pay_A2"] = {"id": "pay_A2", "order_id": order, "status": "captured"}
    rzp.orders[order]["status"] = "paid"
    for kind in ("payment.authorized", "payment.captured", "order.paid"):
        send(event(kind, "pay_A2", order))
    _run_all(store)
    clock.forward(days=2)
    assert _run_all(store) == 0
    after = _story(store)
    assert "STATUS: CLOSED, PAID WITHOUT BHARPAI." in after and "It never ran." in after
    assert "payment.captured: the customer paid the original order." in after
    assert "Payment links: 0. Messages saved: 0." in after and rzp.links == {}


def test_run_c_above_5000_rupees_is_held_and_no_link_is_made(send, store, clock, rzp, shop):  # noqa: F811
    order = _order(shop, "large")
    _fail(send, rzp, order, DECLINED, paise=600_000)
    _run_all(store)
    clock.forward(days=2)
    assert _run_all(store) == 0
    after = _story(store)
    assert "The approval rule stopped it: Rs 6,000.00 is above Rs 5,000. Nothing ran" in after
    assert "STATUS: HELD, A PERSON MUST DECIDE." in after and "Payment links: 0. Messages saved: 0." in after
    assert rzp.links == {}


def test_run_d_a_failed_try_on_our_own_link_starts_nothing(send, store, clock, rzp, shop, monkeypatch):  # noqa: F811
    _fail(send, rzp, _order(shop), GATEWAY)
    _run_all(store)
    clock.forward(minutes=5)
    _run_all(store)
    assert _count(store, payment_links) == _count(store, outbox) == 1
    monkeypatch.setenv(event_shape.SWITCH, "yes")
    link = rzp.pay_link("failed")
    send(rzp_event(link, "payment.failed", error_reason=DECLINED))
    _run_all(store)
    said = _story(store)
    assert "It was a try through our own link, so there is no new case and no new message." in said
    assert _count(store, cases) == 1 and _count(store, outbox) == 1
    [file] = event_shape.FOLDER.iterdir()
    assert json.loads(file.read_text(encoding="utf-8"))["names_our_link_by_its_id"] is True
    for _ in range(8):                                                  # wait until the end, as in the steps
        clock.forward(minutes=WAIT)
        _run_all(store)
    said = _story(store)
    assert "STATUS: NOT RECOVERED." in said and "Payment links: 1. Messages saved: 1." in said
    assert _rows(store.database, payment_links)[0]["state"] == "cancelled" and _count(store, cases) == 1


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


@pytest.mark.parametrize("sign", ["description", "notes"])
def test_the_real_event_names_our_link_in_two_places_and_one_is_enough(sign):
    body = _real_event("failure_through_our_link")
    entity = body["payload"]["payment"]["entity"]
    entity[sign] = None
    row = read_event(json.dumps(body).encode(), "evt_1")
    assert row is not None and row["reason"] == UNCLEAR
    assert (row["link_id"] is None, row["link_reference"] is None) == (sign == "description", sign == "notes")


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


@pytest.mark.parametrize("same_id", [True, False])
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


def test_the_second_webhook_address_of_run_e_reaches_the_same_place(client):  # noqa: F811
    assert client.post("/webhooks/razorpay?copy=2", content=b"{}").json() == check_public_address.REFUSED


@pytest.mark.parametrize("minutes, said", [("10", "ONLY FOR A TEST: normal is 1440."), (None, "1440 minutes.")])
def test_the_short_wait_belongs_to_one_window_and_the_worker_says_it(
        monkeypatch, tmp_path, database, capsys, minutes, said):
    """What is set in the window wins over backend/.env, and a new window has the normal 24 hours again."""
    for name, value in (GOOD | {"MINUTES_AFTER_CONTACT": minutes}).items():
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    (tmp_path / "settings").write_text("MINUTES_AFTER_CONTACT=1440\n", encoding="utf-8")
    monkeypatch.setattr(worker, "load_dotenv", lambda: dotenv.load_dotenv(tmp_path / "settings"))
    started: list[CaseStore] = []
    with patch.object(worker, "connect", lambda: database), patch.object(worker.signal, "signal"), patch.object(
            worker, "work", lambda store, *_: started.append(store)):
        assert worker.main() == 0
    monkeypatch.delenv("MINUTES_AFTER_CONTACT", raising=False)
    assert started[0].razorpay._wait == timedelta(minutes=int(minutes or 1440))
    assert said in capsys.readouterr().out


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
    {"host": "some-words.share.example.com"}, {"host": "192.168.1.5:8002"}, {"host": "localhost:8002"},
    {"cf-connecting-ip": "1.2.3.4"}, {"X-Forwarded-For": "127.0.0.1"}, {"x-forwarded-proto": "https"},
    {"forwarded": "for=1.2.3.4"}, {"origin": "https://bad.example"}, {"origin": "null"}, {"via": "1.1 proxy"}])
def test_the_shop_refuses_everything_that_does_not_come_from_this_computer(rzp, change):
    app = local_shop.shop(KEY, _api(rzp))
    for answer in (_browser(app, **change).get("/"), _browser(app, **change).post("/orders/small"),
                   _browser(app, "192.168.1.7").get("/")):
        assert answer.status_code == 403 and KEY not in answer.text
    assert rzp.calls == [] and not local_shop.ORDERS_FILE.exists()


def test_the_shop_can_only_listen_on_this_computer(monkeypatch):
    for name, value in GOOD.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    with patch.object(local_shop.uvicorn, "run") as run:
        assert local_shop.main() == 0
    assert run.call_args.kwargs["host"] == "127.0.0.1" and run.call_args.kwargs["proxy_headers"] is False
    assert not any(isinstance(one, FastAPI) for one in vars(local_shop).values())       # nothing for uvicorn to load


@pytest.mark.parametrize("key", ["rzp_live_MadeUp123456", "", "rzp_test_made-up-example"])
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


@pytest.mark.parametrize("answer, orders, status", [(("after", TIMEOUT), 1, 200), (TIMEOUT, 0, 502), (500, 0, 502),
                                                    (400, 0, 502), (401, 0, 502)])
def test_an_order_with_an_unknown_result_is_looked_up_and_never_made_twice(shop, rzp, answer, orders, status):
    rzp.next("POST orders", answer)
    page = shop.post("/orders/small")
    assert page.status_code == status and len(rzp.orders) == orders and rzp.count("POST orders") == 1
    assert rzp.count("GET orders") == (0 if answer in (400, 401) else 1) and "asha" not in page.text


def test_an_unknown_order_or_size_makes_nothing(shop, rzp):
    assert shop.get("/pay/order_X").status_code == 404 and shop.post("/orders/huge").status_code == 404
    assert shop.get("/docs").status_code == shop.get("/openapi.json").status_code == 404 and rzp.calls == []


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


def test_the_check_knows_every_address_of_our_other_programs(rzp):
    apps = (api.app, local_shop.shop(KEY, _api(rzp)))
    ours = [getattr(route, "path", "") for app in apps for route in app.routes]
    assert len(ours) >= 10
    tried = [*check_public_address.NOT_THERE, "/docs/oauth2-redirect"]
    for path in ours:
        shape = re.sub(r"\{\w+\}", "[^/]+", path)
        assert any(re.fullmatch(shape, one) for one in tried), path


def test_another_program_at_the_public_address_is_reported(client, rzp, capsys):  # noqa: F811
    assert check_public_address.main([ADDRESS], _through(api.app)) == 1
    assert check_public_address.main([ADDRESS], _through(local_shop.shop(KEY, _api(rzp)))) == 1
    assert "NOT READY" in capsys.readouterr().out
    both = FastAPI()                                                    # the webhook, and also the documentation pages
    both.router.routes += webhooks.app.router.routes
    assert check_public_address.main([ADDRESS], _through(both)) == 1
    said = capsys.readouterr().out
    assert "STOP" in said and "GET /docs (200)" in said


def test_without_the_webhook_secret_the_address_is_not_ready(client, monkeypatch, capsys):  # noqa: F811
    monkeypatch.delenv(webhooks.SECRET_NAME)
    assert check_public_address.main([ADDRESS], _through(webhooks.app)) == 1
    assert "secret is not set" in capsys.readouterr().out


@pytest.mark.parametrize("problem, closed", [
    (httpx.ConnectError("x"), 0), (530, 0), (404, 0), (502, 1), (200, 1), (401, 1)])
def test_a_closed_tunnel_is_told_from_a_stopped_webhook(problem, closed, capsys):
    assert check_public_address.main([ADDRESS, "--closed"], _through(None, problem)) == closed
    assert check_public_address.main([ADDRESS], _through(None, problem)) == 1
    assert ("OK." in capsys.readouterr().out) is (closed == 0)


@pytest.mark.parametrize("args", [
    [], ["http://a.example.com"], ["https://localhost"], [ADDRESS, ADDRESS], ["--closed"]])
def test_only_a_public_https_address_is_checked(args):
    assert check_public_address.main(args, _through(None, AssertionError("it asked"))) == 2


# ---- the shape of an event ----------------------------------------------------------------------------------------

LINK = {"id": "plink_Px1Kq9Zw3Lm8Rt", "reference_id": "0123456789abcdef0123456789abcdef-1",
        "order_id": "order_Px1Kq9Zw3Lm8Rt"}


def _values(shape: Any) -> list[Any]:
    if isinstance(shape, dict):
        return [one for inside in shape.values() for one in _values(inside)]
    return [one for inside in shape for one in _values(inside)] if isinstance(shape, list) else [shape]


def test_every_value_of_the_shape_is_replaced_and_the_names_stay():
    body = rzp_event(LINK, "payment.failed", "pay_Zz9Yy8Xx7Ww6Vv")
    body["payload"]["payment"]["entity"]["notes"] |= {"asha_verma": "9876543210", "9876543210": "x"}
    shape = event_shape.shape_of(body)
    text, entity = json.dumps(shape), shape["payload"]["payment"]["entity"]
    for word in (*PRIVATE.values(), *LINK.values(), "Px1Kq9", "Zz9Yy8", "asha", "98765", "150000", "INR", "Visa",
                 "acc_X1"):
        assert word not in text, word
    assert all(one in ("", "text", 1, False, None) or re.fullmatch(
        r"(pay|order|plink)_MadeUp\d{8}|#MadeUp\d{8}|0{31}\d-1", one) for one in _values(shape))
    real = body["payload"]["payment"]["entity"]
    assert list(entity) == list(real) and list(entity["notes"])[0] == "bharpai" and len(entity["notes"]) == 3
    assert (entity["invoice_id"], entity["captured"], entity["amount"]) == (None, False, 1)


def test_the_same_id_stays_the_same_so_a_test_can_use_the_shape():
    shape = event_shape.shape_of({"payment": {"description": "#" + LINK["id"][6:], "order_id": "order_AAAAAAAAAAAAAA"},
                                  "link": {"id": LINK["id"]}})
    assert "plink_" + shape["payment"]["description"][1:] == shape["link"]["id"]
    assert shape["payment"]["order_id"][6:] != shape["link"]["id"][6:]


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


def test_a_problem_with_the_file_never_reaches_razorpay(send, store, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv(event_shape.SWITCH, "yes")
    monkeypatch.setattr(event_shape, "shape_of", lambda _body: 1 / 0)
    assert send(event()).json() == {"status": "saved"}
    assert "[SHAPE] not saved (ZeroDivisionError)" in capsys.readouterr().out


def test_git_ignores_the_files_of_a_test_run():
    ignored = (HERE.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "backend/live_runs/" in ignored and REAL_FOLDERS == (HERE / "live_runs" / "event_shapes", HERE / "live_runs")


# ---- the story ----------------------------------------------------------------------------------------------------

def test_the_story_finds_a_case_by_number_or_order_and_says_if_there_is_none(
        send, store, rzp, monkeypatch, capsys):  # noqa: F811
    for number in (1, 2):
        _fail(send, rzp, f"order_S{number}", DECLINED, f"pay_S{number}")
    _run_all(store)
    assert "CASE 2:" in _story(store) and "order_S1" in _story(store, "1") and "CASE 1:" in _story(store, "order_S1")
    assert case_story.story(store, "3") is None
    monkeypatch.setattr(case_story, "connect", lambda: store.database)
    assert [case_story.main(args) for args in ([], ["1"], ["order_no"], ["a b"], ["1", "2"])] == [0, 0, 1, 2, 2]
    assert "There is no such case." in capsys.readouterr().out


def test_the_story_has_the_time_and_who_decided_in_every_line(send, store, clock, rzp):  # noqa: F811
    _fail(send, rzp, "order_T1", GATEWAY)
    _run_all(store)
    clock.forward(minutes=5)
    _run_all(store)
    lines = [line for line in _story(store).splitlines() if line.startswith("  ")]
    form = r"  \d\d \w{3} \d\d:\d\d:\d\d  (Razorpay|BharpAI|A fixed rule|The AI|The program): .+"
    who = [re.fullmatch(form, one) for one in lines]
    assert [found[1] for found in who if found] == ["Razorpay", "BharpAI", "A fixed rule", "BharpAI"] and all(who)
    assert "Our payment link for Rs 500.00. Its status now: created." in lines[-1]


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


def test_the_extra_error_fields_are_saved_and_shown_to_a_person(send, store, rzp):  # noqa: F811
    rzp.failed("pay_X1", "order_X1")
    send(event(payment="pay_X1", order="order_X1", error_reason=UNCLEAR, **EXTRA))
    [saved] = _rows(store.database, razorpay_events)
    assert {name: saved[name] for name in EXTRA} == EXTRA
    with _model(_named("unclear"))[0]:
        _run_all(store, object())
    assert ("Reason: payment_failed. Razorpay also said: code GATEWAY_ERROR, source issuer_bank, step "
            "payment_authorization. (No rule uses this, and the AI does not see it.)") in _story(store)


@pytest.mark.parametrize("name", EXTRA)
@pytest.mark.parametrize("bad", ["", None, 5, "two words", "x" * 101, "a@b.example", "card_4111111111111111", "\u0915",
                                 *(PRIVATE[one] for one in ("email", "contact", "vpa", "name", "last4"))])
def test_an_extra_field_with_another_shape_or_private_data_is_left_out(send, store, rzp, name, bad):  # noqa: F811
    assert send(event(**EXTRA | {name: bad})).json() == {"status": "saved"}
    [saved] = _rows(store.database, razorpay_events)
    assert {one: saved[one] for one in EXTRA} == EXTRA | {name: None}


@pytest.mark.parametrize("reason", [UNCLEAR, DECLINED, GATEWAY, "insufficient_funds"])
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
