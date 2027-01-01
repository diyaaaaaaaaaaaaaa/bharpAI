"""
The story of a case as data (case_timeline.py), and the count of repeated events (migration 0009), on a real PostgreSQL.
Razorpay is the fake of test_razorpay.py, and the events go through the real webhook app.
"""
import json

import pytest
import sqlalchemy as sa
from alembic import command

import decisions
from case_fixtures import _alembic, _rows
from case_story import story
from case_tables import case_steps, cases
from case_tables import razorpay_events as events
from case_timeline import timeline
from test_razorpay import rzp_event
from test_razorpay_run import DECLINED, _fail, rzp, store  # noqa: F401 (fixtures)
from test_webhooks import PRIVATE, client, event, send  # noqa: F401 (fixtures)
from test_worker import _run_all, clock  # noqa: F401 (fixtures)

BIG = 600_000                                       # paise, above the first approval limit
BANK_DOWN = "gateway_technical_error"


def _whats(case: dict) -> list[tuple[str, str]]:
    return [(entry["who"], entry["what"]) for entry in case["entries"]]


def test_a_repeated_event_is_counted_shown_once_and_starts_nothing(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_E1", BANK_DOWN, paise=BIG, event_id="evt_1")
    _run_all(store)
    printed = story(store)
    _fail(send, rzp, "order_E1", BANK_DOWN, paise=BIG, event_id="evt_1")            # the same event
    _fail(send, rzp, "order_E1", BANK_DOWN, paise=BIG, event_id="evt_2")            # the same news, second webhook
    assert _run_all(store) == 0 and len(_rows(store.database, cases)) == len(_rows(store.database, events)) == 1
    case = timeline(store)
    assert case is not None and case["status"] == "pending_approval"
    [repeat] = [entry for entry in case["entries"] if entry["what"] == "repeated"]
    assert (repeat["times"], repeat["about"], repeat["who"]) == (2, "pay_A1", "razorpay")
    assert repeat["at"] == _rows(store.database, events)[0]["last_repeat_at"]
    assert story(store) == printed                  # the printed story does not change


def test_a_held_action_says_why_and_a_rejected_one_ends_the_case(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_E1", BANK_DOWN, paise=BIG)
    _run_all(store)
    decisions.reject(store, 1, 1, "too large")
    case = timeline(store, "order_E1")
    assert case is not None and case["next_step"] is None and case["link"] is None
    assert sorted(_whats(case)) == sorted([
        ("razorpay", "payment_failed"), ("bharpai", "case_made"), ("rule", "action"), ("you", "decision"),
        ("bharpai", "ended")])
    [held] = [entry for entry in case["entries"] if entry["what"] == "action"]
    assert (held["action"], held["outcome"], held["held_because"], held["held_paise"], held["limit_paise"]) == (
        "retry_payment", "pending_approval", "above_the_limit", BIG, 500_000)
    [decided] = [entry for entry in case["entries"] if entry["what"] == "decision"]
    assert (decided["decision"], decided["note"]) == ("rejected", "too large")
    assert case["status"] == "unresolved" and case["close_reason"] == "a_person_rejected_the_held_action"


def test_a_waiting_case_gives_the_time_of_its_next_step(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_A1", BANK_DOWN)
    _run_all(store)
    case = timeline(store)
    assert case is not None
    [planned] = [entry for entry in case["entries"] if entry["what"] == "action"]
    due = _rows(store.database, cases)[0]["next_run_at"]
    assert case["next_step"] == {"busy": False, "due_at": due} and due is not None
    assert (planned["outcome"], planned["due_at"]) == ("planned", due)


def test_the_address_of_the_link_is_given_only_while_it_can_be_paid(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_A1", DECLINED)
    _run_all(store)
    case = timeline(store)
    assert case is not None and case["link"] == {
        "state": "created", "amount_paise": 50_000, "url": "https://rzp.io/rzp/Test1"}
    send(rzp_event(rzp.pay_link(), "payment_link.paid"))
    _run_all(store)
    case = timeline(store)
    assert case is not None and case["status"] == "resolved"
    assert (case["link"]["state"], case["link"]["url"]) == ("paid", None)
    assert ("razorpay", "link_news") in _whats(case)


def test_no_private_data_and_no_text_of_the_ai_is_in_it(send, store, rzp):  # noqa: F811
    _fail(send, rzp, "order_P1", DECLINED)
    _run_all(store)
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(customer_name=PRIVATE["name"], customer_id=PRIVATE["contact"],
                                           close_reason="Asha asked for a call"))
        common = {"case_id": 1, "turn": 9, "happened_at": sa.func.now(), "decided_by": "model"}
        db.execute(sa.insert(case_steps).values(
            position=8, kind="reasoning", reasoning="secret thought", reasoning_cut=False, **common))
        db.execute(sa.insert(case_steps).values(
            position=9, kind="action", action="call Asha", outcome="invalid", reason="secret reason", **common))
    case = timeline(store)
    assert case is not None and case["close_reason"] is None
    assert [e["action"] for e in case["entries"] if e.get("outcome") == "invalid"] == ["unknown_action"]
    text = json.dumps(case, default=str)
    for word in (*PRIVATE.values(), "Asha", "secret", "did not go through"):        # (the last is from our message)
        assert word not in text


def test_there_is_no_timeline_of_an_unknown_case(store):  # noqa: F811
    assert timeline(store) is None and timeline(store, "7") is None


# ---- the migration ------------------------------------------------------------------------------------------------

def test_the_ninth_migration_keeps_the_saved_events_and_can_be_undone(send, store):  # noqa: F811
    send(event(), "evt_1")
    _alembic(store.database, (command.downgrade, "0008"))
    _alembic(store.database, (command.upgrade, "head"))
    [saved] = _rows(store.database, events)
    assert (saved["event_id"], saved["repeats"], saved["last_repeat_at"]) == ("evt_1", 0, None)
    assert send(event(), "evt_1").json() == {"status": "already saved"}
    assert _rows(store.database, events)[0]["repeats"] == 1


def test_the_database_refuses_a_repeat_without_a_time(send, store):  # noqa: F811
    send(event())
    with pytest.raises(sa.exc.IntegrityError), store.database.begin() as db:
        db.execute(sa.update(events).values(repeats=1))
