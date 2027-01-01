"""
The admin part (decisions.py, admin_api.py, admin.py, and approved actions in case_runner.py), on a real PostgreSQL.

Razorpay is the fake of test_razorpay.py, the clock is moved by the test, and conftest.py blocks the network. The
command admin.py talks to the real web app, in memory.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import dotenv
import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from fastapi.testclient import TestClient

import admin
import admin_api
import agent
import audit_log
import case_runner
import case_store
import case_story
import check_public_address
import checkout_trigger
import decisions
import engine
import limits
import webhooks
from admin_api import HEADER, Gate, KeyRefused, read_admin_key
from case_fixtures import _alembic, _rows
from case_store import CLAIM_SECONDS, CONTACTED, NEEDS_CHECK, PAID, CaseStore
from case_tables import case_steps, cases, outbox, payment_links
from decisions import APPROVE_WITHIN_HOURS, START_WITHIN_HOURS, NoSuchCase, NotPossible, approve, close, reject
from fake_llm import make_checkout_case
from razorpay_actions import Razorpay
from test_case_store import FAIL, WORK, _discount, _luck, _payment
from test_razorpay import Crash, FakeRazorpay, _api
from test_webhooks import client, event, send  # noqa: F401 (fixtures)
from test_worker import _model, _named, _receive, _run_all, clock, ran  # noqa: F401 (fixtures)

KEY = "bharpai_admin_made-up_0123456789abcdefghijklmnopqrstuvwxyz"
WAIT = 10                                               # minutes after a message
BIG = 9000                                              # rupees: above the approval limit
MODES = ("simulated", "razorpay_test")


@pytest.fixture
def rzp():
    fake = FakeRazorpay()
    fake.failed()
    return fake


@pytest.fixture
def store(database, clock):  # noqa: F811
    """The simulated mode."""
    return CaseStore(database, clock)


@pytest.fixture
def real(database, clock, rzp):  # noqa: F811
    """Razorpay test mode."""
    return CaseStore(database, clock, Razorpay(_api(rzp), WAIT, pause=lambda _seconds: None))


def _case(store: CaseStore, number: int = 1) -> dict[str, Any]:  # noqa: F811
    [row] = [row for row in _rows(store.database, cases) if row["id"] == number]
    return row


def _steps(store: CaseStore, number: int = 1) -> list[tuple[str, str]]:  # noqa: F811
    rows = [row for row in _rows(store.database, case_steps) if row["case_id"] == number]
    return [(row["action"] or row["kind"], row["outcome"]) for row in rows if row["kind"] != "reasoning"]


def _held(store: CaseStore, code: str = "bank_server_error", rupees: float = BIG) -> int:  # noqa: F811
    """A simulated case with a held action, at step 1."""
    case_id = _receive(store, _payment(rupees, code))
    _run_all(store)
    assert _case(store, case_id)["status"] == "pending_approval"
    return case_id


def _held_at_razorpay(real: CaseStore, send: Any, reason: str = "bank_technical_error") -> int:  # noqa: F811
    send(event(amount=BIG * 100, error_reason=reason))
    _run_all(real)
    assert _case(real)["status"] == "pending_approval"
    return 1


def _story(store: CaseStore, number: int = 1) -> str:  # noqa: F811
    lines = case_story.story(store, str(number))
    assert lines is not None
    return "\n".join(lines)


def _refused(work: Any, *args: Any) -> str:
    with pytest.raises(NotPossible) as problem:
        work(*args)
    return str(problem.value)


# ---- approve ------------------------------------------------------------------------------------------------------

def test_an_approved_retry_runs_once_and_the_next_one_needs_its_own_approval(store, clock, ran):  # noqa: F811
    case_id = _held(store)
    assert ran == [] and "Nothing ran yet" in approve(store, case_id, 1, " I called the bank ")
    assert ran == []                                                    # the decision itself runs nothing
    clock.forward(minutes=5)
    _run_all(store)
    assert ran == ["retry_payment"]
    assert _steps(store) == [("retry_payment", "pending_approval"), ("decision", "approved"),
                             ("retry_payment", "executed"), ("retry_payment", "pending_approval")]
    assert _case(store)["status"] == "pending_approval"
    clock.forward(hours=30)
    _run_all(store)
    assert ran == ["retry_payment"]
    for held, done in ((4, 2), (7, 3)):
        approve(store, case_id, held)
        clock.forward(minutes=5)
        _run_all(store)
        assert ran.count("retry_payment") == done
    assert _case(store)["status"] == "unresolved" and done == limits.RETRY_LIMIT_BY_CAUSE["bank_server_error"]
    [first, *_] = store.load(case_id).decisions
    assert first | {"time": ""} == {"decision": "approved", "note": "I called the bank", "time": "", "held_step": 1}
    keys = [row["action_key"] for row in _rows(store.database) if row["action_key"]]
    assert len(set(keys)) == len(keys) == done + 1                      # and the step that closed the case


def test_a_retry_waits_its_minutes_from_the_moment_it_was_held(store, clock, ran):  # noqa: F811
    held = _held(store)
    clock.forward(minutes=2)
    approve(store, held, 1)
    assert _case(store)["next_run_at"] == clock.now + timedelta(minutes=3)
    other = _held(store)
    clock.forward(hours=2)
    approve(store, other, 1)
    assert _case(store, other)["next_run_at"] == clock.now


def test_an_approved_action_that_works_recovers_the_case(store, clock):  # noqa: F811
    case_id = _held(store)
    approve(store, case_id, 1)
    clock.forward(minutes=5)
    with _luck(WORK):
        _run_all(store)
    assert _case(store)["status"] == "resolved"


def test_only_the_approved_values_run_and_the_history_keeps_who_proposed_it(store, clock, ran):  # noqa: F811
    case_id = _held(store, "card_declined")
    [step] = _rows(store.database)
    approve(store, case_id, 1)
    seen: list[Any] = []

    def run(name: str, args: dict, _case: Any) -> dict:
        seen.append((name, args))
        return {"status": "x"}

    with patch.object(agent, "execute_tool", run):
        _run_all(store)
    assert seen[0] == (step["action"], step["input"]) and step["action"] == "offer_alt_method"
    done = _rows(store.database)[2]
    assert (done["decided_by"], done["cause"], done["cause_from"], done["approved_by"]) == (
        "rule", "card_declined", "code", 2)
    assert _case(store)["status"] == "unresolved" and _steps(store)[3] == ("send_recovery_message", "executed")


def test_after_an_approval_gemini_is_not_asked_again(store, clock, ran):  # noqa: F811
    model, calls = _model(_named("unclear"))
    with model:
        _receive(store, _payment(BIG, "payment_failed: Payment failed"))
        _run_all(store, object())
        approve(store, 1, 2)
        clock.forward(minutes=5)
        _run_all(store, object())
    assert ran == ["retry_payment", "escalate_to_human"] and len(calls) == 1
    assert _case(store)["status"] == "escalated"


@pytest.mark.parametrize("luck, status, reason", [
    (WORK, "resolved", ""), (FAIL, "unresolved", case_runner.DID_NOT_RECOVER)])
def test_an_approved_discount_runs_and_the_checkout_is_closed(store, luck, status, reason):
    case_runner.receive(store, make_checkout_case(cart_value=4000.55), "tests")
    model, calls = _model(_discount(10))
    with model, _luck(luck):
        _run_all(store, object())
        assert _case(store)["status"] == "pending_approval"
        asked, held = len(calls), decisions.held_actions(store)[1]
        assert held["action"] == "offer_discount_code"
        approve(store, 1, held["held_step"])
        _run_all(store, object())
    assert (_case(store)["status"], _case(store)["close_reason"]) == (status, reason) and len(calls) == asked
    assert _steps(store)[-1] == ("offer_discount_code", "executed")


def test_the_general_reason_of_the_real_test_cards_approve_pay_recovered_and_reject(
        real, send, clock, rzp):  # noqa: F811
    """Exactly the held cases of the test runs: Rs 6,000, "payment_failed", and the AI said "unclear"."""
    rzp.failed("pay_B1", "order_B1")
    model, calls = _model(_named("unclear"))
    with model:
        for payment, order in (("pay_A1", "order_A1"), ("pay_B1", "order_B1")):
            send(event(payment=payment, order=order, amount=600_000, error_reason="payment_failed"))
        _run_all(real, object())
    held = decisions.held_actions(real)
    assert set(held) == {1, 2} and len(calls) == 2
    clock.forward(hours=30)
    approve(real, 1, held[1]["held_step"])
    _run_all(real)                                                      # no Gemini client: it is not needed any more
    assert rzp.count("POST payment_links") == 1
    rzp.pay_link()
    clock.forward(minutes=WAIT)
    _run_all(real)
    assert _case(real, 1)["status"] == "resolved"
    reject(real, 2, held[2]["held_step"])
    assert _run_all(real) == 0 and _case(real, 2)["status"] == "unresolved" and rzp.count("POST payment_links") == 1


def test_in_razorpay_mode_an_approved_retry_makes_one_link_and_no_tunnel_is_needed(
        real, send, clock, rzp):  # noqa: F811
    """Approve, pay the link, and the worker finds out by itself. No event says it."""
    held = _held_at_razorpay(real, send)
    assert rzp.calls == []
    clock.forward(hours=20)
    approve(real, held, 1)
    assert rzp.calls == []                                              # the decision never talks to Razorpay
    _run_all(real)
    assert rzp.count("POST payment_links") == 1 and len(_rows(real.database, outbox)) == 1
    assert "A person approved this. The other rules allowed it." in _story(real)
    rzp.pay_link()
    assert _run_all(real) == 0 and _case(real)["status"] == "open"      # it looks when the waiting time is over
    clock.forward(minutes=WAIT)
    _run_all(real)
    assert _case(real)["status"] == "resolved" and "STATUS: RECOVERED." in _story(real)
    assert rzp.count("POST payment_links") == 1


@pytest.mark.parametrize("answers", [True, False])
def test_a_link_that_is_paid_late_is_seen_before_the_next_approved_action(real, send, clock, rzp, answers):  # noqa: F811
    """The next action is held already, and no event says that the link was paid. Also if Razorpay was silent then."""
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)
    clock.forward(minutes=5)
    _run_all(real)
    if not answers:
        rzp.pay_link()
        rzp.next("GET orders/:id", httpx.ReadTimeout("no answer"), httpx.ReadTimeout("no answer"),
                 httpx.ReadTimeout("no answer"))
    clock.forward(minutes=WAIT)
    _run_all(real)
    assert _case(real)["status"] == "pending_approval"
    if answers:
        rzp.pay_link()
    rzp.on.clear()
    approve(real, held, 4)
    clock.forward(hours=1)
    _run_all(real)
    assert _case(real)["status"] == "resolved" and len(_rows(real.database, outbox)) == 1


def test_an_order_paid_another_way_is_seen_before_the_next_hold(real, send, clock, rzp):  # noqa: F811
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)
    clock.forward(minutes=5)
    _run_all(real)
    rzp.orders["order_A1"]["status"] = "paid"
    clock.forward(minutes=WAIT)
    _run_all(real)
    assert _case(real)["status"] == PAID


# ---- checked again right before it runs ---------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["event before the approval", "event after the approval", "only Razorpay knows"])
def test_if_the_customer_paid_the_approved_action_does_not_run(real, send, clock, rzp, how):  # noqa: F811
    held = _held_at_razorpay(real, send)

    def pay(tell: bool) -> None:
        rzp.payments["pay_A2"] = {"id": "pay_A2", "order_id": "order_A1", "status": "captured"}
        rzp.orders["order_A1"]["status"] = "paid"
        if tell:
            send(event("payment.captured", "pay_A2"))

    if how == "event before the approval":
        pay(tell=True)                                                  # the worker has not handled it yet
        assert "already paid" in _refused(approve, real, held, 1)
        assert _case(real)["status"] == PAID and _steps(real) == [("retry_payment", "pending_approval")]
    else:
        approve(real, held, 1)
        pay(tell=how == "event after the approval")
    clock.forward(minutes=5)
    _run_all(real)
    assert _case(real)["status"] == PAID and rzp.links == {} and _rows(real.database, outbox) == []
    assert "STATUS: CLOSED, PAID WITHOUT BHARPAI." in _story(real)


@pytest.mark.parametrize("change, reason, why", [
    ({"RETRY_LIMIT_BY_CAUSE": {}, "UNKNOWN_CAUSE_RETRY_LIMIT": 0}, "a limit did not allow", "Max retry attempts"),
    ({"MIN": 6}, "a limit did not allow", "outside the allowed range")])
def test_every_other_limit_still_holds(store, clock, ran, change, reason, why):  # noqa: F811
    import policy_engine

    case_id = _held(store)
    approve(store, case_id, 1)
    clock.forward(minutes=5)
    where = (patch.object(policy_engine, "MIN_RETRY_DELAY_MINUTES", 6) if "MIN" in change
             else patch.multiple(limits, **change))
    with where:
        _run_all(store)
    assert ran == [] and _case(store)["status"] == NEEDS_CHECK
    assert reason in _case(store)["close_reason"].replace("_", " ")
    assert _steps(store)[-1] == ("retry_payment", "blocked") and why in _story(store)


def test_an_unusable_message_stops_the_approved_action(real, send, clock, rzp, monkeypatch):  # noqa: F811
    from messages import MessageNotSent
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)

    def refuse(*_: Any, **__: Any) -> Any:
        raise MessageNotSent("the name is not usable")

    monkeypatch.setattr("razorpay_actions.fill", refuse)
    clock.forward(minutes=5)
    _run_all(real)
    assert _case(real)["status"] == NEEDS_CHECK and "message" in _case(real)["close_reason"] and rzp.links == {}


def test_if_razorpay_does_not_answer_the_approved_action_waits_and_then_a_person_gets_it(
        real, send, clock, rzp):  # noqa: F811
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)
    rzp.next("GET orders/:id", *[httpx.ReadTimeout("no answer")] * 50)
    clock.forward(minutes=5)
    _run_all(real)
    assert _case(real)["status"] == "open" and _steps(real)[-1] == ("retry_payment", "planned")
    for _ in range(5):
        clock.forward(minutes=70)
        _run_all(real)
    assert _case(real)["status"] == NEEDS_CHECK and rzp.links == {}
    assert "could_not_be_read_5_times" in _case(real)["close_reason"]


def test_after_the_time_limit_it_can_only_be_rejected(store, clock, ran):  # noqa: F811
    case_id = _held(store)
    clock.forward(hours=APPROVE_WITHIN_HOURS, seconds=-1)
    assert decisions.held_actions(store)[case_id]["can_be_approved"]
    clock.forward(seconds=1)
    assert not decisions.held_actions(store)[case_id]["can_be_approved"]
    assert "72 hours ago" in _refused(approve, store, case_id, 1)
    assert _case(store)["status"] == "pending_approval" and store.load(case_id).decisions == ()
    reject(store, case_id, 1)
    assert _case(store)["status"] == "unresolved" and _run_all(store) == 0 and ran == []


def test_an_approval_that_no_worker_used_in_time_is_not_used(store, clock, ran):  # noqa: F811
    case_id = _held(store)
    approve(store, case_id, 1)
    clock.forward(hours=START_WITHIN_HOURS)
    _run_all(store)
    assert ran == [] and _case(store)["close_reason"] == case_store.APPROVAL_TOO_OLD
    assert _case(store)["status"] == NEEDS_CHECK and "It never ran." in _story(store)


@pytest.mark.parametrize("change", [{"input": {"delay_minutes": 1}}, {"action": "offer_alt_method"}])
def test_a_planned_action_that_is_not_the_held_one_never_runs(store, clock, ran, change):  # noqa: F811
    case_id = _held(store)
    approve(store, case_id, 1)
    with store.database.begin() as db:
        db.execute(sa.update(case_steps).where(case_steps.c.position == 3).values(**change))
    clock.forward(minutes=5)
    _run_all(store)
    assert ran == [] and _case(store)["close_reason"] == case_store.NOT_THE_APPROVED_ACTION


# ---- crashes ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("moment, times", [("before", 1), ("during", 1), ("after", 1)])
def test_a_crash_around_an_approved_action_never_makes_it_run_twice(store, clock, moment, times):  # noqa: F811
    case_id, done = _held(store), []
    approve(store, case_id, 1)
    clock.forward(minutes=5)
    real_starting, real_save = case_store.CaseRecorder.starting, case_store.CaseRecorder.save

    def run(name: str, _args: dict, _case: Any) -> dict:
        done.append(name)
        if moment == "during" and len(done) == 1:
            raise Crash
        return {"status": "failed"}

    crashes = [1]

    def starting(*args: Any) -> None:
        if moment == "before" and crashes and crashes.pop():
            raise Crash
        real_starting(*args)

    def save(self: Any, case: Any, result: dict | None = None) -> None:
        if moment == "after" and result is not None and crashes and crashes.pop():
            raise Crash                                                 # it ran, and the result was not saved
        real_save(self, case, result)

    with patch.object(agent, "execute_tool", run), patch.object(
            case_store.CaseRecorder, "starting", starting), patch.object(case_store.CaseRecorder, "save", save):
        with pytest.raises(Crash):
            _run_all(store)
        assert _run_all(store) == 0                                     # the dead program still holds the case
        for _ in range(4):
            clock.forward(seconds=CLAIM_SECONDS, hours=1)
            _run_all(store)
    assert done == ["retry_payment"] * times
    if moment == "before":
        assert _case(store)["status"] == "pending_approval"             # it ran after the crash. The next one is held
    else:
        assert _case(store)["status"] == NEEDS_CHECK and "so_check_if_it_ran" in _case(store)["close_reason"]
        assert "started" in dict(_steps(store)).values()
        close(store, case_id, "not_paid")
        assert _run_all(store) == 0 and done == ["retry_payment"]


def test_a_crash_at_razorpay_after_the_link_was_made_never_makes_a_second_one(real, send, clock, rzp):  # noqa: F811
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)
    clock.forward(minutes=5)
    rzp.next("POST payment_links", ("after", Crash()))
    with pytest.raises(Crash):
        _run_all(real)
    for _ in range(4):
        clock.forward(hours=2)
        _run_all(real)
    assert len(rzp.links) == 1 and rzp.count("POST payment_links") == 1 and _case(real)["status"] == NEEDS_CHECK


# ---- two decisions at the same moment -----------------------------------------------------------------------------

@pytest.mark.parametrize("second", [approve, reject])
def test_a_second_decision_is_refused(store, clock, ran, second):  # noqa: F811
    for first in (approve, reject):
        case_id = _held(store)
        first(store, case_id, 1)
        before = _case(store, case_id)
        assert "No action of this case is held" in _refused(second, store, case_id, 1)
        assert _case(store, case_id) == before and len(store.load(case_id).decisions) == 1


@pytest.mark.parametrize("both", [(approve, approve), (approve, reject)])
def test_of_ten_decisions_at_the_same_moment_only_one_wins(store, clock, ran, both):  # noqa: F811
    case_id = _held(store)
    together = threading.Barrier(10)

    def decide(number: int) -> str:
        together.wait()
        try:
            both[number % 2](store, case_id, 1)
            return both[number % 2].__name__
        except NotPossible:
            return "refused"

    with ThreadPoolExecutor(10) as pool:
        said = list(pool.map(decide, range(10)))
    assert said.count("refused") == 9 and len(store.load(case_id).decisions) == 1
    clock.forward(minutes=5)
    _run_all(store)
    assert ran == (["retry_payment"] if "approve" in said else [])


def test_the_database_itself_refuses_a_second_decision_and_a_second_run(store, ran):  # noqa: F811
    case_id = _held(store)
    approve(store, case_id, 1)
    rows = _rows(store.database)
    decision, planned = ({k: v for k, v in row.items() if k != "id"} for row in rows[1:3])
    for bad, rule in ((decision | {"position": 9}, "one_decision_per_held_action"),
                      (decision | {"position": 9, "outcome": "rejected"}, "one_decision_per_held_action"),
                      (planned | {"position": 9, "outcome": "blocked"}, "one_action_per_approval"),
                      (decision | {"position": 9, "decides": 7}, "decides_a_step_of_the_same_case"),
                      (decision | {"position": 9, "decides": None}, "a_decision_names_the_held_action"),
                      (decision | {"position": 9, "decides": 3, "decided_by": "model"}, "only_a_person_decides"),
                      (planned | {"position": 9, "approved_by": None, "outcome": "blocked", "decided_by": "person"},
                       "only_a_person_decides")):
        with pytest.raises(sa.exc.IntegrityError, match=rule), store.database.begin() as db:
            db.execute(sa.insert(case_steps).values(**bad))
    # Even if the case were still marked as held, the rule above stops the second one, with a clear answer.
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(status="pending_approval", next_run_at=None))
        db.execute(sa.update(case_steps).where(case_steps.c.position == 3).values(outcome="blocked"))
    assert "Somebody else decided" in _refused(reject, store, case_id, 1)


def test_approve_while_a_worker_is_running(store, clock):  # noqa: F811
    """A worker runs all the time in another thread. Each approved action runs once, and never without approval."""
    ids = [_held(store) for _ in range(6)]
    clock.forward(hours=1)
    done: list[str] = []
    stop = threading.Event()

    def run(_name: str, _args: dict, case: Any) -> dict:
        done.append(case.transaction.transaction_id)
        return {"status": "failed"}

    def worker_thread() -> None:
        while not stop.is_set():
            if case_runner.run_next(store, None) is None:
                stop.wait(0.01)

    with patch.object(agent, "execute_tool", run):
        with ThreadPoolExecutor(2) as pool:
            running = [pool.submit(worker_thread) for _ in range(2)]
            for case_id in ids[:4]:
                approve(store, case_id, 1)
            for _ in range(500):
                if len(done) >= 4 and all(_case(store, one)["status"] == "pending_approval" for one in ids):
                    break
                stop.wait(0.02)
            stop.set()
            for one in running:
                one.result(timeout=30)
    names = [_case(store, one)["reference"] for one in ids]
    assert sorted(done) == sorted(names[:4])


def test_a_case_that_a_worker_still_holds_cannot_be_decided_yet(store, clock):  # noqa: F811
    """The worker saved the hold, and is about to give the case back. After a crash there, the hold can be decided."""
    case_id = _held(store)
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(claimed_by=sa.func.gen_random_uuid(),
                                           claim_ends_at=clock.now + timedelta(seconds=60)))
    assert "busy" in _refused(approve, store, case_id, 1) and "busy" in _refused(reject, store, case_id, 1)
    clock.forward(seconds=60)
    approve(store, case_id, 1)


# ---- reject and close ---------------------------------------------------------------------------------------------

def test_reject_runs_nothing_and_closes_the_case(real, send, clock, rzp):  # noqa: F811
    held = _held_at_razorpay(real, send)
    assert "Nothing ran" in reject(real, held, 1, "too large")
    clock.forward(days=3)
    assert _run_all(real) == 0 and rzp.calls == [] and _rows(real.database, payment_links) == []
    said = _story(real)
    assert "A person: Rejected: the held action must not run. Note: too large" in said
    assert "STATUS: NOT RECOVERED. A person rejected the held action." in said


@pytest.mark.parametrize("found, status", [("paid", PAID), ("not_paid", "unresolved"), ("outside", "unresolved")])
@pytest.mark.parametrize("before", ["escalated", NEEDS_CHECK])
def test_a_case_that_was_handed_over_is_closed_by_what_was_found(
        store, clock, ran, found, status, before):  # noqa: F811
    if before == NEEDS_CHECK:
        store.receive(_payment(None, "card_declined"), "tests")
    else:
        with _model(_named("unclear"))[0]:
            _receive(store, _payment(500, "payment_failed: Payment failed"))
            _run_all(store, object())
            clock.forward(minutes=5)
            _run_all(store, object())
    assert _case(store)["status"] == before
    count = len(ran)
    close(store, 1, found, "I looked")
    assert _case(store)["status"] == status and "Note: I looked" in _story(store)
    clock.forward(days=2)
    assert _run_all(store) == 0 and len(ran) == count
    assert "does not wait for a person" in _refused(close, store, 1, found)


def test_only_the_right_cases_can_be_closed(store, ran):  # noqa: F811
    held = _held(store)
    assert "Approve or reject it" in _refused(close, store, held, "paid")
    waiting = _receive(store, _payment(500, "bank_server_error"))
    _run_all(store)
    assert "does not wait for a person" in _refused(close, store, waiting, "paid")
    assert "Choose what you found" in _refused(close, store, held, "recovered")
    for work in (lambda: approve(store, 99, 1), lambda: reject(store, 99, 1), lambda: close(store, 99, "paid")):
        with pytest.raises(NoSuchCase):
            work()


def test_closing_as_paid_and_then_hearing_it_from_our_link_is_no_double_payment(real, send, clock, rzp):  # noqa: F811
    held = _held_at_razorpay(real, send)
    approve(real, held, 1)
    clock.forward(minutes=5)
    _run_all(real)
    with real.database.begin() as db:
        db.execute(sa.update(cases).values(status=NEEDS_CHECK, close_reason="x", next_run_at=None))
    rzp.pay_link()
    close(real, held, "paid")
    clock.forward(hours=2)
    _run_all(real)                                                      # it wants to cancel the link, and finds it paid
    assert _case(real)["status"] == "resolved"


@pytest.mark.parametrize("note, why", [
    ("x" * 301, "longer than 300"), ("two\nlines", "one line"), ("ask asha@example.com", "email"),
    ("asha@okbank", "UPI"), ("call 98765 43210", "long number"), ("+91-98765-43210", "long number")])
def test_a_note_with_private_details_is_refused_and_nothing_is_decided(store, ran, note, why):  # noqa: F811
    held = _held(store)
    for work in (approve, reject):
        assert why in _refused(work, store, held, 1, note)
    assert store.load(held).decisions == () and _case(store)["status"] == "pending_approval"
    reject(store, held, 1, "Rs 9,000 is too much on 31 Dec 2026")


def test_an_older_view_of_the_case_cannot_approve_a_later_action(store, clock, ran):  # noqa: F811
    held = _held(store)
    approve(store, held, 1)
    clock.forward(minutes=5)
    _run_all(store)
    for work in (approve, reject):
        assert "Another action is held now (step 4)" in _refused(work, store, held, 1)


# ---- the key ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key, why", [
    (None, "not set"), ("", "not set"), ("  ", "not set"), ("bharpai_admin_made-up-example", "made-up"),
    ("bharpai_admin_short1", "too short"), ("0123456789abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ", "too short"),
    ("bharpai_admin_" + "ab" * 30, "too simple"), ("bharpai_admin_" + "0123456789abcdefghij " * 3, "too short")])
def test_without_a_strong_key_the_admin_part_does_not_start(monkeypatch, capsys, key, why):
    with pytest.raises(KeyRefused, match=why) as problem:
        read_admin_key({} if key is None else {"BHARPAI_ADMIN_KEY": key})
    assert not key or not key.strip() or key not in str(problem.value)
    monkeypatch.delenv("BHARPAI_ADMIN_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("BHARPAI_ADMIN_KEY", key)
    with patch.object(admin_api.uvicorn, "run", side_effect=AssertionError("it started")):
        assert admin_api.main() == 1
    assert admin.main(["list"], httpx.MockTransport(lambda _request: pytest.fail("it asked"))) == 1
    assert "admin.py new-key" in capsys.readouterr().out


def test_the_command_makes_a_strong_key_and_the_example_is_refused(capsys):
    made = set()
    for _ in range(3):
        assert admin.main(["new-key"]) == 0
        name, _, key = capsys.readouterr().out.strip().partition("=")
        assert name == "BHARPAI_ADMIN_KEY" and read_admin_key({name: key}) == key
        made.add(key)
    assert len(made) == 3
    example = dotenv.dotenv_values(case_store.__file__.replace("case_store.py", ".env.example"))
    with pytest.raises(KeyRefused, match="made-up"):
        read_admin_key({"BHARPAI_ADMIN_KEY": example["BHARPAI_ADMIN_KEY"] or ""})


@pytest.fixture
def _good_key(monkeypatch):
    """The key of the tests says "made-up", so that secret_check.py passes it. Only here it is accepted."""
    monkeypatch.setattr(admin, "read_admin_key", lambda: KEY)


def _browser(store: CaseStore, key: str | None = KEY, clock: Any = None, **more: Any) -> TestClient:  # noqa: F811
    app = admin_api.admin_app(KEY, store, clock) if clock else admin_api.admin_app(KEY, store)
    headers = {**({HEADER: key} if key is not None else {}), **more.pop("headers", {})}
    return TestClient(app, base_url="http://127.0.0.1:8003", client=(more.pop("came_from", "127.0.0.1"), 50_000),
                      headers=headers, raise_server_exceptions=False)


ADDRESSES = [("GET", "/admin/cases"), ("GET", "/admin/cases/1"), ("POST", "/admin/cases/1/approve"),
             ("POST", "/admin/cases/1/reject"), ("POST", "/admin/cases/1/close"), ("GET", "/admin/limit"),
             ("POST", "/admin/limit")]


def test_every_address_needs_the_key_also_one_that_does_not_exist(store, ran):  # noqa: F811
    _held(store)
    app = admin_api.admin_app(KEY, store)
    assert sorted((next(iter(r.methods)), r.path.replace("{case_id}", "1")) for r in app.routes) == sorted(  # type: ignore
        ADDRESSES)
    for given in (None, "", "wrong", KEY + "x", KEY[:-1]):
        for method, path in [*ADDRESSES, ("GET", "/"), ("GET", "/docs"), ("GET", "/openapi.json")]:
            answer = _browser(store, given).request(method, path, json={"held_step": 1, "found": "paid"})
            assert answer.status_code == 401 and set(answer.json()) == {"said"}
    assert _case(store)["status"] == "pending_approval" and store.load(1).decisions == ()
    assert _browser(store).get("/admin/cases").status_code == 200
    assert _browser(store).get("/docs").status_code == 404


@pytest.mark.parametrize("more", [
    {"came_from": "192.168.1.7"}, {"headers": {"host": "some-words.example.com"}},
    {"headers": {"x-forwarded-for": "1"}},
    {"headers": {"origin": "https://bad.example"}}, {"headers": {"host": "localhost:8003"}}])
def test_only_this_computer_can_use_it_even_with_the_key(store, more):
    assert _browser(store, **more).get("/admin/cases").status_code == 403


def test_a_key_in_the_address_is_refused_and_never_repeated(store, capsys):
    answer = _browser(store, None).get(f"/admin/cases?key={KEY}")
    assert answer.status_code == 400 and KEY not in answer.text + capsys.readouterr().out


def test_many_wrong_keys_are_slowed_down_and_the_key_is_never_logged(store, clock, capsys):  # noqa: F811
    now = [1000.0]
    web = _browser(store, None, lambda: now[0])

    def ask(key: str) -> httpx.Response:
        return web.get("/admin/cases", headers={HEADER: key})

    assert [ask(f"wrong{n}").status_code for n in range(4)] == [401, 401, 401, 429]
    assert ask(KEY).status_code == 429 and ask(KEY).headers["retry-after"]          # not even the right one
    now[0] += 1
    waits = []
    for n in range(12):
        answer = ask(f"wrong-again{n}")
        assert answer.status_code == 401
        waits.append(int(answer.headers["retry-after"]))
        now[0] += waits[-1]
    assert waits[:5] == [2, 4, 8, 16, 32] and waits[-1] == admin_api.LONGEST_WAIT
    assert ask(KEY).status_code == 200 and ask("wrong").status_code == 401 and ask(KEY).status_code == 200
    with open(audit_log.LOG_PATH, encoding="utf-8") as file:
        written = file.read() + capsys.readouterr().out
    assert "wrong_admin_key" in written and KEY not in written and "wrong-again" not in written


def test_many_wrong_keys_at_the_same_moment_are_not_all_compared():
    gate, together = Gate(KEY, lambda: 5.0), threading.Barrier(20)

    def guess(number: int) -> int:
        together.wait()
        problem = gate.problem(f"wrong{number}")
        return problem[0] if problem else 200

    with ThreadPoolExecutor(20) as pool:
        said = list(pool.map(guess, range(20)))
    assert said.count(401) == admin_api.FREE_TRIES and said.count(429) == 17


def test_it_listens_only_on_this_computer_and_writes_no_addresses(database, monkeypatch, capsys):
    real_key = "bharpai_admin_" + "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJ"
    monkeypatch.setenv("BHARPAI_ADMIN_KEY", real_key)
    monkeypatch.setattr(admin_api, "connect", lambda: database)
    with patch.object(admin_api.uvicorn, "run") as started:
        assert admin_api.main() == 0
    assert started.call_args.kwargs == {"host": "127.0.0.1", "port": 8003, "proxy_headers": False, "access_log": False,
                                        "log_level": "warning"}
    assert real_key not in capsys.readouterr().out


def test_the_webhook_app_and_the_public_address_have_none_of_this(client):  # noqa: F811
    assert "admin" not in " ".join(getattr(route, "path", "") for route in webhooks.app.routes)
    for method, path in ADDRESSES:
        assert client.request(method, path, headers={HEADER: KEY}).status_code == 404
        tried = check_public_address.NOT_THERE if method == "GET" else check_public_address.POSTS
        assert path in tried
    with open(webhooks.__file__, encoding="utf-8") as file:
        code = file.read()
    assert "ADMIN" not in code and "import admin" not in code and "decisions" not in code


# ---- the web API and the command ----------------------------------------------------------------------------------

def _command(store: CaseStore, *args: str) -> int:  # noqa: F811
    web = _browser(store, None)

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.headers[HEADER] == KEY and KEY not in str(request.url)
        got = web.request(request.method, request.url.path, content=request.content, headers={
            HEADER: request.headers[HEADER], "content-type": request.headers.get("content-type", "")})
        return httpx.Response(got.status_code, content=got.content, headers=dict(got.headers))

    return admin.main(list(args), httpx.MockTransport(answer))


@pytest.mark.parametrize("mode", MODES)
def test_list_show_approve_and_reject_with_the_command(
        store, real, send, clock, rzp, capsys, _good_key, mode, monkeypatch):  # noqa: F811
    used = real if mode == "razorpay_test" else store
    if mode == "razorpay_test":
        rzp.failed("pay_B1", "order_B1")
        send(event(amount=BIG * 100, error_reason="bank_technical_error"))
        send(event(payment="pay_B1", order="order_B1", amount=BIG * 100, error_reason="bank_technical_error"))
        _run_all(real)
    else:
        _held(store)
        _held(store)
    capsys.readouterr()
    assert _command(used, "list") == 0
    said = capsys.readouterr().out
    assert "2 cases waiting for you" in said and "Rs 9,000.00" in said and "It can be approved until" in said
    assert "ask for the payment again (retry_payment: delay_minutes 5)" in said
    monkeypatch.setattr("builtins.input", lambda _question: "no")
    assert _command(used, "approve", "1") == 1 and "Nothing was sent." in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda _question: "yes")
    with _luck(FAIL):
        assert _command(used, "approve", "1", "--note", "fine") == 0
        said = capsys.readouterr().out
        assert "Approved. Nothing ran yet." in said and ("PAYMENT_ACTIONS=razorpay_test" in said) == (used is real)
        assert _command(used, "reject", "2", "--yes") == 0
        clock.forward(minutes=5)
        _run_all(used)
    assert _command(used, "show", "1") == 0
    said = capsys.readouterr().out
    assert "A person: Approved: the held action may run once. Note: fine" in said
    assert "The other rules allowed it" in said
    assert _case(used, 2)["status"] == "unresolved" and _steps(used, 1)[2] == ("retry_payment", "executed")
    done = [row["result"]["status"] for row in _rows(used.database) if row["result"]]
    assert done == ([CONTACTED] if used is real else ["failed"])


def test_close_with_the_command_and_the_answers_when_it_is_not_possible(store, capsys, _good_key):
    store.receive(_payment(None, "card_declined"), "tests")
    assert _command(store, "close", "1", "outside", "--yes", "--note", "sent an invoice") == 0
    assert "Closed. Nothing ran." in capsys.readouterr().out
    assert _command(store, "close", "1", "paid", "--yes") == 1
    assert "Not done: This case does not wait for a person" in capsys.readouterr().out
    assert _command(store, "approve", "1", "--yes") == 1 and "no action of this case is held" in capsys.readouterr().out
    assert _command(store, "show", "99") == 1 and "There is no such case." in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _command(store, "close", "1", "recovered")


@pytest.mark.parametrize("problem, said", [
    (httpx.ConnectError("x"), "admin_api.py"), (httpx.ReadTimeout("x"), "Nobody knows if the decision was saved")])
def test_an_unknown_answer_is_not_called_a_failure(capsys, _good_key, problem, said):
    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"story": ["x"], "held": {
                "held_step": 1, "action": "retry_payment", "input": {}, "can_be_approved": False}})
        raise problem
    assert admin.main(["reject", "1", "--yes"], httpx.MockTransport(answer)) == 1
    assert said in capsys.readouterr().out


@pytest.mark.parametrize("body", [
    {}, {"held_step": "1"}, {"held_step": 1, "note": 5}, {"held_step": 1, "input": {"delay_minutes": 1}},
    {"held_step": True}, [1], {"held_step": 2}])
def test_a_wrong_request_decides_nothing_and_is_not_repeated(store, ran, body):  # noqa: F811
    _held(store)
    answer = _browser(store).post("/admin/cases/1/approve", json=body)
    assert answer.status_code == (409 if body == {"held_step": 2} else 422) and set(answer.json()) == {"said"}
    assert _case(store)["status"] == "pending_approval" and store.load(1).decisions == ()
    large = _browser(store).post("/admin/cases/1/approve", json={"held_step": 1, "note": "x" * 20_000})
    assert large.status_code == 413


def test_if_the_database_does_not_answer_nothing_is_claimed(store, ran):  # noqa: F811
    _held(store)
    web = _browser(store)
    with patch.object(decisions, "_set_case", side_effect=sa.exc.OperationalError("secret-word", {}, Exception())):
        answer = web.post("/admin/cases/1/approve", json={"held_step": 1})
    assert answer.status_code == 503 and "secret-word" not in answer.text
    assert _case(store)["status"] == "pending_approval" and store.load(1).decisions == ()       # all or nothing


# ---- the tables ---------------------------------------------------------------------------------------------------

def test_cases_that_are_held_already_can_be_decided_after_the_migration(database, clock, ran):  # noqa: F811
    store = CaseStore(database, clock)
    held, approved = _held(store), _held(store)
    approve(store, approved, 1)
    _alembic(database, (command.downgrade, "0006"))
    with pytest.raises(case_store.DatabaseNotSetUp, match="alembic upgrade head"):
        store.check()
    _alembic(database, (command.upgrade, "head"))
    store.check()
    steps = {row["case_id"]: row for row in _rows(database)if row["outcome"] == "pending_approval"}
    assert steps[held]["valid_until"] == steps[held]["happened_at"] + timedelta(hours=APPROVE_WITHIN_HOURS)
    assert _case(store, approved)["status"] == NEEDS_CHECK                 # older code never runs what was approved
    clock.now = steps[held]["happened_at"]              # (the real time: the migration has no other for old rows)
    approve(store, held, 1)
    clock.forward(minutes=5)
    _run_all(store)
    assert ran == ["retry_payment"]


def test_the_admin_part_cannot_run_an_action():
    for module in (decisions, admin_api, admin):
        with open(str(module.__file__), encoding="utf-8") as file:
            code = file.read()
        for word in ("import case_runner", "from case_runner", "import razorpay_a", "from razorpay_a", "genai",
                     "import agent"):
            assert word not in code, (module.__name__, word)
    assert checkout_trigger.CHECKOUT_TRIGGER.approval is not engine.NEVER_NEEDS_APPROVAL
    assert json.dumps(sorted(decisions.FOUND)) == '["not_paid", "outside", "paid"]'
