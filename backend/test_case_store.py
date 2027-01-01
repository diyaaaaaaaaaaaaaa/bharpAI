"""
The case database (case_tables.py, case_store.py, case_runner.py, migrations/), on a real PostgreSQL.

The tests need TEST_DATABASE_URL. Without it they are skipped with a message, except in GitHub Actions, where they fail.
Each run works in a schema of its own, with a random name, and deletes it at the end. No other table is touched.
Only fake models and simulated actions are used.
"""
import copy
import dataclasses
import itertools
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from google.genai import types

import agent
import audit_log
import case_runner
import case_store
import case_tables
import checkout_trigger
import engine
import payment_agent
import rules_first_cases as rf
import rules_first_score as score
import sim
from case_fixtures import TABLES, _alembic, _problem, _rows, _tables
from case_store import CaseRefused, CaseStore, connect
from case_tables import case_steps, cases
from checkout_trigger import CheckoutCase, CheckoutSession
from conftest import require_tag
from fake_llm import make_checkout_case, make_payment_case
from rebuild_rules_first import CHATGPT, CLAUDE, SAVED_DIR

HERE = Path(__file__).resolve().parent
MESSY = "txn no resp frm host 0x3F"
NOW = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)


def reply(text: str, calls: list[tuple[str, dict]]) -> Any:
    """One fake model reply, with any number of calls."""
    parts = [types.Part.from_text(text=text)] if text else []
    parts += [types.Part.from_function_call(name=name, args=args) for name, args in calls]
    return SimpleNamespace(text=text, function_calls=[SimpleNamespace(name=n, args=dict(a)) for n, a in calls],
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))])


def _says(*replies: Any) -> Any:
    """A fake model that gives these replies in order."""
    left = list(replies)
    return patch.object(engine, "call_with_retry", lambda *_args, **_kwargs: left.pop(0))


def _luck(value: float) -> Any:
    return patch.object(sim, "draw", lambda *_: value)


FAIL, WORK = 0.999999, 0.0
SOURCE = "tests"
_numbers = itertools.count(1)


def _run_payment(store: CaseStore, client: Any, case: Any) -> int:
    return case_runner.run_payment(store, client, case, SOURCE)


def _run_checkout(store: CaseStore, client: Any, case: Any) -> int:
    return case_runner.run_checkout(store, client, case, SOURCE)


def _payment(amount: Any = 1500.0, response: str = "network_timeout") -> Any:
    """A new payment each time, with an outside id of its own."""
    case = make_payment_case(gateway_response=response, amount=amount)
    case.transaction.transaction_id = f"PAY{next(_numbers)}"
    case.transaction.customer_name, case.transaction.payment_method = "Test Person", "UPI"
    case.transaction.created_at = "2026-12-29T18:30:00.000001+05:30"
    return case


def _same(loaded: Any, ran: Any) -> bool:
    """The same case. The payment time is the same moment, but it comes back in UTC."""
    mine, theirs = dataclasses.asdict(loaded), copy.deepcopy(dataclasses.asdict(ran))
    if "transaction" in theirs:
        moment = theirs["transaction"]["created_at"]
        theirs["transaction"]["created_at"] = case_store._iso(case_store._utc(moment))
    assert mine == theirs
    return True


# ---- save and load ------------------------------------------------------------------------------------------------

def _discount(percent: int) -> Any:
    return reply("A discount may help.", [("offer_discount_code", {"percent_off": percent})])


REMIND = reply("", [("send_cart_reminder", {"channel": "email", "template_id": "CART_REMINDER"})])
STOP = reply("", [("mark_unresolved", {"reason": "Nothing more to try."})])


@pytest.mark.parametrize("name, luck, status", [("held", FAIL, "pending_approval"), ("messy", FAIL, None)])
def test_a_payment_case_comes_back_with_its_full_history(store, name, luck, status):
    case = _payment(9000 if name == "held" else 1234.56,
                    "network_timeout" if name in ("recovered", "every step failed", "held") else MESSY)
    client = None if name == "no key" else object()
    answers = {"messy": [reply("", [("name_cause", {"cause": "insufficient_funds"})])],
               "asked twice": [reply("I am not sure.", []), reply("", [("name_cause", {"cause": "refund"})])]}
    with _luck(luck), _says(*answers.get(name, [])):
        case_id = _run_payment(store, client, case)
    saved = store.load(case_id)
    assert _same(saved.case, case) and saved.unfinished is None and case.trail
    assert status in (None, case.status) and case.status != "open"
    if name == "no key":
        assert "gemini_key_missing" in saved.case.close_reason


@pytest.mark.parametrize("cart, luck, answers, status", [
    (2000.1, FAIL, [REMIND, REMIND, _discount(10), STOP], "unresolved")]              # the second reminder is blocked
)
def test_a_checkout_case_comes_back_with_its_full_history(store, cart, luck, answers, status):
    case = make_checkout_case(cart_value=cart)
    if cart == 5999.99:
        answers, status = [*answers, STOP], "unresolved"
    with _luck(luck), _says(*answers):
        case_id = _run_checkout(store, object(), case)
    assert case.status == status and _same(store.load(case_id).case, case)


def test_what_was_suggested_who_decided_and_what_happened_can_be_read(store, database):
    with _luck(FAIL), _says(reply("", [("name_cause", {"cause": "insufficient_funds"})])):
        _run_payment(store, object(), _payment(1500, MESSY))
        _run_payment(store, None, _payment(9000))
    actions = [r for r in _rows(database) if r["kind"] == "action"]
    first, held = actions[0], actions[-1]
    assert (first["decided_by"], first["cause"], first["cause_from"], first["outcome"]) == (
        "rule", "insufficient_funds", "model", "executed")
    assert first["input"] and first["result"]["status"] and first["started_at"] <= first["happened_at"]
    assert (held["outcome"], held["held_paise"], held["started_at"], held["result"]) == (
        "pending_approval", 900_000, None, None)


# ---- exact values -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rupees, paise", [(0.01, 1), (1234.56, 123456)])
def test_money_is_exact_paise_and_comes_back_as_the_same_number(rupees, paise):
    assert case_store.to_paise(rupees) == paise and case_store.to_rupees(paise) == rupees


@pytest.mark.parametrize("bad", [10.005, 0, float("nan"), "100"])
def test_a_case_with_a_bad_amount_is_not_started(store, database, bad):
    spy: list[str] = []
    with patch.object(agent, "execute_tool", lambda name, *_: spy.append(name)), pytest.raises(CaseRefused):
        _run_payment(store, None, _payment(bad))
    assert spy == [] and _rows(database, cases) == []


@pytest.mark.parametrize("field, bad", [
    ("gateway_response", "x" * 2001), ("created_at", "yesterday")])
def test_a_case_that_cannot_be_saved_exactly_is_refused_without_repeating_it(store, database, field, bad):
    case = _payment()
    setattr(case.transaction, field, bad)
    with pytest.raises(CaseRefused) as problem:
        _run_payment(store, None, case)
    assert str(bad) not in str(problem.value) and _rows(database, cases) == []


# ---- the database refuses bad data --------------------------------------------------------------------------------

CASE = {"kind": "payment", "source": "tests", "reference": "T1", "customer_id": "C1", "amount_paise": 100,
        "status": "open", "close_reason": "", "next_run_at": NOW, "gateway_response": "x", "customer_name": "",
        "payment_method": ""}
CART = {"gateway_response": None, "customer_name": None, "payment_method": None, "kind": "checkout",
        "drop_off_stage": "x", "device_type": "x", "minutes_since_dropoff": 1, "session_signal": ""}
RAN = {"position": 1, "kind": "action", "turn": 1, "happened_at": NOW, "started_at": NOW, "decided_by": "rule",
       "action": "retry_payment", "input": {}, "outcome": "executed", "reason": "", "result": {"status": "failed"},
       "action_key": "k-1"}
HELD = RAN | {"outcome": "pending_approval", "result": None, "started_at": None, "action_key": None,
              "held_paise": 5, "held_because": "above_the_limit", "held_limit_paise": 4}
PLANNED = HELD | {"outcome": "planned", "held_paise": None, "held_because": None, "held_limit_paise": None,
                  "due_at": NOW}
TOLD = {"position": 1, "kind": "reasoning", "turn": 1, "happened_at": NOW, "decided_by": "model", "reasoning": "x",
        "reasoning_cut": False}


@pytest.mark.parametrize("change", [CART])
def test_the_database_takes_a_good_case(database, change):
    with database.begin() as db:
        db.execute(sa.insert(cases).values(**CASE | change))


@pytest.mark.parametrize("change", [{"amount_paise": -100}, {"status": "done"}, {"amount_problem": "zero"}], ids=str)
def test_the_database_refuses_a_bad_case(database, change):
    with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
        db.execute(sa.insert(cases).values(**CASE | change))


@pytest.mark.parametrize("step", [RAN, HELD, TOLD])
def test_the_database_takes_a_good_step(database, step):
    with database.begin() as db:
        case_id = db.scalar(sa.insert(cases).values(**CASE).returning(cases.c.id))
        db.execute(sa.insert(case_steps).values(case_id=case_id, **step))


@pytest.mark.parametrize("step", [
    RAN | {"outcome": "maybe"}, RAN | {"decided_by": None}, RAN | {"action_key": None}, PLANNED | {"due_at": None},
    HELD | {"held_because": None}, HELD | {"held_limit_paise": -1}], ids=str)
def test_the_database_refuses_a_bad_step(database, step):
    with database.begin() as db:
        case_id = db.scalar(sa.insert(cases).values(**CASE).returning(cases.c.id))
    with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
        db.execute(sa.insert(case_steps).values(case_id=case_id, **step))


def test_the_database_refuses_a_step_without_a_case_and_a_case_that_loses_its_steps(database):
    with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
        db.execute(sa.insert(case_steps).values(case_id=999, **RAN))
    with database.begin() as db:
        case_id = db.scalar(sa.insert(cases).values(**CASE).returning(cases.c.id))
        db.execute(sa.insert(case_steps).values(case_id=case_id, **RAN))
    with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
        db.execute(sa.delete(cases))


def test_the_database_refuses_two_unfinished_actions_two_steps_in_one_place_or_one_key_twice(database):
    started = RAN | {"outcome": "started", "result": None}
    with database.begin() as db:
        case_id = db.scalar(sa.insert(cases).values(**CASE).returning(cases.c.id))
        db.execute(sa.insert(case_steps).values(case_id=case_id, **started))
    for second in (started | {"position": 2, "action_key": "k-2"}, RAN | {"action_key": "k-2"},
                   RAN | {"position": 2}):                              # the last one has a key that is already used
        with pytest.raises(sa.exc.IntegrityError), database.begin() as db:
            db.execute(sa.insert(case_steps).values(case_id=case_id, **second))


# ---- a stop halfway -----------------------------------------------------------------------------------------------


def test_an_action_that_crashes_stays_unknown_and_goes_to_a_person(store):
    def crash(*_: Any) -> Any:
        raise RuntimeError("card 4111 1111 1111 1111")

    case = _payment()
    with patch.object(agent, "execute_tool", crash):
        case_id = _run_payment(store, None, case)
    saved = store.load(case_id)
    assert saved.case.status == "needs_check" and saved.unfinished is not None
    assert saved.case.close_reason == "stopped_during_retry_payment_so_check_if_it_ran"
    assert store.waiting_for_a_person() == [case_id] and not case_runner.work_on(store, None, case_id)
    assert [e["kind"] for e in saved.case.trail] == ["error"] and "4111" not in str(saved)


# ---- the database fails: nothing more runs ------------------------------------------------------------------------

def _break(database: sa.Engine) -> None:
    with database.begin() as db:
        db.execute(sa.text("ALTER TABLE case_steps RENAME TO gone"))


def test_with_no_database_nothing_starts():
    spy: list[str] = []
    nobody = CaseStore(connect("postgresql://user:hidden-word@127.0.0.1:1/none"))
    with patch.object(payment_agent, "run_case", lambda *_: spy.append("the agent started")), pytest.raises(
            engine.NotSaved) as problem:
        _run_payment(nobody, None, _payment())
    assert spy == [] and "hidden-word" not in str(problem.value)


@pytest.mark.parametrize("kind", ["payment"])
def test_a_database_failure_before_an_action_means_it_does_not_run(store, database, kind):
    """The case is saved, then the table disappears while the model is thinking."""
    spy: list[str] = []

    def think(*_args: Any, **_kwargs: Any) -> Any:
        _break(database)
        return reply("", [("name_cause", {"cause": "card_declined"})]) if kind == "payment" else REMIND

    with patch.object(engine, "call_with_retry", think), pytest.raises(engine.NotSaved), \
            patch.object(agent, "execute_tool", lambda name, *_: spy.append(name)), \
            patch.object(checkout_trigger, "execute_checkout_action", lambda name, *_: spy.append(name)):
        if kind == "payment":
            _run_payment(store, object(), _payment(1500, MESSY))
        else:
            _run_checkout(store, object(), make_checkout_case())
    assert spy == [] and [r["status"] for r in _rows(database, cases)] == ["open"]


def test_a_database_failure_while_an_action_runs_stops_the_next_one(store, database):
    runs: list[str] = []

    def execute(name: str, args: dict, case: Any) -> dict:
        runs.append(name)
        _break(database)
        return {"status": "failed", "delay_minutes": args["delay_minutes"]}

    with patch.object(agent, "execute_tool", execute), pytest.raises(engine.NotSaved):
        _run_payment(store, None, _payment())
    assert runs == ["retry_payment"]                                    # a timeout allows 3: the other 2 never ran
    with database.begin() as db:
        db.execute(sa.text("ALTER TABLE gone RENAME TO case_steps"))
    saved = store.load(_rows(database, cases)[0]["id"])
    assert saved.unfinished is not None and saved.case.trail == [] and saved.case.status == "open"


def test_no_action_runs_on_a_case_that_was_closed_in_the_database(store, database):
    case, spy = _payment(), []
    recorder = store.create(case, SOURCE)
    with database.begin() as db:
        db.execute(sa.update(cases).values(status="escalated"))
    with patch.object(agent, "execute_tool", lambda name, *_: spy.append(name)), pytest.raises(engine.NotSaved):
        payment_agent.run_case(None, case, recorder)
    assert spy == []


def test_an_error_never_repeats_the_customer_data_in_the_row(store):
    """PostgreSQL answers a refused row with "Failing row contains (...)": the whole row."""
    case = _payment()
    recorder = store.create(case, SOURCE)
    case.status = "nonsense"
    with pytest.raises(engine.NotSaved) as problem:
        recorder.save(case)
    assert "IntegrityError" in str(problem.value) and "Test Person" not in str(problem.value)
    assert problem.value.__suppress_context__                           # so a printed traceback does not show it either


# ---- the same event twice -----------------------------------------------------------------------------------------

def _count(action: list[str]) -> Any:
    """Every action that really runs is written down, then answered as usual."""
    def counted(real: Any) -> Any:
        def execute(name: str, args: dict, case: Any) -> dict:
            action.append(name)
            return real(name, args, case)
        return execute

    return (patch.object(agent, "execute_tool", counted(agent.execute_tool)), patch.object(
        checkout_trigger, "execute_checkout_action", counted(checkout_trigger.execute_checkout_action)))


@pytest.mark.parametrize("kind", ["payment"])
def test_the_same_event_20_times_at_the_same_moment_is_one_case_with_each_action_once(schema, database, store, kind):
    ran: list[str] = []
    answers: list[Any] = []
    start = threading.Barrier(20)

    def model(*_args: Any, **_kwargs: Any) -> Any:
        """The reply for how far this case is: a reminder first, then closing it."""
        return REMIND if not ran else STOP

    def send() -> None:
        own = CaseStore(connect(os.environ["TEST_DATABASE_URL"], schema))       # a connection of its own
        case = make_payment_case(gateway_response="insufficient_funds") if kind == "payment" else make_checkout_case()
        try:
            start.wait(timeout=30)
            answers.append((_run_payment if kind == "payment" else _run_checkout)(own, object(), case))
        except Exception as problem:
            answers.append(problem)
        finally:
            own.database.dispose()

    first, second = _count(ran)
    with _luck(FAIL), patch.object(engine, "call_with_retry", model), first, second:
        threads = [threading.Thread(target=send) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    [row] = _rows(database, cases)
    assert answers == [row["id"]] * 20
    once = (["send_recovery_message", "offer_alt_method", "mark_unresolved"] if kind == "payment"
            else ["send_cart_reminder", "mark_unresolved"])
    assert ran == once == [r["action"] for r in _rows(database) if r["outcome"] == "executed"]


@pytest.mark.parametrize("field, value, name", [("amount", 1500.01, "amount_paise")])
def test_a_repeat_with_other_content_changes_nothing_and_is_reported(store, database, field, value, name):
    ran: list[str] = []
    case = _payment()
    other = copy.deepcopy(case)
    setattr(other.transaction, field, value)
    first, _ = _count(ran)
    with _luck(FAIL), first:
        case_id = _run_payment(store, None, case)
        before = (_rows(database, cases), _rows(database), len(ran))
        with pytest.raises(case_store.DifferentContent) as problem:
            _run_payment(store, None, other)
    assert (_rows(database, cases), _rows(database), len(ran)) == before
    assert (problem.value.case_id, problem.value.fields) == (case_id, [name])
    assert "SOMEONE" not in str(problem.value)
    with open(audit_log.LOG_PATH, encoding="utf-8") as log:
        assert '"event_refused"' in log.read()


def test_two_payments_of_the_same_customer_and_amount_stay_two_cases(store, database):
    one, two = _payment(), _payment()
    assert {**one.transaction.__dict__, "transaction_id": ""} == {**two.transaction.__dict__, "transaction_id": ""}
    with _luck(FAIL):
        ids = {_run_payment(store, None, one), _run_payment(store, None, two)}
        # and the same outside id from another source is another event
        ids.add(case_runner.run_payment(store, None, _again(one), "another_shop"))
    assert len(ids) == 3 == len(_rows(database, cases))


def _again(case: Any) -> Any:
    fresh = make_payment_case()
    fresh.transaction = copy.deepcopy(case.transaction)
    return fresh


@pytest.mark.parametrize("change", [{"amount_paise": 999}])
def test_the_database_itself_refuses_a_second_case_for_one_event(database, change):
    with database.begin() as db:
        db.execute(sa.insert(cases).values(**CASE))
    with pytest.raises(sa.exc.IntegrityError, match="one_case_per_event"), database.begin() as db:
        db.execute(sa.insert(cases).values(**CASE | change))


# ---- the same action twice ----------------------------------------------------------------------------------------

def test_every_action_has_its_own_fixed_key_saved_before_it_runs(store, database):
    seen: list[str] = []
    real = agent.execute_tool

    def execute(name: str, args: dict, case: Any) -> dict:
        seen.append(_rows(database)[-1]["action_key"])
        assert _rows(database)[-1]["outcome"] == "started"
        return real(name, args, case)

    with _luck(FAIL), patch.object(agent, "execute_tool", execute):
        _run_payment(store, None, _payment())
        _run_payment(store, None, _payment())
    base = [r["key_base"].hex for r in _rows(database, cases)]
    assert seen == [f"{b}-{n}" for b in base for n in (1, 2, 3, 4)]
    assert base[0] != base[1] and max(map(len, seen)) <= 36
    assert [r["action_key"] for r in _rows(database) if r["started_at"]] == seen


# ---- two programs at once, and programs that are killed -----------------------------------------------------------

# A program of its own. It writes every action that really runs to a file, which stands for the outside world.
PROGRAM = """
import os, sys, time
import agent, case_runner, case_store, sim
from fake_llm import make_payment_case
schema, world, code, stop_at = sys.argv[1:]
real, runs = agent.execute_tool, []
def note(name):
    with open(world, "a") as f:
        f.write(name + chr(10))
def execute(name, args, case):
    runs.append(name)
    if stop_at == "during":
        os._exit(9)
    note(name)
    if stop_at == "slow":
        time.sleep(1.5)
    return real(name, args, case)
agent.execute_tool, sim.draw = execute, lambda *_: 0.999999
if stop_at == "after":
    agent._update_case_state = lambda *_: os._exit(9)
if stop_at in ("before", "between"):
    save = case_store.CaseRecorder.starting
    def starting(self, *a):
        if stop_at == "before" or runs:
            os._exit(9)
        save(self, *a)
    case_store.CaseRecorder.starting = starting
store = case_store.CaseStore(case_store.connect(os.environ["TEST_DATABASE_URL"], schema))
print("ready", flush=True)
job = sys.stdin.readline().strip()
if job == "new":
    case = make_payment_case(gateway_response=code, amount=1500.0)
    print(case_runner.run_payment(store, None, case, "tests"))
else:
    steps = 0
    while case_runner.work_on(store, None, int(job)):
        steps += 1
    print(steps > 0)
"""


def _programs(schema: str, world: Path, *stop_at: str) -> list[Any]:
    """Started side by side, to save time. Each waits until it is told what to do: "new", or the id of a case."""
    found = [subprocess.Popen(
        [sys.executable, "-c", PROGRAM, schema, str(world), "insufficient_funds", stop], cwd=HERE, text=True,
        env=os.environ | {"PYTHONUTF8": "1"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for stop in stop_at]
    for one in found:
        assert one.stdout is not None and one.stdout.readline() == "ready\n"
    return found


def _done(world: Path) -> list[str]:
    return world.read_text(encoding="utf-8").split() if world.exists() else []


def _let_the_claim_run_out(database: sa.Engine) -> None:
    with database.begin() as db:
        db.execute(sa.update(cases).values(claim_ends_at=sa.func.now() - timedelta(seconds=1)))


ALL = ["send_recovery_message", "offer_alt_method", "mark_unresolved"]     # what the rule does when nothing works


def test_two_programs_start_the_same_case_and_only_one_works_on_it(schema, database, store, tmp_path):
    world = tmp_path / "world"
    recorder = store.create(_payment(1500, "insufficient_funds"), SOURCE)
    _let_the_claim_run_out(database)                                    # a saved case that nobody works on
    both = _programs(schema, world, "slow", "slow")
    for one in both:
        one.stdin.write(f"{recorder.case_id}\n")
        one.stdin.flush()
    said = [one.communicate(timeout=60) for one in both]
    assert sorted(out.split()[-1] for out, _ in said) == ["False", "True"], said
    assert _done(world) == ALL and store.load(recorder.case_id).case.status == "unresolved"


@pytest.mark.parametrize("stop_at, ran_before, ran_after, status, reason", [
    # Killed before any action: the case runs again, and each action runs once.
    ("before", [], ALL, "unresolved", ""),
    # Killed while an action runs, or after it ran and before its result was saved: nobody can tell which, so it is
    # never run again. A person checks.
    ("during", [], [], "needs_check", "stopped_during_send_recovery_message_so_check_if_it_ran"),
    ("after", ALL[:1], ALL[:1], "needs_check", "stopped_during_send_recovery_message_so_check_if_it_ran"),
    # Killed between two actions: the first one is not repeated.
    ("between", ALL[:1], ALL[:1], "needs_check", "stopped_after_an_action_ran_so_check_what_is_left"),
])
def test_a_killed_program_never_makes_an_action_run_twice(
        schema, database, store, tmp_path, stop_at, ran_before, ran_after, status, reason):
    world = tmp_path / "world"
    killed, *others = _programs(schema, world, stop_at, "never", "never", "never")
    _, error = killed.communicate("new\n", timeout=60)
    assert killed.returncode == 9, error
    [row] = _rows(database, cases)
    assert row["status"] == "open" and _done(world) == ran_before

    def take_over() -> str:
        out, error = others.pop().communicate(f"{row['id']}\n", timeout=60)
        assert out, error
        return out.split()[-1]

    assert take_over() == "False" and _done(world) == ran_before        # the killed program still holds the case
    _let_the_claim_run_out(database)
    assert take_over() == str(stop_at == "before")
    assert take_over() == "False"                                       # and once more: nothing
    assert _done(world) == ran_after
    saved = store.load(row["id"])
    assert (saved.case.status, saved.case.close_reason) == (status, reason)
    assert store.waiting_for_a_person() == ([row["id"]] if status == "needs_check" else [])
    assert (saved.unfinished is not None) == (stop_at in ("during", "after"))


@pytest.mark.parametrize("moment", ["before an action", "while an action runs"])
def test_a_slow_program_that_lost_its_claim_runs_nothing_more(store, database, moment):
    """It was not dead, only slow. Another program took the case over in the meantime."""
    ran: list[str] = []
    others: list[Any] = []

    def take_over() -> None:
        _let_the_claim_run_out(database)
        others.append(store.claim(_rows(database, cases)[0]["id"]))

    def think(*_args: Any, **_kwargs: Any) -> Any:
        if moment == "before an action":
            take_over()
        return reply("", [("name_cause", {"cause": "insufficient_funds"})])

    def execute(name: str, args: dict, case: Any) -> dict:
        ran.append(name)
        take_over()
        return {"status": "sent_no_response"}

    with patch.object(engine, "call_with_retry", think), patch.object(agent, "execute_tool", execute), \
            pytest.raises(engine.NotSaved):
        _run_payment(store, object(), _payment(1500, MESSY))
    status = store.load(_rows(database, cases)[0]["id"]).case.status
    if moment == "before an action":
        assert ran == [] and others[0] is not None and status == "open"
    else:
        assert ran == ["send_recovery_message"] and others == [None] and status == "needs_check"


def test_a_closed_or_unknown_case_is_never_worked_on(store):
    with _luck(WORK):
        case_id = _run_payment(store, None, _payment())
    assert case_runner.work_on(store, None, case_id) is False
    with pytest.raises(KeyError):
        case_runner.work_on(store, None, case_id + 1)


# ---- migrations ---------------------------------------------------------------------------------------------------

def test_migrations_work_on_an_empty_database_and_can_be_undone_and_applied_again(database):
    tables = TABLES
    assert _tables(database) == tables
    _alembic(database, (command.downgrade, "base"))
    assert _tables(database) == {"alembic_version"}
    _alembic(database, (command.upgrade, "head"))
    assert _tables(database) == tables
    with _luck(WORK):
        assert CaseStore(database).load(_run_payment(CaseStore(database), None, _payment()))


def test_the_second_migration_keeps_the_cases_that_are_already_saved(database):
    _alembic(database, (command.downgrade, "0001"))
    with database.begin() as db:
        for _ in range(2):                                              # the first version allowed the same id twice
            case_id = db.scalar(sa.text(
                "INSERT INTO cases (kind, reference, customer_id, amount_paise, status, close_reason, gateway_response,"
                " customer_name, payment_method) VALUES ('payment', 'T1', 'C1', 100, 'open', '', 'x', '', '')"
                " RETURNING id"))
            for position, outcome, result in ((1, "executed", '{"status": "failed"}'), (2, "started", None)):
                db.execute(sa.text(
                    "INSERT INTO case_steps (case_id, position, kind, turn, happened_at, started_at, decided_by,"
                    " action, input, outcome, reason, result) VALUES (:c, :p, 'action', 1, now(), now(), 'rule',"
                    " 'retry_payment', '{}', :o, '', CAST(:r AS jsonb))"),
                    {"c": case_id, "p": position, "o": outcome, "r": result})
    _alembic(database, (command.upgrade, "head"))
    old, steps = _rows(database, cases), _rows(database)
    assert [r["source"] for r in old] == [f"before_sources_{r['id']}" for r in old]
    assert [s["action_key"] for s in steps] == [f"{r['key_base'].hex}-{n}" for r in old for n in (1, 2)]
    store = CaseStore(database)
    assert store.claim(case_id) is None and store.load(case_id).case.status == "needs_check"
    _alembic(database, (command.downgrade, "0001"))
    with database.begin() as db:                                        # undone, it still waits for a person
        assert list(db.scalars(sa.text("SELECT status FROM cases ORDER BY id"))) == ["open", "escalated"]
        assert db.scalar(sa.text("SELECT count(*) FROM case_steps")) == 4


def test_the_code_and_the_migrations_describe_the_same_tables(database):
    with database.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        assert compare_metadata(context, case_tables.metadata) == []


# ---- nothing secret is saved --------------------------------------------------------------------------------------

def test_no_key_prompt_or_discount_code_is_saved(store, database, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-not-a-real-key")
    with _luck(FAIL), _says(reply("", [("name_cause", {"cause": "bank_server_error"})]), _discount(5), STOP):
        _run_payment(store, object(), _payment(1500, MESSY))
        _run_checkout(store, object(), make_checkout_case(cart_value=2000.0))
    text = json.dumps([_rows(database, cases), _rows(database)], default=str)
    assert "offer_discount_code" in text and "AIza" not in text
    code = next(r["result"]["code"] for r in _rows(database) if r["action"] == "offer_discount_code")
    assert "*" in code
    for prompt in (payment_agent.rules_first.CAUSE_CONFIG.system_instruction, checkout_trigger.CHECKOUT_SYSTEM_PROMPT):
        assert not [line for line in str(prompt).splitlines() if len(line) > 30 and line in text]


# ---- the agents decide as before, also through the queue ----------------------------------------------------------

def _through_the_queue(database: sa.Engine, client: Any, case: Any) -> int:
    """Saved first, then run as the worker does it, job by job. The clock jumps to the time of the next job."""
    now = [NOW]
    store = CaseStore(database, lambda: now[0])
    case_id, _ = case_runner.receive(store, case, SOURCE)
    while (due := store.still_open())[0]:
        assert due[1] is not None
        now[0] = max(now[0], due[1])
        assert case_runner.run_next(store, client) is not None
    return case_id


def _without_times(case: Any) -> dict[str, Any]:
    found = dataclasses.asdict(case)
    return {**found, "trail": [{k: v for k, v in e.items() if k != "time"} for e in found["trail"]]}


def test_the_payment_agent_gives_the_same_results_with_a_database_on_the_160_saved_cases(store, database):
    """Without a database it is compared with the tested version in test_payment_agent.py."""
    record = rf.read_freeze()
    assert record is not None
    test = rf.build(SAVED_DIR / CLAUDE, SAVED_DIR / CHATGPT)
    rows = score.reply_rows([json.loads(line) for line in (SAVED_DIR / "rules_first" / "replies.jsonl").read_text(
        encoding="utf-8").split("\n") if line])
    waits = 0
    for case in test.cases:
        done = []
        asked: list[int] = []
        for way in ("no database", "at once", "queue"):
            replay = score.Replay(rows, score.unit_key(record["id"], "B", case.id))
            calls: list[int] = []

            def ask(client: Any, contents: Any, config: Any, *, replay: Any = replay, calls: list[int] = calls,
                    **_: Any) -> Any:
                calls.append(1)
                return replay(client, contents, config)

            fresh = case.fresh()
            with sim.seeded(rf.LUCK_SEED), patch.object(engine, "call_with_retry", ask), \
                    patch.object(agent, "execute_tool", rf.simulator(test.answers[case.id].cause)):
                if way == "queue":
                    case_id = _through_the_queue(database, object(), fresh)
                    fresh = store.load(case_id).case
                    fresh.transaction.created_at = case.fresh().transaction.created_at      # (the same, in UTC)
                    waits += sum(r["due_at"] is not None for r in _rows(database) if r["case_id"] == case_id)
                elif way == "at once":
                    assert _same(store.load(_run_payment(store, object(), fresh)).case, fresh)
                else:
                    payment_agent.run_case(object(), fresh)
            done.append(_without_times(fresh))
            asked.append(len(calls))
            if way == "at once":
                with database.begin() as db:                            # so that the queue gets a new event
                    db.execute(sa.text("TRUNCATE cases, case_steps RESTART IDENTITY CASCADE"))
        assert done[0] == done[1] == done[2] and asked[0] == asked[1] == asked[2], case.id
    assert len(test.cases) == 160 and waits > 50


@pytest.mark.parametrize("queue", [True])
def test_the_checkout_agent_gives_the_same_results_with_a_database_on_the_40_saved_cases(store, database, queue):
    """The saved proposals are given again, and the results must be those in checkout_results.json. That file leaves out
    the reason the model gave for closing a case, so a stand-in is used for it."""
    data = json.loads((HERE / "checkout_results.json").read_text(encoding="utf-8"))["cases"]
    for old in data:
        for entry in old["trail"]:
            if entry.get("action") in ("mark_unresolved", "escalate_to_human"):
                entry["input"] = {"reason": "left out of the file"}
        turns: dict[int, list[Any]] = {}
        for entry in old["trail"]:
            turns.setdefault(entry["turn"], []).append(entry)
        ran = [e for e in old["trail"] if e.get("outcome") == "executed"]
        assert not [e for e in old["trail"] if e.get("outcome") in ("invalid", "skipped")]
        answers = [reply("".join(e.get("text", "") for e in turn),
                         [(e["action"], e["input"]) for e in turn if e["kind"] == "action"]) for turn in turns.values()]
        results = [e["result"] for e in ran]

        def execute(name: str, args: dict, case: Any, results: list[str] = results) -> dict:
            return {"status": results.pop(0)}

        case = CheckoutCase(CheckoutSession(old["session_id"], old["customer_id"], old["cart_value"],
                                            old["drop_off_stage"], "mobile", 5, old["session_signal"]))
        with patch.object(checkout_trigger, "execute_checkout_action", execute), _says(*answers, reply("", [])):
            case_id = (_through_the_queue(database, object(), case) if queue
                       else _run_checkout(store, object(), case))
        loaded = store.load(case_id).case
        assert (queue or _same(loaded, case)) and results == []
        assert loaded.status == old["status"] and loaded.approval_flags == old["approval_flags"]
        mine, theirs = ([(e["action"], e["input"], e["outcome"], e["result"]) for e in trail if e["kind"] == "action"]
                        for trail in (loaded.trail, old["trail"]))
        assert mine == theirs
    assert len(data) == 40


# ---- these need no database ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("url", ["mysql://u:secret-word@localhost/x"])
def test_a_missing_or_wrong_address_is_refused_without_repeating_it(monkeypatch, url):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(case_store.DatabaseNotSetUp) as problem:
        connect(url)
    assert "secret-word" not in str(problem.value)


@pytest.mark.parametrize("ci, expected", [("true", pytest.fail.Exception), ("", pytest.skip.Exception)])
def test_a_missing_database_skips_here_but_fails_in_github_actions(monkeypatch, ci, expected):
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    with pytest.raises(expected, match="set TEST_DATABASE_URL"):
        require_tag(_problem(), {"CI": ci})


def test_a_recorder_that_fails_stops_the_engine_before_the_action():
    """The engine's own promise, with no database at all."""
    spy: list[str] = []

    def refuse(*_: Any) -> None:
        raise engine.NotSaved("no")

    recorder: Any = SimpleNamespace(starting=refuse, save=lambda *_: None)
    with patch.object(agent, "execute_tool", lambda name, *_: spy.append(name)), pytest.raises(engine.NotSaved):
        payment_agent.run_case(None, _payment(), recorder)
    assert spy == []
