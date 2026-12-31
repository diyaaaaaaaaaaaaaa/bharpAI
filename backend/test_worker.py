"""
Background jobs (case_store.py, case_runner.py, worker.py, gemini_limit.py, waiting.py, main.py), on a real PostgreSQL.

Time is a clock that the test moves, so nothing here really waits. Only fake models and simulated actions are used.
The 160 payments and the 40 checkouts of the evaluations also run through the queue: see test_case_store.py.
"""
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from google.genai import errors

import agent
import case_runner
import case_store
import checkout_trigger
import engine
import main
import payment_agent
import waiting
import worker
from case_fixtures import _alembic, _rows
from case_store import CLAIM_SECONDS, CaseStore
from case_tables import case_steps, cases, gemini_calls
from fake_llm import make_checkout_case, make_payment_case
from gemini_limit import GeminiLimit, LimitedGemini
from live_budget import MAX_PER_DAY, MIN_SPACING_SECONDS
from test_case_store import FAIL, MESSY, REMIND, STOP, _luck, _payment, _says, reply

HERE = Path(__file__).resolve().parent
START = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
SOURCE = "tests"


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def forward(self, **step: float) -> None:
        self.now += timedelta(**step)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(database, clock):
    return CaseStore(database, clock)


@pytest.fixture
def ran():
    """Every action that really runs, in order. All of them fail, so a case goes on as long as its rule allows."""
    done: list[str] = []
    payment, checkout = agent.execute_tool, checkout_trigger.execute_checkout_action

    def write_down(real: Any) -> Any:
        def execute(name: str, args: dict, case: Any) -> dict:
            done.append(name)
            return real(name, args, case)
        return execute

    with _luck(FAIL), patch.object(agent, "execute_tool", write_down(payment)), patch.object(
            checkout_trigger, "execute_checkout_action", write_down(checkout)):
        yield done


def _receive(store: CaseStore, case: Any) -> int:
    case_id, new = case_runner.receive(store, case, SOURCE)
    assert new
    return case_id


def _run_all(store: CaseStore, client: Any = None) -> int:
    """Everything that is due now. How many jobs that was."""
    jobs = 0
    while case_runner.run_next(store, client) is not None:
        jobs += 1
    return jobs


def _row(store: CaseStore) -> dict[str, Any]:
    [row] = _rows(store.database, cases)
    return row


def _named(cause: str) -> Any:
    return reply("", [("name_cause", {"cause": cause})])


def _model(answer: Any) -> tuple[Any, list[int]]:
    """A model that always gives this answer (or raises it), and the list of its calls."""
    calls: list[int] = []

    def ask(*_args: Any, **_kwargs: Any) -> Any:
        calls.append(1)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return patch.object(engine, "call_with_retry", ask), calls


BUSY = errors.ServerError(503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}})
WRONG_KEY = errors.ClientError(400, {"error": {"message": "API key not valid", "status": "INVALID_ARGUMENT"}})


# ---- waiting ------------------------------------------------------------------------------------------------------

def test_a_retry_really_waits_5_minutes_and_nobody_is_blocked_meanwhile(store, clock, ran):
    _receive(store, _payment())
    for retry in range(1, 4):                                           # a timeout allows three retries
        assert _run_all(store) >= 1 and len(ran) == retry - 1
        row = _row(store)
        assert row["claimed_by"] is None and row["next_run_at"] == clock.now + timedelta(minutes=5)
        clock.forward(minutes=4, seconds=59)
        assert _run_all(store) == 0 and len(ran) == retry - 1           # one second too early
        clock.forward(seconds=1)
        assert case_runner.run_next(store, None) is not None and len(ran) == retry
    _run_all(store)
    assert ran == ["retry_payment"] * 3 + ["mark_unresolved"] and _row(store)["status"] == "unresolved"
    assert [(s["position"], s["outcome"]) for s in _rows(store.database)] == [(n, "executed") for n in (1, 2, 3, 4)]


def test_other_cases_run_while_one_waits(store, ran):
    _receive(store, _payment())
    _run_all(store)
    _receive(store, _payment(1500, "insufficient_funds"))
    _run_all(store)
    assert ran == ["send_recovery_message", "offer_alt_method", "mark_unresolved"]


def test_all_checks_are_made_again_after_a_wait(store, clock, ran):
    """The amount is above the approval threshold now, so the retry that was planned is held."""
    case_id = _receive(store, _payment())
    _run_all(store)
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(amount_paise=900_000))
    clock.forward(minutes=5)
    _run_all(store)
    [step] = _rows(store.database)
    assert ran == [] and (step["position"], step["outcome"], step["held_paise"]) == (1, "pending_approval", 900_000)
    assert store.load(case_id).case.status == "pending_approval" and store.load(case_id).planned is None


def test_a_case_that_was_closed_while_it_waited_does_nothing_more(store, clock, ran):
    case_id = _receive(store, _payment())
    _run_all(store)
    with store.database.begin() as db:
        db.execute(sa.update(cases).values(status="resolved", next_run_at=None))
    clock.forward(days=1)
    assert _run_all(store) == 0 and not case_runner.work_on(store, None, case_id) and ran == []


def test_the_saved_cause_is_used_after_a_pause_and_gemini_is_asked_once(store, clock, ran):
    model, calls = _model(_named("insufficient_funds"))
    _receive(store, _payment(1500, MESSY))
    with model:
        assert _run_all(store, object()) == 3                           # each action is a job of its own
    assert ran == ["send_recovery_message", "offer_alt_method", "mark_unresolved"] and len(calls) == 1
    actions = [s for s in _rows(store.database) if s["kind"] == "action"]
    assert {(s["cause"], s["cause_from"]) for s in actions} == {("insufficient_funds", "model")}


def test_the_saved_cause_is_used_after_a_planned_wait(store, clock, ran):
    model, calls = _model(_named("bank_server_error"))
    _receive(store, _payment(1500, MESSY))
    with model:
        _run_all(store, object())
        assert ran == [] and len(calls) == 1
        clock.forward(minutes=5)
        _run_all(store, object())
    assert ran[0] == "retry_payment" and len(ran) > 1 and len(calls) == 1


def test_the_saved_cause_is_used_after_a_crash_that_followed_a_blocked_action(store, clock):
    """No action ran, so the case may go on after the crash. The cause is saved with the blocked action."""
    _receive(store, _payment(1500, MESSY))
    seen: list[Any] = []

    def blocked(client: Any, case: Any, recorder: Any, so_far: Any, actions: Any) -> Any:
        seen.append(so_far)
        if so_far is None:
            entry = {"kind": "action", "turn": 1, "time": START.isoformat(), "action": "retry_payment",
                     "input": {"delay_minutes": 5}, "outcome": "blocked", "reason": "x", "result": None,
                     "decided_by": "rule", "cause": "card_declined", "cause_from": "model"}
            case.trail.append(entry)
            recorder.save(case)
        raise KeyboardInterrupt                                         # the program dies here

    with patch.object(payment_agent, "run_case", blocked):
        for _ in range(2):
            with pytest.raises(KeyboardInterrupt):
                case_runner.run_next(store, object())
            clock.forward(seconds=CLAIM_SECONDS)
    assert seen[0] is None and (seen[1].cause, seen[1].turns) == ("card_declined", 1)


def test_a_result_and_the_next_job_are_saved_together_or_not_at_all(store, clock, ran):
    _receive(store, _payment(1500, "insufficient_funds"))

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("the next job cannot be saved")

    with patch.object(case_store.CaseRecorder, "_give_back", fail), pytest.raises(engine.NotSaved):
        case_runner.run_next(store, None)
    [step] = _rows(store.database)
    assert ran == ["send_recovery_message"] and step["outcome"] == "started" and step["result"] is None
    clock.forward(seconds=CLAIM_SECONDS)
    _run_all(store)
    assert ran == ["send_recovery_message"] and _row(store)["status"] == "needs_check"


def test_a_checkout_finishes_in_one_job_with_the_tested_model_only(store, ran):
    used: list[Any] = []
    answers = [REMIND, STOP]

    def ask(*_args: Any, **options: Any) -> Any:
        used.append(options.get("models"))
        return answers.pop(0)

    _receive(store, make_checkout_case())
    with patch.object(engine, "call_with_retry", ask):
        assert _run_all(store, object()) == 1
    assert ran == ["send_cart_reminder", "mark_unresolved"] and _row(store)["status"] == "unresolved"
    assert used == [("gemini-3.5-flash-lite",)] * 2


# ---- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("problem, label", [
    (BUSY, "model_api_error_503"), (TimeoutError(), "timeout"), (httpx.ReadTimeout("slow"), "timeout"),
    (httpx.ConnectError("no route"), "network_error")])          # (httpx: what Google's library really raises)
@pytest.mark.parametrize("kind", ["payment", "checkout"])
def test_when_gemini_is_down_the_case_waits_longer_each_time_and_then_a_person_gets_it(
        store, clock, ran, kind, problem, label):
    _receive(store, _payment(1500, MESSY) if kind == "payment" else make_checkout_case())
    model, calls = _model(problem)
    with model:
        for tries, minutes in enumerate((1, 4, 16, 64), start=1):
            assert _run_all(store, object()) == 1 == len(calls) - tries + 1
            row = _row(store)
            assert (row["status"], row["tries"]) == ("open", tries)
            assert row["next_run_at"] == clock.now + timedelta(minutes=minutes)
            clock.forward(minutes=minutes, seconds=-1)
            assert _run_all(store, object()) == 0
            clock.forward(seconds=1)
        assert _run_all(store, object()) == 1
        clock.forward(days=9)
        assert _run_all(store, object()) == 0 and len(calls) == 5
    row = _row(store)
    assert (row["status"], row["close_reason"]) == ("needs_check", f"gemini_failed_5_times_last_{label}")
    assert ran == [] and row["claimed_by"] is None


def test_when_gemini_is_back_the_case_goes_on_and_the_count_starts_again(store, clock, ran):
    _receive(store, _payment(1500, MESSY))
    with _model(BUSY)[0]:
        _run_all(store, object())
    clock.forward(minutes=1)
    with _model(_named("bank_server_error"))[0]:
        _run_all(store, object())
    assert _row(store)["tries"] == 0 and _rows(store.database)[-1]["outcome"] == "planned"


@pytest.mark.parametrize("client, problem, reason", [
    (None, None, "gemini_key_missing_so_the_message_was_not_read"),
    (object(), WRONG_KEY, "gemini_call_failed_so_the_message_was_not_read")])
def test_a_problem_that_would_only_come_again_goes_to_a_person_at_once(store, ran, client, problem, reason):
    _receive(store, _payment(1500, MESSY))
    with _model(problem)[0]:
        assert _run_all(store, client) == 1
    assert (_row(store)["status"], _row(store)["close_reason"]) == ("needs_check", reason) and ran == []


def test_a_checkout_that_fails_after_an_action_is_not_tried_again(store, clock, ran):
    answers: list[Any] = [REMIND]

    def ask(*_args: Any, **_kwargs: Any) -> Any:
        if answers:
            return answers.pop()
        raise BUSY

    _receive(store, make_checkout_case())
    with patch.object(engine, "call_with_retry", ask):
        _run_all(store, object())
        clock.forward(days=1)
        _run_all(store, object())
    assert ran == ["send_cart_reminder"] and _row(store)["status"] == "needs_check"
    assert _row(store)["close_reason"] == "stopped_by_model_api_error_503_after_an_action_ran"


def test_a_case_that_keeps_crashing_before_its_first_action_stops_after_5_tries(store, clock, ran):
    _receive(store, _payment())
    for tries in range(1, 6):
        assert store.claim_next() is not None and _row(store)["tries"] == tries         # and then the program dies
        clock.forward(seconds=CLAIM_SECONDS - 1)
        assert store.claim_next() is None                                               # still held
        clock.forward(seconds=1)
    assert _run_all(store) == 0 and ran == []
    assert (_row(store)["status"], _row(store)["close_reason"]) == ("needs_check", "stopped_5_times_before_an_action")


@pytest.mark.parametrize("ran_one, reason", [
    (False, "stopped_during_send_recovery_message_so_check_if_it_ran"),
    (True, "stopped_after_an_action_ran_so_check_what_is_left")])
def test_the_worker_finds_crashed_cases_and_goes_on_with_the_next_job(store, clock, ran, ran_one, reason):
    crashed = _receive(store, _payment(1500, "insufficient_funds"))
    if ran_one:
        case_runner.run_next(store, None)
        assert store.claim_next() is not None                           # a crash between two actions
    else:
        recorder = store.claim_next()
        recorder.starting(recorder.case, 1, "send_recovery_message", {}, {"decided_by": "rule"})
    clock.forward(seconds=CLAIM_SECONDS)
    _receive(store, _payment(1500, "insufficient_funds"))
    before = len(ran)
    done = case_runner.run_next(store, None)
    assert done is not None and done.case_id != crashed                 # one call: the crash is handled on the way
    assert len(ran) == before + 1
    saved = store.load(crashed).case
    assert (saved.status, saved.close_reason) == ("needs_check", reason)


def test_a_planned_wait_is_not_taken_for_a_crash(store, clock, ran):
    """The case waits much longer than a claim lasts, after an action already ran."""
    _receive(store, _payment())
    _run_all(store)
    clock.forward(minutes=5)
    _run_all(store)                                                     # the first retry ran, the second is planned
    clock.forward(seconds=CLAIM_SECONDS * 100)
    case_runner.run_next(store, None)
    assert ran == ["retry_payment"] * 2 and _row(store)["status"] == "open"


# ---- the Gemini limit ---------------------------------------------------------------------------------------------

class FakeGemini:
    def __init__(self) -> None:
        self.models, self.sent = self, 0

    def generate_content(self, **_request: Any) -> Any:
        self.sent += 1
        return _named("insufficient_funds")


def _fill(store: CaseStore, moment: datetime, calls: int) -> None:
    with store.database.begin() as db:
        db.execute(sa.insert(gemini_calls), [{"send_at": moment}] * calls)


def test_calls_of_all_workers_together_are_6_and_a_half_seconds_apart(store, database):
    """Eight workers at the same moment, each with a connection of its own. No two get the same place."""
    google = FakeGemini()
    waits: list[float] = []
    later: list[datetime] = []
    together = threading.Barrier(8)

    def ask() -> None:
        together.wait(timeout=30)
        try:
            LimitedGemini(google, store, waits.append).generate_content(model="m", contents=[], config=None)
        except GeminiLimit as limit:
            later.append(limit.until)

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(waits) == [0, 6.5, 13] and google.sent == 3           # longer waits do not block a worker
    assert later == [START + timedelta(seconds=19.5)] * 5
    assert [r["send_at"] - START for r in _rows(database, gemini_calls)] == [
        timedelta(seconds=n * MIN_SPACING_SECONDS) for n in range(3)]


def test_the_daily_limit_holds_until_midnight_in_california(store, clock, ran):
    midnight = datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc)
    google = FakeGemini()
    _fill(store, midnight - timedelta(days=1, seconds=1), 100)          # yesterday: does not count
    _fill(store, START, MAX_PER_DAY - 1)
    clock.forward(minutes=1)
    for _ in range(2):
        _receive(store, _payment(1500, MESSY))
    client = LimitedGemini(google, store, lambda _: None)
    _run_all(store, client)
    first, second = _rows(store.database, cases)
    assert google.sent == 1 and first["status"] == "unresolved"
    assert (second["status"], second["next_run_at"], second["tries"]) == ("open", midnight, 0)      # not a try
    clock.now = midnight - timedelta(seconds=1)
    assert _run_all(store, client) == 0
    clock.now = midnight
    _run_all(store, client)
    assert google.sent == 2 and _rows(store.database, cases)[1]["status"] == "unresolved"


def test_a_checkout_that_meets_the_limit_after_an_action_goes_to_a_person(store, clock, ran):
    class Reminds(FakeGemini):
        def generate_content(self, **_request: Any) -> Any:
            self.sent += 1
            return REMIND

    _fill(store, START, MAX_PER_DAY - 1)
    clock.forward(minutes=1)
    google = Reminds()
    _receive(store, make_checkout_case())
    _run_all(store, LimitedGemini(google, store, lambda _: None))
    assert google.sent == 1 and ran == ["send_cart_reminder"]
    assert _row(store)["close_reason"] == "stopped_by_the_gemini_limit_after_an_action_ran"


def test_if_the_calls_cannot_be_counted_nothing_is_sent(store):
    google = FakeGemini()
    with store.database.begin() as db:
        db.execute(sa.text("DROP TABLE gemini_calls"))
    with pytest.raises(engine.NotSaved):
        LimitedGemini(google, store).generate_content(model="m")
    assert google.sent == 0


# ---- getting cases in, and seeing them ----------------------------------------------------------------------------

@pytest.mark.parametrize("amount, problem", [
    (None, "missing"), (0, "zero"), (-5, "negative"), (0.0, "zero"), (float("nan"), "not_a_number"),
    ("100", "not_a_number"), (True, "not_a_number"), (10.005, "too_many_decimals"), (1e15, "too_large")])
def test_a_payment_without_a_usable_amount_is_saved_for_a_person_and_never_acted_on(store, clock, ran, amount, problem):
    case_id = _receive(store, _payment(amount))
    clock.forward(days=1)
    assert _run_all(store) == 0 and not case_runner.work_on(store, None, case_id) and ran == []
    saved = store.load(case_id).case
    reason = f"the_amount_is_{problem}_so_nothing_was_tried"
    assert (saved.status, saved.close_reason, saved.transaction.amount) == ("needs_check", reason, None)
    assert reason.replace("_", " ") in waiting.lines(store)[1]
    with pytest.raises(sa.exc.IntegrityError, match="no_work_without_an_amount"), store.database.begin() as db:
        db.execute(sa.update(cases).values(status="open", next_run_at=sa.func.now()))


def test_the_same_event_again_makes_no_second_job(store, ran):
    case = make_payment_case(gateway_response="insufficient_funds")
    case_id = _receive(store, case)
    assert case_runner.receive(store, case, SOURCE) == (case_id, False)
    _run_all(store)
    assert case_runner.receive(store, make_payment_case(gateway_response="insufficient_funds"), SOURCE) == (
        case_id, False)
    assert _run_all(store) == 0 and len(ran) == 3


def test_main_saves_the_samples_once_and_calls_nothing(store, capsys, monkeypatch, ran):
    monkeypatch.setattr(case_store, "connect", lambda: store.database)
    samples = [*main._samples(), {"transaction_id": "NO-AMOUNT", "customer_id": "C", "gateway_response": "x"}]
    monkeypatch.setattr(main, "_samples", lambda: samples)
    with patch.object(main.genai, "Client", side_effect=AssertionError("no Gemini here")):
        assert main.main([]) == 0
        assert "71 new, 0 already saved, 0 refused" in capsys.readouterr().out
        before = _rows(store.database, cases)
        assert main.main([]) == 0
        assert "0 new, 71 already saved, 0 refused" in capsys.readouterr().out
        samples[0] = {**samples[0], "amount": 1.0}
        assert main.main([]) == 0
    said = capsys.readouterr().out
    assert "0 new, 70 already saved, 1 refused" in said and "different amount_paise" in said
    assert _rows(store.database, cases) == before and len(before) == 71 and ran == []
    assert [r["reference"] for r in before if r["status"] == "needs_check"] == ["NO-AMOUNT"]


@pytest.mark.parametrize("program", [main.main, worker.main, waiting.main])
def test_each_command_says_what_to_do_without_a_database_or_with_old_tables(program, monkeypatch, capsys, database):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["program"])
    assert program() == 1 and "DATABASE_URL is not set" in capsys.readouterr().out
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:hidden-word@127.0.0.1:1/none")
    assert program() == 1
    said = capsys.readouterr().out
    assert "Is it running?" in said and "hidden-word" not in said
    _alembic(database, (command.downgrade, "0002"))
    for module in (case_store, worker, waiting):
        monkeypatch.setattr(module, "connect", lambda: database)
    assert program() == 1 and "alembic upgrade head" in capsys.readouterr().out


def test_the_list_shows_who_waits_and_why(store, clock, ran):
    assert waiting.lines(store) == ["0 cases waiting for a person"]
    _receive(store, _payment(9000))
    _receive(store, _payment(1500, MESSY))
    _receive(store, _payment(None))
    _receive(store, _payment(1500, "insufficient_funds"))               # finishes: not in the list
    _receive(store, _payment())                                         # waits for its time
    with _says(_named("unclear")):
        _run_all(store, object())
        clock.forward(minutes=5)
        assert case_runner.run_next(store, object()) is not None        # one messy retry, then a person
        while (found := store.still_open())[0] > 1:
            clock.now = max(clock.now, found[1])
            case_runner.run_next(store, object())
    listed = waiting.lines(store)
    assert listed[0] == "3 cases waiting for a person"
    assert "Rs 9,000.00  needs approval: retry_payment" in listed[1] and "has not run" in listed[1]
    assert "Rs 1,500.00  handed to a person: " in listed[2] and not listed[2].endswith(": ")
    assert listed[3].endswith("no usable amount  needs a check: the amount is missing so nothing was tried")
    assert listed[4].startswith("1 more not finished yet. The next step is due at ") and len(listed) == 5
    assert "Test Person" not in "".join(listed)


# ---- the worker program -------------------------------------------------------------------------------------------

def test_the_worker_goes_on_after_a_problem_and_stops_between_two_jobs(store, capsys, monkeypatch):
    monkeypatch.setattr(worker, "PROBLEM_SECONDS", 0.0)
    monkeypatch.setattr(worker, "IDLE_SECONDS", 0.0)
    stop = worker.Stop()
    answers: list[Any] = [engine.NotSaved("customer data"), None, case_runner.Done(7, "resolved")]

    def next_job(*_: Any) -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if answer is not None:
            stop.set()
        return answer

    monkeypatch.setattr(worker, "run_next", next_job)
    worker.work(store, None, stop)
    said = capsys.readouterr().out
    assert answers == [] and "case 7: resolved" in said and "NotSaved" in said and "customer data" not in said


# The stop signal comes at the worst moment: while the worker prints a line, or while it holds a lock to wait.
STOPPED = """
import io, signal, sys, threading
import worker
moment, sent = sys.argv[1], []
def send():
    if not sent:
        sent.append(1)
        signal.raise_signal(signal.SIGINT)
class Screen(io.RawIOBase):
    def writable(self):
        return True
    def write(self, data):
        if moment == "printing" and b"a step" in bytes(data):
            send()
        return len(data)
lines = []
def trace(frame, event, arg):
    if frame.f_code.co_name == "wait":
        lines.append(1)
        if len(lines) > 2:                  # past the first line, which takes the lock
            send()
    return trace
steps = []
def run_next(*_):
    if moment == "waiting":
        sys.settrace(trace)
        return None
    print("a step", flush=True)
    steps.append("finished")
    return None
class Store:
    def __init__(self, *_): pass
    def check(self): pass
worker.connect, worker.CaseStore, worker.run_next = lambda: None, Store, run_next
sys.stdout = io.TextIOWrapper(io.BufferedWriter(Screen()), write_through=True)
code = worker.main()
sys.settrace(None)
sys.stderr.write(f"{code} {len(sent)} {len(steps)}")
"""


@pytest.mark.parametrize("moment, steps", [("printing", 1), ("waiting", 0)])
def test_a_stop_signal_at_the_worst_moment_neither_breaks_the_step_nor_hangs(moment, steps):
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    done = subprocess.run([sys.executable, "-c", STOPPED, moment], cwd=HERE, env=env, capture_output=True, text=True,
                          timeout=30)
    assert done.stderr == f"0 1 {steps}"


# A real worker (worker.main) in a program of its own. Every action that runs is written to a file, which stands for the
# outside world. The time is read from a file too, so the test can move it.
PROGRAM = """
import os, sys, time
from datetime import datetime
import agent, case_store, sim, worker
schema, world, clock, mode = sys.argv[1:]
real = agent.execute_tool
def note(text):
    with open(world, "a") as f:
        f.write(text + chr(10))
def now():
    while True:
        try:
            with open(clock) as f:
                text = f.read()
            if text.endswith("!"):          # otherwise it is being written now
                return datetime.fromisoformat(text[:-1])
        except OSError:
            pass
        time.sleep(0.01)
def execute(name, args, case):
    note(case.transaction.transaction_id + ":" + name)
    if mode == "hang":
        time.sleep(60)
    time.sleep(1.0 if mode == "slow" else 0.01)
    if mode == "slow":
        note("finished")
    return real(name, args, case)
agent.execute_tool, sim.draw = execute, lambda *_: 0.999999
database = case_store.connect(os.environ["TEST_DATABASE_URL"], schema)
worker.connect = lambda: database
worker.CaseStore = lambda found: case_store.CaseStore(found, now)
worker.IDLE_SECONDS = 0.05
sys.exit(worker.main())
"""


class World:
    """The worker programs of one test, their clock, and what they did."""

    def __init__(self, folder: Path, schema: str, clock: Clock) -> None:
        self.folder, self.schema, self.clock = folder, schema, clock
        self.programs: list[Any] = []
        self.move(minutes=0)

    def move(self, **step: float) -> None:
        self.clock.forward(**step)
        (self.folder / "clock").write_text(self.clock.now.isoformat() + "!")

    def start(self, *modes: str) -> list[Any]:
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"} | {"PYTHONUTF8": "1"}
        flags = 0
        if sys.platform == "win32":                                     # so that Ctrl+Break reaches this worker only
            flags = subprocess.CREATE_NEW_PROCESS_GROUP
        first = len(self.programs)
        for number, mode in enumerate(modes, start=first):
            with open(self.folder / f"said{number}", "w") as said:      # a file: a pipe that nobody reads gets full
                self.programs.append(subprocess.Popen(
                    [sys.executable, "-u", "-c", PROGRAM, self.schema, str(self.folder / f"world{number}"),
                     str(self.folder / "clock"), mode], cwd=HERE, env=env, stdout=said, stderr=subprocess.STDOUT,
                    creationflags=flags))
        _until(lambda: all("[WORKER] started" in self.said(n) for n in range(first, len(self.programs))))
        return self.programs[first:]

    def said(self, number: int) -> str:
        return (self.folder / f"said{number}").read_text(encoding="utf-8")

    def did(self, number: int | None = None) -> list[str]:
        """What one worker did, or all of them."""
        files = sorted(self.folder.glob("world*")) if number is None else [self.folder / f"world{number}"]
        return [line for f in files if f.exists() for line in f.read_text().split()]


def _until(true: Any, seconds: float = 30) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "this did not happen in time"
        time.sleep(0.05)


@pytest.fixture
def world(tmp_path, schema, clock):
    made = World(tmp_path, schema, clock)
    yield made
    for one in made.programs:
        if one.poll() is None:
            one.kill()
        one.wait(timeout=30)


def _due(store: CaseStore) -> int:
    """Cases that are held by a worker, or whose time has come."""
    with store.database.begin() as db:
        return db.scalar(sa.select(sa.func.count()).where(cases.c.status == "open", sa.or_(
            cases.c.claimed_by.is_not(None), cases.c.next_run_at <= store.now()))) or 0


def test_two_workers_and_many_jobs_run_each_action_once(store, world):
    funds, slow = [f"F{n}" for n in range(25)], [f"T{n}" for n in range(15)]
    for name in funds + slow:
        case = make_payment_case(gateway_response="insufficient_funds" if name in funds else "network_timeout")
        case.transaction.transaction_id = name
        _receive(store, case)
    world.start("normal", "normal")
    for _ in range(4):                                                  # three planned waits
        _until(lambda: _due(store) == 0)
        world.move(minutes=5)
    wanted = Counter(f"{name}:{action}" for name in funds for action in (
        "send_recovery_message", "offer_alt_method", "mark_unresolved"))
    for name in slow:
        wanted += Counter({f"{name}:retry_payment": 3, f"{name}:mark_unresolved": 1})
    assert Counter(world.did()) == wanted
    assert world.did(0) and world.did(1)                                # both really worked
    assert {r["status"] for r in _rows(store.database, cases)} == {"unresolved"}
    keys = [s["action_key"] for s in _rows(store.database)]
    assert len(keys) == len(set(keys)) == 135


def test_a_worker_killed_while_a_case_waits_changes_nothing_and_the_case_goes_on_in_time(store, world):
    """Everything is restarted while the case waits: the first worker is killed, and a new one starts."""
    _receive(store, _payment())
    [first] = world.start("normal")
    _until(lambda: _due(store) == 0)
    first.kill()
    first.wait(timeout=30)
    due = _row(store)["next_run_at"]
    world.move(minutes=4, seconds=59)
    world.start("normal")
    time.sleep(0.5)                                                     # it looks for work ten times
    assert world.did() == [] and _row(store)["next_run_at"] == due == START + timedelta(minutes=5)
    world.move(seconds=1)
    _until(lambda: len(world.did()) == 1 and _due(store) == 0)
    assert [s["outcome"] for s in _rows(store.database)] == ["executed", "planned"]


def test_an_action_that_was_running_when_the_worker_was_killed_never_runs_again(store, world):
    _receive(store, _payment(1500, "insufficient_funds"))
    killed, _other = world.start("hang", "hang")
    _until(lambda: len(world.did()) == 1)
    for one in world.programs:                                          # one of the two is in the action
        one.kill()
        one.wait(timeout=30)
    world.start("normal")
    time.sleep(0.5)
    assert _row(store)["status"] == "open"                              # the claim did not run out yet
    world.move(seconds=CLAIM_SECONDS + 1)
    _until(lambda: _row(store)["status"] == "needs_check")
    assert len(world.did()) == 1
    assert _row(store)["close_reason"] == "stopped_during_send_recovery_message_so_check_if_it_ran"


def test_stopping_a_worker_lets_it_finish_its_step_first(store, world):
    _receive(store, _payment(1500, "insufficient_funds"))
    [one] = world.start("slow")
    _until(lambda: len(world.did()) == 1)
    one.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))
    assert one.wait(timeout=30) == 0 and "[WORKER] stopped." in world.said(0)
    assert world.did()[1:] == ["finished"]                              # and the next action did not start
    row = _row(store)
    assert [s["outcome"] for s in _rows(store.database)] == ["executed"]
    assert (row["status"], row["claimed_by"], row["next_run_at"]) == ("open", None, START)


# ---- the migration ------------------------------------------------------------------------------------------------

def test_the_third_migration_keeps_the_saved_cases_and_can_be_undone(database, clock, ran):
    _alembic(database, (command.downgrade, "0002"))
    with database.begin() as db:
        for name, holds in (("T1", False), ("T2", True)):
            db.execute(sa.text(
                "INSERT INTO cases (kind, source, reference, customer_id, amount_paise, status, close_reason,"
                " gateway_response, customer_name, payment_method, claimed_by, claim_ends_at) VALUES ('payment', 's',"
                " :name, 'C1', 100000, 'open', '', 'network_timeout', '', '', CAST(:by AS uuid), CAST(:ends AS"
                " timestamptz))"), {"name": name, "by": "00000000-0000-0000-0000-000000000001" if holds else None,
                                    "ends": START if holds else None})
    _alembic(database, (command.upgrade, "head"))
    waits, held = _rows(database, cases)
    assert waits["next_run_at"] is not None and held["next_run_at"] is None and held["claimed_by"] is not None
    store = CaseStore(database, clock)
    clock.now = datetime.now(timezone.utc) + timedelta(minutes=1)
    _run_all(store)                                                     # both are found, and both plan a retry
    assert [s["outcome"] for s in _rows(database)] == ["planned", "planned"]
    case_runner.receive(store, _payment(0), SOURCE)
    _alembic(database, (command.downgrade, "0002"))
    with database.begin() as db:
        assert db.scalar(sa.text("SELECT count(*) FROM cases")) == 2
        assert db.scalar(sa.select(sa.func.count()).select_from(case_steps)) == 0


def test_the_old_way_still_needs_no_database(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(main, "run_without_database", lambda: seen.append("ran"))
    monkeypatch.setattr(main, "save_to_database", lambda: pytest.fail("not asked for"))
    assert main.main(["--without-database"]) == 0 and seen == ["ran"]


