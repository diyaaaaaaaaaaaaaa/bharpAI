"""
Phase 2, B1: every limit of the live test tool, tested with a fake clock (no waiting, no network).

Limits (own limits sit below Google's): 450 a day, 10 a minute, 2,500 in total, 150,000 tokens a minute,
6.5 seconds between calls, nothing sent in the last 2 minutes before Pacific midnight.
"""
import json
from datetime import date

import pytest

import live_budget as lb
from live_fakes import FakeClock, utc

START = utc(2026, 12, 25, 18, 0)         # 10:00 in Pacific time (winter: UTC-8)


def make(tmp_path, clock=None, **kwargs):
    ledger = lb.Ledger(tmp_path / "ledger.jsonl")
    clock = clock or FakeClock(START)
    return lb.Budget(ledger, clock=clock.now, sleep=clock.sleep, **kwargs), ledger, clock


def send(budget, n=1, tokens=100, status="ok"):
    for i in range(n):
        call_id = budget.reserve({"key": f"k{i}", "stage": "t", "model": lb.PINNED_MODEL, "attempt": 0})
        budget.record(call_id, status, tokens=tokens, seconds=1.0)


def preload(path, count, when):
    """Write `count` finished calls to the ledger as if they were sent at `when`."""
    with open(path, "a", encoding="utf-8") as handle:
        for i in range(count):
            handle.write(json.dumps({"event": "sent", "id": 100000 + i, "at": when.isoformat(),
                                     "day": lb.pacific_day(when).isoformat(), "key": f"old{i}"}) + "\n")
            handle.write(json.dumps({"event": "result", "id": 100000 + i, "status": "ok", "tokens": 10}) + "\n")


# ---- the numbers -------------------------------------------------------------------------------------------

def test_the_limits_are_the_agreed_ones():
    assert (lb.MAX_PER_DAY, lb.MAX_PER_MINUTE, lb.MAX_TOTAL) == (450, 10, 2500)
    assert lb.TOKENS_PER_MINUTE_GUARD == 150_000 and lb.MIN_SPACING_SECONDS == 6.5
    assert lb.QUIET_SECONDS_BEFORE_MIDNIGHT == 120
    assert lb.PINNED_MODEL == "gemini-3.5-flash-lite"
    assert lb.MAX_PER_DAY < 500 and lb.MAX_PER_MINUTE < 15       # below the owner's real free-tier limits


# ---- Pacific time ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("moment, day", [
    (utc(2026, 12, 26, 7, 59, 59), date(2026, 12, 25)),          # winter: midnight is 08:00 UTC
    (utc(2026, 12, 26, 8, 0, 0), date(2026, 12, 26)),
    (utc(2027, 3, 15, 6, 59, 59), date(2027, 3, 14)),            # summer time starts 2027-03-14: midnight 07:00 UTC
    (utc(2027, 3, 15, 7, 0, 0), date(2027, 3, 15)),
    (utc(2027, 11, 8, 7, 59, 59), date(2027, 11, 7)),            # summer time ends 2027-11-07
    (utc(2027, 11, 8, 8, 0, 0), date(2027, 11, 8)),
    (utc(2026, 12, 25, 0, 0, 0), date(2026, 12, 24)),            # a UTC date is NOT the Pacific date
])
def test_the_day_is_counted_in_pacific_time_including_daylight_saving_changes(moment, day):
    assert lb.pacific_day(moment) == day


def test_seconds_until_pacific_midnight():
    assert lb.seconds_until_pacific_midnight(utc(2026, 12, 26, 7, 58, 30)) == pytest.approx(90)
    assert lb.seconds_until_pacific_midnight(utc(2027, 3, 14, 18, 0)) == pytest.approx(13 * 3600)   # a 23-hour day


# ---- counting ----------------------------------------------------------------------------------------------------

def test_every_reservation_is_counted_as_sent_whatever_happens_to_the_call(tmp_path):
    budget, ledger, _ = make(tmp_path)
    for status in ("ok", "error", "timeout"):
        send(budget, status=status)
    call_id = budget.reserve({"key": "retry", "attempt": 1})           # a retry is a call too
    budget.record(call_id, "ok", tokens=5, seconds=0.5)
    assert ledger.sent_count() == 4


def test_a_call_is_counted_even_if_the_process_dies_right_after_sending(tmp_path):
    budget, ledger, _ = make(tmp_path)
    call_id = budget.reserve({"key": "dies"})                # no record() call: the process "crashed"
    again = lb.Ledger(tmp_path / "ledger.jsonl")
    assert again.sent_count() == 1 and again.unknown_results() == [call_id]


def test_the_ledger_is_written_to_disk_before_the_call_is_allowed_to_go_ahead(tmp_path):
    budget, _, _ = make(tmp_path)
    budget.reserve({"key": "first"})
    lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["event"] == "sent" and json.loads(lines[-1])["key"] == "first"


def test_a_half_written_last_line_is_ignored_and_counts_nothing(tmp_path):
    budget, _, _ = make(tmp_path)
    send(budget, 2)
    with open(tmp_path / "ledger.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"event": "sent", "id": 99, "at": "2026-12')
    again = lb.Ledger(tmp_path / "ledger.jsonl")
    assert again.sent_count() == 2 and again.ignored_lines == 1


def test_the_snapshot_shows_used_today_left_today_and_left_in_total(tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    preload(ledger_path, 30, utc(2026, 12, 24, 20, 0))                 # yesterday (Pacific)
    budget, _, _ = make(tmp_path)
    send(budget, 4)
    snap = budget.snapshot()
    assert (snap.day, snap.used_today, snap.left_today) == (date(2026, 12, 25), 4, 446)
    assert (snap.used_total, snap.left_total) == (34, 2466)


# ---- 450 a day, 2,500 in total ---------------------------------------------------------------------------------------

def test_the_450th_call_of_a_day_is_allowed_and_the_451st_is_not(tmp_path):
    preload(tmp_path / "ledger.jsonl", 449, START)
    budget, _, _ = make(tmp_path, spacing=0)
    send(budget)                                                         # the 450th
    with pytest.raises(lb.BudgetStop) as stop:
        budget.reserve({"key": "one too many"})
    assert stop.value.reason == "daily_cap"


def test_yesterdays_calls_do_not_count_against_today_but_still_count_in_total(tmp_path):
    preload(tmp_path / "ledger.jsonl", 450, utc(2026, 12, 24, 20, 0))
    budget, _, _ = make(tmp_path, spacing=0)
    send(budget)                                                         # fine: a new Pacific day
    assert budget.snapshot().used_total == 451


def test_the_total_cap_of_2500_stops_even_when_today_is_nearly_empty(tmp_path):
    for day in range(5):
        preload(tmp_path / "ledger.jsonl", 450, utc(2026, 12, 18 + day, 20, 0))
    preload(tmp_path / "ledger.jsonl", 249, utc(2026, 12, 24, 20, 0))   # 2,499 so far
    budget, _, _ = make(tmp_path, spacing=0)
    send(budget)                                                         # the 2,500th
    with pytest.raises(lb.BudgetStop) as stop:
        budget.reserve({"key": "2501"})
    assert stop.value.reason == "total_cap"


def test_the_stage_cap_stops_a_stage_after_exactly_that_many_calls(tmp_path):
    budget, _, _ = make(tmp_path, spacing=0, stage_cap=3)
    send(budget, 3)
    with pytest.raises(lb.BudgetStop) as stop:
        budget.reserve({"key": "4th"})
    assert stop.value.reason == "stage_cap"


# ---- 10 a minute, spacing, tokens ----------------------------------------------------------------------------------

def test_the_11th_call_inside_one_minute_waits_for_the_window_instead_of_going_ahead(tmp_path):
    budget, ledger, clock = make(tmp_path, spacing=0)
    send(budget, 10)
    started = clock.now()
    send(budget)                                                         # the 11th
    assert (clock.now() - started).total_seconds() >= 59
    assert ledger.sent_count() == 11


def test_the_normal_spacing_alone_never_allows_more_than_10_calls_in_any_minute(tmp_path):
    budget, ledger, _ = make(tmp_path)                                    # default 6.5 s spacing
    send(budget, 100)
    times = sorted(ledger.sent_times())
    assert all((times[i + 10] - times[i]).total_seconds() >= 60 for i in range(len(times) - 10))
    assert all((b - a).total_seconds() >= 6.5 for a, b in zip(times, times[1:], strict=False))


def test_the_token_guard_waits_when_the_last_minute_used_too_many_tokens(tmp_path):
    budget, _, clock = make(tmp_path, spacing=0)
    send(budget, 2, tokens=80_000)                                       # 160,000 > the 150,000 guard
    started = clock.now()
    send(budget)
    assert (clock.now() - started).total_seconds() >= 59


# ---- Pacific midnight ----------------------------------------------------------------------------------------------

def test_nothing_is_sent_in_the_last_two_minutes_before_pacific_midnight(tmp_path):
    clock = FakeClock(utc(2026, 12, 26, 7, 58, 30))                      # 90 seconds to go
    budget, _, _ = make(tmp_path, clock=clock)
    with pytest.raises(lb.BudgetStop) as stop:
        budget.reserve({"key": "late"})
    assert stop.value.reason == "quiet_window"
    clock.current = utc(2026, 12, 26, 7, 57, 30)                         # 150 seconds to go: fine
    send(budget)


def test_after_pacific_midnight_the_daily_count_starts_again(tmp_path):
    clock = FakeClock(utc(2026, 12, 26, 7, 50))
    preload(tmp_path / "ledger.jsonl", 450, utc(2026, 12, 26, 7, 0))     # a full day, still "today"
    budget, _, _ = make(tmp_path, clock=clock, spacing=0)
    with pytest.raises(lb.BudgetStop):
        budget.reserve({"key": "full"})
    clock.current = utc(2026, 12, 26, 8, 0, 1)                           # just after midnight
    send(budget)
    assert budget.snapshot().used_today == 1


def test_google_reporting_the_daily_limit_blocks_the_rest_of_that_pacific_day_only(tmp_path):
    budget, ledger, clock = make(tmp_path, spacing=0)
    ledger.mark_daily_limit(lb.pacific_day(clock.now()))
    with pytest.raises(lb.BudgetStop) as stop:
        budget.reserve({"key": "x"})
    assert stop.value.reason == "google_daily_limit"
    clock.current = utc(2026, 12, 26, 9, 0)
    send(budget)                                                         # the next Pacific day is fine


# ---- one run at a time ---------------------------------------------------------------------------------------------

def test_only_one_run_can_hold_the_lock_at_a_time(tmp_path):
    first = lb.RunLock(tmp_path / ".lock")
    first.acquire()
    with pytest.raises(lb.LockHeld):
        lb.RunLock(tmp_path / ".lock").acquire()
    first.release()
    lb.RunLock(tmp_path / ".lock").acquire()


def test_a_budget_stop_is_a_stop_signal_that_is_never_retried():
    import llm_client
    assert issubclass(lb.BudgetStop, llm_client.StopCalling)
