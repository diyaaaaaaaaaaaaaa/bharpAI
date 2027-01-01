"""
The numbers and the Pacific day of live_budget.py. The worker uses them too (gemini_limit.py), and test_worker.py tests
that it keeps to them.
"""
from datetime import date

import pytest

import live_budget as lb
from live_fakes import utc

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
    (utc(2027, 3, 15, 7, 0, 0), date(2027, 3, 15)),              # summer time starts 2027-03-14: midnight 07:00 UTC
])
def test_the_day_is_counted_in_pacific_time_including_daylight_saving_changes(moment, day):
    assert lb.pacific_day(moment) == day


def test_seconds_until_pacific_midnight():
    assert lb.seconds_until_pacific_midnight(utc(2026, 12, 26, 7, 58, 30)) == pytest.approx(90)
    assert lb.seconds_until_pacific_midnight(utc(2027, 3, 14, 18, 0)) == pytest.approx(13 * 3600)   # a 23-hour day
