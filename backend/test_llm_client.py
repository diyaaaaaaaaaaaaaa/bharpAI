"""
Phase 2, B1: llm_client.py tested with a fake client (no network, no real waiting).

Covers the timeout, the retry delay, a daily-limit error, a failed call and the no-fallback setting.
Anything new is optional, so the existing batch scripts keep their old behaviour by default.
"""
from concurrent.futures import ThreadPoolExecutor

import pytest

import llm_client
from live_fakes import (
    DAILY_LIMIT_ERROR,
    HANG,
    OVERLOADED_503,
    PER_MINUTE_ERROR,
    UNCLASSIFIED_429,
    ScriptedClient,
    reply,
)

PINNED = ("gemini-3.5-flash-lite",)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """No real waiting: every sleep is recorded instead. Calls that hang give up after 0.05 seconds."""
    recorded: list[float] = []
    monkeypatch.setattr(llm_client.time, "sleep", recorded.append)
    monkeypatch.setattr(llm_client, "CALL_TIMEOUT_SECONDS", 0.05)
    # a hung fake call keeps its worker thread busy for a moment: give each test its own workers
    pool = ThreadPoolExecutor(max_workers=4)
    monkeypatch.setattr(llm_client, "_executor", pool)
    yield recorded
    pool.shutdown(wait=True)


def call(client, **kwargs):
    return llm_client.call_with_retry(client, ["hello"], None, **kwargs)  # type: ignore[arg-type]


# ---- the retry delay ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("Please retry in 32.8s", 32.8),
    ("{'retryDelay': '32s'}", 32.0),
    ("retry_delay: 12s", 12.0),
    ("429 RESOURCE_EXHAUSTED quota exceeded", None),
    ("retry later", None),
])
def test_the_retry_delay_is_read_from_the_error_text(text, want):
    assert llm_client._suggested_retry_seconds(Exception(text)) == want


def test_the_suggested_delay_is_waited_then_the_same_model_is_tried_again(sleeps):
    client = ScriptedClient([Exception("503 retry in 5s"), reply("ok")])
    assert call(client, models=PINNED).text == "ok"
    assert sleeps == [5.0] and client.models.models_used == ["gemini-3.5-flash-lite"] * 2


def test_a_suggested_delay_over_40_seconds_is_capped(sleeps):
    call(ScriptedClient([Exception("retry in 90s"), reply("ok")]), models=PINNED)
    assert sleeps == [40]


def test_with_no_suggestion_the_default_backoff_is_8_then_16_seconds(sleeps):
    client = ScriptedClient([OVERLOADED_503, OVERLOADED_503, reply("ok")])
    with pytest.raises(Exception, match="503"):
        call(client, models=PINNED)
    assert sleeps == [8, 16] and client.calls == 2            # two attempts on one model, both failed


# ---- a failed call --------------------------------------------------------------------------------------------

def test_a_failed_call_is_retried_and_a_later_success_is_returned():
    client = ScriptedClient([OVERLOADED_503, reply("fine")])
    assert call(client, models=PINNED).text == "fine"
    assert client.calls == 2


def test_when_every_attempt_fails_the_last_error_is_raised_with_the_exact_call_count():
    client = ScriptedClient([], default=OVERLOADED_503)
    with pytest.raises(Exception, match="503"):
        call(client, models=PINNED)
    assert client.calls == llm_client.MAX_RETRIES_PER_MODEL == 2


def test_attempts_per_model_can_be_set_and_one_attempt_means_no_retry(sleeps):
    client = ScriptedClient([], default=OVERLOADED_503)
    with pytest.raises(Exception, match="503"):
        call(client, models=PINNED, attempts_per_model=1)
    assert client.calls == 1


# ---- the timeout --------------------------------------------------------------------------------------------------

def test_a_call_that_hangs_times_out_and_is_not_retried_on_the_same_model(sleeps):
    client = ScriptedClient([HANG])
    with pytest.raises(TimeoutError, match="did not respond"):
        call(client, models=PINNED)
    assert client.calls == 1 and sleeps == []


def test_a_timeout_moves_on_to_the_next_model_when_there_is_a_chain():
    client = ScriptedClient([HANG, reply("from the second")])
    assert call(client, models=("a", "b")).text == "from the second"
    assert client.models.models_used == ["a", "b"]


# ---- no fallback ---------------------------------------------------------------------------------------------------

def test_the_default_chain_is_unchanged_so_old_scripts_behave_as_before():
    chain = ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest"]
    assert llm_client.MODEL_FALLBACK_CHAIN == chain
    client = ScriptedClient([], default=OVERLOADED_503)
    with pytest.raises(Exception, match="503"):
        call(client)
    assert client.models.models_used == [m for m in chain for _ in range(2)]


def test_a_pinned_model_is_the_only_model_ever_used_whatever_fails():
    client = ScriptedClient([OVERLOADED_503, HANG, OVERLOADED_503, OVERLOADED_503], default=OVERLOADED_503)
    with pytest.raises((Exception, TimeoutError)):
        call(client, models=PINNED)
    assert set(client.models.models_used) == {"gemini-3.5-flash-lite"}


# ---- a daily-limit error ---------------------------------------------------------------------------------------------

def test_by_default_a_daily_limit_error_is_retried_and_falls_back_as_before(sleeps):
    client = ScriptedClient([], default=DAILY_LIMIT_ERROR)
    with pytest.raises(Exception, match="429"):
        call(client)
    assert client.calls == 6                                    # unchanged: 3 models, 2 tries each


def test_a_daily_limit_error_stops_at_once_when_asked_to_with_no_wait_and_no_other_model(sleeps):
    client = ScriptedClient([], default=DAILY_LIMIT_ERROR)
    with pytest.raises(llm_client.DailyLimitReached):
        call(client, stop_on_daily_limit=True)                  # even with the whole chain on offer
    assert client.calls == 1 and sleeps == []


def test_a_per_minute_limit_waits_the_suggested_time_and_carries_on_in_stop_mode(sleeps):
    client = ScriptedClient([PER_MINUTE_ERROR, reply("ok")])
    assert call(client, models=PINNED, stop_on_daily_limit=True).text == "ok"
    assert sleeps == [20.0]


def test_a_429_that_cannot_be_classified_stops_the_run_in_stop_mode(sleeps):
    client = ScriptedClient([], default=UNCLASSIFIED_429)
    with pytest.raises(llm_client.UnclassifiedRateLimit):
        call(client, models=PINNED, stop_on_daily_limit=True)
    assert client.calls == 1 and sleeps == []


def test_other_errors_are_still_retried_in_stop_mode():
    client = ScriptedClient([OVERLOADED_503, reply("ok")])
    assert call(client, models=PINNED, stop_on_daily_limit=True).text == "ok"


def test_the_stop_errors_are_marked_as_never_to_be_retried():
    assert issubclass(llm_client.DailyLimitReached, llm_client.StopCalling)
    assert issubclass(llm_client.UnclassifiedRateLimit, llm_client.StopCalling)


# ---- hooks (how the live tool counts every request) ----------------------------------------------------------------

def test_the_hooks_see_every_attempt_before_it_is_sent_and_its_outcome_after():
    events: list[tuple] = []
    client = ScriptedClient([OVERLOADED_503, HANG, reply("ok")])
    result = call(
        client, models=("a", "b"),
        before_call=lambda model, attempt: events.append(("before", model, attempt)),
        after_call=lambda model, response, error, seconds: events.append(
            ("after", model, "ok" if response is not None else type(error).__name__)),
    )
    assert result.text == "ok"
    assert events == [
        ("before", "a", 0), ("after", "a", "Exception"),
        ("before", "a", 1), ("after", "a", "TimeoutError"),
        ("before", "b", 0), ("after", "b", "ok"),
    ]


def test_a_stop_signal_from_before_call_is_never_retried_or_wrapped(sleeps):
    class Halt(llm_client.StopCalling):
        pass

    def before(model, attempt):
        raise Halt("budget used up")

    client = ScriptedClient([reply("never sent")])
    with pytest.raises(Halt):
        call(client, models=PINNED, before_call=before)
    assert client.calls == 0 and sleeps == []


def test_the_after_hook_runs_before_a_daily_limit_stop_is_raised():
    seen = []
    with pytest.raises(llm_client.DailyLimitReached):
        call(ScriptedClient([DAILY_LIMIT_ERROR]), models=PINNED, stop_on_daily_limit=True,
             after_call=lambda model, response, error, seconds: seen.append(type(error).__name__))
    assert seen == ["Exception"]
