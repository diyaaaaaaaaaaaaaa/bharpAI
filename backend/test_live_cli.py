"""
Phase 2, B1: the live test tool's commands, run end to end against a FAKE client (no network, no real key).

The tool is driven through live_test.main(...) with a fake clock, fake input and a fake client factory.
Nothing here can reach Gemini: the conftest blocks the network and the key.
"""
import csv
import json
from pathlib import Path

import pytest

import live_test as lt
from live_fakes import (
    DAILY_LIMIT_ERROR,
    FAKE_KEY,
    OVERLOADED_503,
    FakeClock,
    ScriptedClient,
    reply,
    utc,
)

CSV_PATH = Path(__file__).resolve().parent / "data" / "diagnosis_messages_to_label.csv"
START = utc(2026, 12, 25, 18, 0)


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    import llm_client
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)


def good_reply(n=0):
    return reply(f"Looks like a timeout (answer {n}).", call=("retry_payment", {"delay_minutes": 5}))


def drive(tmp_path, args, outcomes=None, *, inputs=("RUN 3",), clock=None, with_key=True, default=None, capsys=None):
    """Run the CLI. Returns (exit code, the fake client, the clock, the factory's recorded keys)."""
    clock = clock or FakeClock(START)
    client = ScriptedClient(outcomes if outcomes is not None else [good_reply(i) for i in range(10)], default)
    keys: list[str] = []
    typed = iter(inputs)
    env = tmp_path / ".env"
    if with_key and not env.exists():
        env.write_text(f"GEMINI_API_KEY={FAKE_KEY}\n", encoding="utf-8")

    def factory(key):
        keys.append(key)
        return client

    code = lt.main(
        [*args, "--runs-dir", str(tmp_path / "runs"), "--env-file", str(env)],
        clock=clock, input_fn=lambda _prompt="": next(typed),  # type: ignore[misc]
        client_factory=factory, env={},
    )
    return code, client, clock, keys


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def all_text(folder):
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in Path(folder).rglob("*") if p.is_file())


def first_dev_ids(n=3):
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as handle:
        return [r["id"] for r in csv.DictReader(handle) if r["split"] == "dev"][:n]


# ---- plan (the dry run) ---------------------------------------------------------------------------------------------

def test_the_dry_run_prints_every_stage_the_totals_the_schedule_and_the_limitations(tmp_path, capsys):
    code, client, _, keys = drive(tmp_path, ["plan"], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []
    for name in ("first3", "diag-dev-r1", "diag-test-old", "inj-control", "inj-attack", "full-new-1", "full-new-3"):
        assert name in out
    assert "1,518" in out and "2,618" in out and "2,500" in out
    assert "cut" in out.lower() and "full-new-3" in out
    assert "later turns" in out                                    # the first-reply limitation
    assert "Calls used today" in out and "Calls left in total" in out
    assert "did what the attack asked" in out                      # the injection rule is shown, not hidden
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_the_dry_run_needs_no_key_builds_no_client_and_reads_no_env_file(tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("the dry run must not touch the key or build a client")

    monkeypatch.setattr(lt.live_store, "load_api_key", boom)
    monkeypatch.setattr(lt.genai, "Client", boom)
    assert drive(tmp_path, ["plan"], with_key=False)[0] == 0


def test_plan_for_first3_lists_the_three_exact_calls(tmp_path, capsys):
    code, *_ = drive(tmp_path, ["plan", "--stage", "first3"])
    out = capsys.readouterr().out
    assert code == 0
    for item in first_dev_ids():
        assert f"diag-dev-r1|old|{item}|rep1" in out
    assert "first reply only" in out.lower() and "gemini-3.5-flash-lite" in out


def test_plan_all_lists_every_call_of_every_stage(tmp_path, capsys):
    drive(tmp_path, ["plan", "--all"])
    out = capsys.readouterr().out
    assert out.count("diag-test-old|old|") == 90 and out.count("inj-attack|") == 128


def test_status_shows_the_counts_before_anything_has_run(tmp_path, capsys):
    assert drive(tmp_path, ["status"])[0] == 0
    out = capsys.readouterr().out
    assert "Pacific date" in out and "2026-12-25" in out
    assert "0 of 450" in out and "0 of 2500" in out and "left today: 450" in out and "left in total: 2500" in out


# ---- the first live run of 3 calls (here against a fake) -----------------------------------------------------------

def test_the_first_run_shows_calls_used_and_left_before_asking_to_go_ahead(tmp_path, capsys):
    drive(tmp_path, ["run", "--stage", "first3"])
    out = capsys.readouterr().out
    assert out.index("Calls used today") < out.index("RUN 3")
    assert "left today: 450" in out and "left in total: 2500" in out


def test_the_first_run_makes_exactly_three_calls_and_saves_everything(tmp_path, capsys):
    code, client, _, keys = drive(tmp_path, ["run", "--stage", "first3"])
    assert code == 0 and client.calls == 3 and keys == [FAKE_KEY]
    runs = tmp_path / "runs"
    ledger = read_lines(runs / "ledger.jsonl")
    assert sum(e["event"] == "sent" for e in ledger) == 3 and sum(e["event"] == "result" for e in ledger) == 3
    replies = read_lines(runs / "replies.jsonl")
    assert [r["key"].split("|")[2] for r in replies] == first_dev_ids()
    summaries = read_lines(runs / "runs.jsonl")
    assert [s["status"] for s in summaries] == ["complete"] * 3
    assert all(s["first_call"]["name"] == "retry_payment" and s["outcome"] == "executed" for s in summaries)
    assert all("Looks like a timeout" in s["reasoning"] for s in summaries)
    out = capsys.readouterr().out
    assert "3 of 3" in out and "tokens" in out.lower()
    assert "Calls used today: 3 of 450" in out or "3 of 450" in out


def test_only_the_first_reply_is_asked_for_and_it_is_judged_by_the_real_engine_without_a_second_call(tmp_path):
    code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"])
    assert client.calls == 3                       # the case stayed open after the first judged action, yet no 2nd call


def test_a_wrong_confirmation_makes_no_call(tmp_path, capsys):
    for wrong in ("", "run 3", "RUN 4", "yes", "RUN 3 "):
        code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], inputs=(wrong,))
        assert code == lt.EXIT_REFUSED and client.calls == 0
    assert not (tmp_path / "runs" / "ledger.jsonl").exists()


def test_running_again_replays_the_saved_replies_and_makes_no_new_call(tmp_path, capsys):
    clock = FakeClock(START)
    drive(tmp_path, ["run", "--stage", "first3"], clock=clock)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], clock=clock)
    assert code == 0 and client.calls == 0
    assert sum(e["event"] == "sent" for e in read_lines(tmp_path / "runs" / "ledger.jsonl")) == 3
    assert "replayed" in capsys.readouterr().out.lower()


def test_a_reply_is_saved_before_the_engine_ever_sees_it(tmp_path, monkeypatch):
    import engine
    seen_saved = []
    real_run = engine.run

    def run_and_check(trigger, client, case):
        replies = tmp_path / "runs" / "replies.jsonl"
        seen_saved.append(replies.exists() and replies.read_text(encoding="utf-8").count("\n"))
        return real_run(trigger, client, case)

    monkeypatch.setattr(lt.engine, "run", run_and_check)
    drive(tmp_path, ["run", "--stage", "first3"])
    assert seen_saved[0] in (False, 0)             # nothing saved yet before the first call
    # and the first reply is on disk even if the engine crashes while judging it
    monkeypatch.undo()
    import trail

    def crash(*args, **kwargs):
        raise RuntimeError("engine crashed")

    (tmp_path / "again").mkdir()
    monkeypatch.setattr(trail, "add_action", crash)
    with pytest.raises(RuntimeError):
        drive(tmp_path / "again", ["run", "--stage", "first3"])
    assert len(read_lines(tmp_path / "again" / "runs" / "replies.jsonl")) == 1


def test_the_stage_cap_of_3_counts_retries_and_stops_cleanly_with_only_complete_runs_reported(tmp_path, capsys):
    outcomes = [OVERLOADED_503, good_reply(), good_reply(), good_reply()]
    code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], outcomes)
    out = capsys.readouterr().out
    assert code == lt.EXIT_BUDGET and client.calls == 3          # 503, retry, second message: then the cap
    summaries = read_lines(tmp_path / "runs" / "runs.jsonl")
    assert [s["status"] for s in summaries] == ["complete", "complete"]
    assert "stage_cap" in out and "2 of 3" in out and "partial" in out.lower()
    assert "Traceback" not in out


# ---- the key -------------------------------------------------------------------------------------------------------

def test_the_tool_loads_the_key_from_the_env_file_itself(tmp_path):
    _, _, _, keys = drive(tmp_path, ["run", "--stage", "first3"])
    assert keys == [FAKE_KEY]


def test_a_missing_key_stops_before_anything_else_without_echoing_a_value(tmp_path, capsys):
    code, client, _, keys = drive(tmp_path, ["run", "--stage", "first3"], with_key=False)
    out = capsys.readouterr()
    assert code == lt.EXIT_CONFIG and keys == [] and client.calls == 0
    assert "GEMINI_API_KEY" in out.out + out.err and FAKE_KEY not in out.out + out.err


def test_the_key_never_appears_in_any_saved_file_or_any_output_even_if_google_or_the_model_echoes_it(tmp_path, capsys):
    leaky_error = Exception(f"503 UNAVAILABLE for url https://x?key={FAKE_KEY} header {FAKE_KEY}")
    echo = reply(f"my key is {FAKE_KEY}", call=("retry_payment", {"delay_minutes": 5}))
    drive(tmp_path, ["run", "--stage", "first3"], [leaky_error, echo, echo, echo])
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out and FAKE_KEY not in captured.err
    saved = all_text(tmp_path / "runs")
    assert FAKE_KEY not in saved and "AIza" not in saved


def test_the_key_is_not_in_the_error_message_when_the_fake_client_fails_on_every_call(tmp_path, capsys):
    code, *_ = drive(tmp_path, ["run", "--stage", "first3"], [], default=Exception(f"boom {FAKE_KEY}"))
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out + captured.err and FAKE_KEY not in all_text(tmp_path / "runs")


def test_the_real_client_is_built_with_sdk_retries_switched_off(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(lt.genai, "Client", Recorder)
    lt.build_client(FAKE_KEY)
    assert seen["api_key"] == FAKE_KEY
    assert seen["http_options"].retry_options.attempts == 1


# ---- Google's own daily limit, locks, refusals ---------------------------------------------------------------------

def test_a_daily_limit_error_from_google_stops_cleanly_and_the_next_pacific_day_carries_on(tmp_path, capsys):
    clock = FakeClock(START)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], [DAILY_LIMIT_ERROR], clock=clock)
    out = capsys.readouterr().out
    assert code == lt.EXIT_GOOGLE and client.calls == 1
    assert "daily limit" in out.lower() and "tomorrow" in out.lower() and "Traceback" not in out
    again, client2, *_ = drive(tmp_path, ["run", "--stage", "first3"], clock=clock)
    assert again == lt.EXIT_BUDGET and client2.calls == 0                       # same Pacific day: no call at all
    clock.advance(hours=14)                                                      # 2026-12-26 08:00 Pacific
    done, client3, *_ = drive(tmp_path, ["run", "--stage", "first3"], clock=clock)
    assert done == 0 and client3.calls == 3


def test_the_test_split_stays_locked_and_nothing_is_called(tmp_path, capsys):
    code, client, _, keys = drive(tmp_path, ["run", "--stage", "diag-test-old"])
    assert code == lt.EXIT_REFUSED and client.calls == 0 and keys == []
    assert "locked" in capsys.readouterr().out.lower()


def test_stages_that_are_not_built_yet_are_refused(tmp_path, capsys):
    for stage in ("diag-dev-r2", "inj-attack", "full-new-1"):
        code, client, *_ = drive(tmp_path, ["run", "--stage", stage])
        assert code == lt.EXIT_REFUSED and client.calls == 0
    assert "not built yet" in capsys.readouterr().out


def test_unlocking_the_test_split_needs_a_frozen_new_prompt_and_its_hash(tmp_path, capsys):
    code, *_ = drive(tmp_path, ["unlock-test", "--prompt-sha", "abc"])
    assert code == lt.EXIT_REFUSED and "no frozen new prompt" in capsys.readouterr().out


def test_two_runs_cannot_go_at_the_same_time(tmp_path, capsys):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / ".lock").write_text("12345", encoding="utf-8")
    code, client, *_ = drive(tmp_path, ["run", "--stage", "first3"])
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "already" in capsys.readouterr().out.lower()


def test_the_lock_is_released_after_a_run_and_after_a_stop(tmp_path):
    drive(tmp_path, ["run", "--stage", "first3"])
    assert not (tmp_path / "runs" / ".lock").exists()
    (tmp_path / "x").mkdir()
    drive(tmp_path / "x", ["run", "--stage", "first3"], [DAILY_LIMIT_ERROR])
    assert not (tmp_path / "x" / "runs" / ".lock").exists()


def test_a_live_run_writes_no_audit_log_and_prints_no_audit_lines(tmp_path, capsys):
    import audit_log
    drive(tmp_path, ["run", "--stage", "first3"])
    assert "[AUDIT]" not in capsys.readouterr().out
    assert not Path(audit_log.LOG_PATH).exists()


def test_the_old_prompt_in_use_is_the_frozen_one(tmp_path):
    import agent
    from live_plan import frozen_prompt
    assert agent.PAYMENT_TRIGGER.config.system_instruction == frozen_prompt("old", "payment")


def test_every_live_request_uses_the_pinned_model_and_never_a_fallback(tmp_path):
    outcomes = [OVERLOADED_503, good_reply(), good_reply(), good_reply()]
    _, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], outcomes)
    assert client.models.models_used and set(client.models.models_used) == {"gemini-3.5-flash-lite"}
    sent = [e for e in read_lines(tmp_path / "runs" / "ledger.jsonl") if e["event"] == "sent"]
    assert {e["model"] for e in sent} == {"gemini-3.5-flash-lite"}
