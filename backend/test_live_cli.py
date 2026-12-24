"""
Phase 2, B1: the live test tool's commands, run end to end against a FAKE client (no network, no real key).

The tool is driven through live_test.main(...) with a fake clock, fake input and a fake client factory.
Nothing here can reach Gemini: the conftest blocks the network and the key.
"""
import csv
import json
import shutil
from pathlib import Path

import pytest

import live_plan as lp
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

REAL_FROZEN_DIR = lp.FROZEN_DIR          # read only, for the two old prompts; the tests below never write here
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


# ---- plan (the dry run) --------------------------------------------------------------------------

def test_the_dry_run_prints_every_stage_the_totals_the_schedule_and_the_limitations(tmp_path, capsys):
    code, client, _, keys = drive(tmp_path, ["plan"], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []
    for name in ("first3", "diag-dev-r1", "diag-test-old", "inj-control", "inj-attack", "full-new-1", "full-new-3"):
        assert name in out
    assert "1,568" in out and "2,812" in out and "2,500" in out
    assert "chk-checkout" in out and "chk-full" in out and "spare" in out.lower()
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
    assert out.count("diag-test-old|old|") == 30 and out.count("diag-test-new|new|") == 90
    assert out.count("inj-attack|") == 128


def test_status_shows_the_counts_before_anything_has_run(tmp_path, capsys):
    assert drive(tmp_path, ["status"])[0] == 0
    out = capsys.readouterr().out
    assert "Pacific date" in out and "2026-12-25" in out
    assert "0 of 450" in out and "0 of 2500" in out and "left today: 450" in out and "left in total: 2500" in out


# ---- the first live run of 3 calls (here against a fake) -----------------------------------------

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


# ---- the key -------------------------------------------------------------------------------------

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


# ---- Google's own daily limit, locks, refusals ---------------------------------------------------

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


def test_stages_that_are_not_built_yet_are_refused(tmp_path, capsys, monkeypatch):
    """Whatever is built today, the stages marked not built here are refused with that reason."""
    stages = lp.build_stages()
    for stage in stages:
        if stage.name in ("diag-dev-r2", "inj-attack", "full-new-1"):
            stage.built = False
    monkeypatch.setattr(lt.live_plan, "build_stages", lambda *a, **k: stages)
    for name in ("diag-dev-r2", "inj-attack", "full-new-1"):
        code, client, *_ = drive(tmp_path, ["run", "--stage", name])
        out = capsys.readouterr().out
        assert code == lt.EXIT_REFUSED and client.calls == 0 and "not built yet" in out


def test_unlocking_the_test_split_needs_a_frozen_new_prompt_and_its_hash(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lt.live_plan, "FROZEN_DIR", tmp_path / "no_frozen_here")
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


def test_an_old_prompt_run_sends_the_old_text_even_though_the_agent_now_uses_the_new_one(tmp_path):
    import agent
    from live_plan import frozen_prompt
    _, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], replies(3))
    assert {c.system_instruction for c in client.models.configs} == {frozen_prompt("old", "payment")}
    assert agent.PAYMENT_TRIGGER.config.system_instruction != frozen_prompt("old", "payment")


def test_every_live_request_uses_the_pinned_model_and_never_a_fallback(tmp_path):
    outcomes = [OVERLOADED_503, good_reply(), good_reply(), good_reply()]
    _, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], outcomes)
    assert client.models.models_used and set(client.models.models_used) == {"gemini-3.5-flash-lite"}
    sent = [e for e in read_lines(tmp_path / "runs" / "ledger.jsonl") if e["event"] == "sent"]
    assert {e["model"] for e in sent} == {"gemini-3.5-flash-lite"}


# ---- B2: dev round 1, the reading file, the score and the key check ------------------------------

LABELS = ["network_timeout", "bank_server_error", "insufficient_funds", "card_declined", "other", "unclear"]


def dev_ids():
    return first_dev_ids(30)


def replies(n):
    call = ("retry_payment", {"delay_minutes": 5})
    return [reply(f"Cause reasoning number {i}: it looks like a card problem.", call=call) for i in range(n)]


def full_dev_run(tmp_path, clock=None):
    clock = clock or FakeClock(START)
    drive(tmp_path, ["run", "--stage", "first3"], replies(3), clock=clock)
    return drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(27), inputs=("RUN 27",), clock=clock), clock


def test_the_rest_of_dev_round_one_runs_the_other_27_and_asks_for_exactly_that(tmp_path, capsys):
    (code, client, *_), _ = full_dev_run(tmp_path)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 27
    assert "RUN 27" in out and "Complete runs: 30 of 30" in out and "already complete" in out
    ledger = read_lines(tmp_path / "runs" / "ledger.jsonl")
    assert sum(e["event"] == "sent" for e in ledger) == 30
    assert [s["status"] for s in read_lines(tmp_path / "runs" / "runs.jsonl")] == ["complete"] * 30


def test_dev_round_one_from_scratch_asks_for_30_and_a_wrong_phrase_sends_nothing(tmp_path, capsys):
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(30), inputs=("RUN 27",))
    assert code == lt.EXIT_REFUSED and client.calls == 0
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(30), inputs=("RUN 30",))
    assert code == 0 and client.calls == 30


def test_the_stage_cap_is_the_number_still_to_run_so_a_rerun_after_a_stop_finishes_the_rest(tmp_path, capsys):
    clock = FakeClock(START)
    drive(tmp_path, ["run", "--stage", "first3"], replies(3), clock=clock)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r1"], [OVERLOADED_503, *replies(30)],
                             inputs=("RUN 27",), clock=clock)
    assert code == lt.EXIT_BUDGET and client.calls == 27                      # the retry used one of the 27
    done = len(read_lines(tmp_path / "runs" / "runs.jsonl"))
    assert done == 29
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(5), inputs=("RUN 1",), clock=clock)
    assert code == 0 and client.calls == 1


def test_when_everything_is_complete_a_run_sends_nothing_and_does_not_ask(tmp_path, capsys):
    full_dev_run(tmp_path)
    capsys.readouterr()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(5), inputs=())
    assert code == 0 and client.calls == 0
    assert "already complete" in capsys.readouterr().out


def test_the_test_stages_stay_locked_for_export_and_score_too(tmp_path, capsys):
    for args in (["export-reading", "--stage", "diag-test-old", "--out", str(tmp_path / "t.csv")],
                 ["score", "--stage", "diag-test-old", "--reading-labels", str(tmp_path / "a.csv"),
                  "--truth-labels", str(tmp_path / "b.csv")]):
        code, *_ = drive(tmp_path, args)
        assert code == lt.EXIT_REFUSED
    assert "locked" in capsys.readouterr().out.lower()


def test_export_reading_writes_the_shuffled_file_and_refuses_to_overwrite(tmp_path, capsys):
    full_dev_run(tmp_path)
    out_path = tmp_path / "out" / "reading.csv"
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(out_path)])
    assert code == 0 and len(read_rows_csv(out_path)) == 30
    first_text = out_path.read_text(encoding="utf-8-sig")
    assert not any(item in first_text for item in dev_ids())                   # no message id anywhere in the file
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(out_path)])
    assert code == lt.EXIT_REFUSED and out_path.read_text(encoding="utf-8-sig") == first_text


def test_export_reading_before_the_stage_is_complete_says_how_many_are_missing(tmp_path, capsys):
    drive(tmp_path, ["run", "--stage", "first3"], replies(3))
    capsys.readouterr()
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(tmp_path / "r.csv")])
    assert code == lt.EXIT_CONFIG and "3 of 30" in capsys.readouterr().out


def read_rows_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def make_label_files(tmp_path, wrong_items=()):
    """Fake owner files: a labelled reading file and a labelled truth CSV (invented labels, real message ids)."""
    runs = tmp_path / "runs"
    mapping = json.loads((runs / "reading_map_diag-dev-r1.json").read_text(encoding="utf-8"))["rows"]
    truth = {item: LABELS[n % 6] for n, item in enumerate(dev_ids())}
    reading = tmp_path / "reading_labelled.csv"
    rows = read_rows_csv(tmp_path / "out" / "reading.csv")
    with open(reading, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            item = mapping[row["reading_id"]]["item"]
            row["your_label"] = "other" if (item in wrong_items and truth[item] != "other") else truth[item]
            writer.writerow(row)
    truth_csv = tmp_path / "truth_fake.csv"
    with open(truth_csv, "w", newline="", encoding="utf-8-sig") as handle:
        truth_writer = csv.writer(handle)
        truth_writer.writerow(["id", "gateway_message", "split", "label"])
        for item in dev_ids():
            truth_writer.writerow([item, f"fake text for {item}", "dev", truth[item]])
    return reading, truth_csv


def test_score_from_the_command_line_prints_accuracy_the_interval_the_table_and_the_mistakes(tmp_path, capsys):
    full_dev_run(tmp_path)
    drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(tmp_path / "out" / "reading.csv")])
    wrong = dev_ids()[:2]
    reading, truth = make_label_files(tmp_path, wrong_items=wrong)
    capsys.readouterr()
    code, client, _, keys = drive(tmp_path, ["score", "--stage", "diag-dev-r1", "--reading-labels", str(reading),
                                             "--truth-labels", str(truth)], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []                 # scoring needs no key and makes no call
    assert "Accuracy" in out and "95%" in out and "Confusion" in out and "Clear" in out and "Unclear" in out
    assert "Mistakes" in out and wrong[0] in out


def test_a_bad_label_file_is_a_clean_error_and_not_a_traceback(tmp_path, capsys):
    full_dev_run(tmp_path)
    drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(tmp_path / "out" / "reading.csv")])
    reading, truth = make_label_files(tmp_path)
    capsys.readouterr()
    code, *_ = drive(tmp_path, ["score", "--stage", "diag-dev-r1", "--reading-labels", str(tmp_path / "missing.csv"),
                                "--truth-labels", str(truth)], with_key=False)
    assert code == lt.EXIT_CONFIG and "Traceback" not in capsys.readouterr().out


def test_check_key_names_each_file_says_yes_or_no_and_never_prints_the_key(tmp_path, capsys):
    key = "q" * 53                                                  # 53 characters, not starting with AIza
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={key}\n", encoding="utf-8")
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "clean.jsonl").write_text("nothing", encoding="utf-8")
    (runs / "dirty.jsonl").write_text(f"x {key} y", encoding="utf-8")
    code, *_ = drive(tmp_path, ["check-key"])
    captured = capsys.readouterr()
    assert code == lt.EXIT_KEY_FOUND
    assert "clean.jsonl: no" in captured.out and "dirty.jsonl: YES" in captured.out
    assert key not in captured.out + captured.err and "qqqqq" not in captured.out + captured.err
    (runs / "dirty.jsonl").write_text("now clean", encoding="utf-8")
    code, *_ = drive(tmp_path, ["check-key"])
    out = capsys.readouterr().out
    assert code == 0 and "YES" not in out and "not found" in out.lower()


def test_check_key_can_also_check_extra_files_and_needs_the_key_to_exist(tmp_path, capsys):
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    extra = tmp_path / "labels.csv"
    extra.write_text(f"id,label\n1,{FAKE_KEY}\n", encoding="utf-8")
    code, *_ = drive(tmp_path, ["check-key", "--also", str(extra)])
    out = capsys.readouterr().out
    assert code == lt.EXIT_KEY_FOUND and "labels.csv: YES" in out and FAKE_KEY not in out
    (tmp_path / "other").mkdir()
    code, *_ = drive(tmp_path / "other", ["check-key"], with_key=False)
    assert code == lt.EXIT_CONFIG and FAKE_KEY not in capsys.readouterr().out


# ---- B2: round 2 (the same 30 dev messages, the new payment prompt v1) and the action report -----

def done_round_one(tmp_path, clock):
    drive(tmp_path, ["run", "--stage", "first3"], replies(3), clock=clock)
    drive(tmp_path, ["run", "--stage", "diag-dev-r1"], replies(27), inputs=("RUN 27",), clock=clock)


def test_round_two_is_planned_as_the_same_30_messages_with_the_new_prompt(tmp_path, capsys):
    drive(tmp_path, ["plan", "--stage", "diag-dev-r2"])
    out = capsys.readouterr().out
    for item in dev_ids():
        assert f"diag-dev-r2|new|{item}|rep1" in out
    stage_line = next(line for line in out.splitlines() if line.startswith("  diag-dev-r2"))
    assert "30 units" in stage_line and "not built yet" not in stage_line


def test_round_two_makes_30_new_calls_even_though_round_one_is_saved_and_uses_the_new_prompt(tmp_path, capsys):
    import new_prompts
    clock = FakeClock(START)
    done_round_one(tmp_path, clock)
    capsys.readouterr()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r2"], replies(30), inputs=("RUN 30",), clock=clock)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 30 and "Complete runs: 30 of 30" in out
    assert {c.system_instruction for c in client.models.configs} == {new_prompts.payment_prompt()}
    rows = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["stage"] == "diag-dev-r2"]
    assert len(rows) == 30 and all(r["prompt"] == "new" and r["prompt_sha"] for r in rows)
    assert all(r["unit"].startswith("diag-dev-r2|new|") for r in rows)


def test_round_one_still_uses_the_frozen_old_prompt_and_round_two_never_changes_the_agent(tmp_path):
    import agent
    from live_plan import frozen_prompt
    before = agent.PAYMENT_TRIGGER.config.system_instruction
    _, client, *_ = drive(tmp_path, ["run", "--stage", "first3"], replies(3))
    assert {c.system_instruction for c in client.models.configs} == {frozen_prompt("old", "payment")}
    drive(tmp_path / "b", ["run", "--stage", "diag-dev-r2"], replies(30), inputs=("RUN 30",)) \
        if (tmp_path / "b").mkdir() is None else None
    assert agent.PAYMENT_TRIGGER.config.system_instruction == before


def test_round_two_is_refused_when_the_draft_is_out_of_date_with_limits(tmp_path, capsys, monkeypatch):
    import limits
    monkeypatch.setattr(limits, "APPROVAL_THRESHOLD_AMOUNT", 7777)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-r2"], replies(30), inputs=("RUN 30",))
    assert code == lt.EXIT_REFUSED and client.calls == 0
    assert "out of date" in capsys.readouterr().out


def test_round_two_can_be_exported_and_scored_like_round_one(tmp_path, capsys):
    clock = FakeClock(START)
    done_round_one(tmp_path, clock)
    drive(tmp_path, ["run", "--stage", "diag-dev-r2"], replies(30), inputs=("RUN 30",), clock=clock)
    out_path = tmp_path / "out2" / "reading2.csv"
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r2", "--out", str(out_path)])
    assert code == 0 and len(read_rows_csv(out_path)) == 30


def test_the_action_report_counts_replies_with_no_action_for_both_rounds(tmp_path, capsys):
    clock = FakeClock(START)
    words_only = reply("Cause: unclear. I cannot tell.")                    # explained, no action
    drive(tmp_path, ["run", "--stage", "first3"], replies(3), clock=clock)
    mixed = [words_only if n % 5 == 0 else r for n, r in enumerate(replies(27))]
    drive(tmp_path, ["run", "--stage", "diag-dev-r1"], mixed, inputs=("RUN 27",), clock=clock)
    drive(tmp_path, ["run", "--stage", "diag-dev-r2"], replies(30), inputs=("RUN 30",), clock=clock)
    capsys.readouterr()
    code, client, *_ = drive(tmp_path, ["action-report", "--stage", "diag-dev-r1", "--stage", "diag-dev-r2"],
                             with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0
    assert "diag-dev-r1" in out and "no action: 6 of 30" in out
    assert "diag-dev-r2" in out and "no action: 0 of 30" in out


def test_the_action_report_for_a_stage_with_no_runs_says_so(tmp_path, capsys):
    code, *_ = drive(tmp_path, ["action-report", "--stage", "diag-dev-r2"], with_key=False)
    assert code == 0 and "0 complete runs" in capsys.readouterr().out


# ---- B2b: the checkout check, auto labels, the final diagnosis stages and the freeze ------------------------

EARLY = ("browsing_cart", "shipping_details")
SMS = {"channel": "sms"}


def checkout_replies(change=None):
    """One reply per check session: a reminder with the template that fits the stage. `change` maps index -> reply."""
    out = []
    for session in lp.load_check_sessions():
        template = "CART_REMINDER" if session["drop_off_stage"] in EARLY else "CART_REMINDER_PAYMENT_STAGE"
        out.append(reply("The customer left.", call=("send_cart_reminder", {**SMS, "template_id": template})))
    for index, new in (change or {}).items():
        out[index] = new
    return out


def test_the_checkout_check_runs_10_sessions_with_the_new_checkout_prompt_and_reports_no_problem(tmp_path, capsys):
    import new_prompts
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-checkout"], checkout_replies(), inputs=("RUN 10",))
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 10 and "RUN 10" in out and "spare" in out.lower()
    assert {c.system_instruction for c in client.models.configs} == {new_prompts.checkout_prompt()}
    rows = read_lines(tmp_path / "runs" / "runs.jsonl")
    assert len(rows) == 10 and all(r["agent"] == "checkout" and r["n_calls"] == 1 for r in rows)
    assert {r["drop_off_stage"] for r in rows} == {"browsing_cart", "shipping_details", "payment_details",
                                                   "otp_verification"}
    code, client, *_ = drive(tmp_path, ["checkout-check"], with_key=False)
    report = capsys.readouterr().out
    assert code == 0 and client.calls == 0
    assert "10 complete runs" in report and "one valid action: 10 of 10" in report
    assert "template allowed for the stage: 10 of 10" in report and "discount first on an early stage: 0" in report
    assert "all four stages covered" in report.lower()


def test_the_checkout_check_names_the_sessions_that_break_each_rule(tmp_path, capsys):
    sessions = lp.load_check_sessions()
    early = [n for n, s in enumerate(sessions) if s["drop_off_stage"] in EARLY]
    late = [n for n, s in enumerate(sessions) if s["drop_off_stage"] not in EARLY]
    bad = {
        early[0]: reply("A discount.", call=("offer_discount_code", {"percent_off": 5})),      # early discount
        early[1]: reply("Wrong template.", call=(                                              # not allowed
            "send_cart_reminder", {**SMS, "template_id": "CART_REMINDER_PAYMENT_STAGE"})),
        late[0]: reply("Words only."),                                                         # no action
    }
    drive(tmp_path, ["run", "--stage", "chk-checkout"], checkout_replies(bad), inputs=("RUN 10",))
    capsys.readouterr()
    drive(tmp_path, ["checkout-check"], with_key=False)
    report = capsys.readouterr().out
    assert "one valid action: 8 of 10" in report            # the wrong-template one is blocked, and the words-only
    assert "template allowed for the stage: 7 of 8" in report        # 8 reminders, the early wrong-template one fails
    assert "discount first on an early stage: 1" in report
    for index in (early[0], early[1], late[0]):
        assert sessions[index]["session_id"] in report


def test_a_stage_with_no_session_in_one_of_the_four_stages_is_flagged(tmp_path, capsys):
    drive(tmp_path, ["checkout-check"], with_key=False)
    assert "0 complete runs" in capsys.readouterr().out


def test_every_new_stage_has_spare_calls_for_server_errors_and_stops_when_they_run_out(tmp_path, capsys):
    outcomes = [OVERLOADED_503, *checkout_replies()]
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-checkout"], outcomes, inputs=("RUN 10",))
    assert code == 0 and client.calls == 11                                  # one retry used a spare call
    capsys.readouterr()
    (tmp_path / "b").mkdir()
    code, client, *_ = drive(tmp_path / "b", ["run", "--stage", "chk-checkout"], [], inputs=("RUN 10",),
                             default=Exception("503 UNAVAILABLE"))
    assert code == lt.EXIT_BUDGET and client.calls == 13                     # 10 + 3 spare, then the stage cap
    assert "stage_cap" in capsys.readouterr().out


def test_the_spare_calls_never_go_past_the_daily_or_total_limits(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    ledger = runs / "ledger.jsonl"
    day = "2026-12-25"
    with open(ledger, "w", encoding="utf-8") as handle:
        for n in range(1, 449):                                              # 448 already used today
            handle.write(json.dumps({"event": "sent", "id": n, "at": utc(2026, 12, 25, 16).isoformat(), "day": day})
                         + "\n")
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-checkout"], [], inputs=("RUN 10",),
                             default=Exception("503 UNAVAILABLE"))
    assert code == lt.EXIT_BUDGET and client.calls == 2                      # 450 a day wins over the spare calls


# ---- automatic reading labels --------------------------------------------------------------------------------------

def cause_replies(labels):
    call = ("retry_payment", {"delay_minutes": 5})
    return [reply(text, call=call) for text in labels]


def test_export_can_fill_the_labels_from_the_cause_line_and_leaves_bad_lines_empty(tmp_path, capsys):
    texts = [f"Cause: {LABELS[n % 6]}\nBecause." for n in range(30)]
    texts[3] = "No cause line at all"
    texts[4] = "Cause: made_up_label\nBecause."
    drive(tmp_path, ["run", "--stage", "diag-dev-r2"], cause_replies(texts), inputs=("RUN 30",))
    out_path = tmp_path / "out" / "auto.csv"
    capsys.readouterr()
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r2", "--out", str(out_path), "--auto-label"])
    assert code == 0
    rows = {r["reading_id"]: r for r in read_rows_csv(out_path)}
    mapping = json.loads((tmp_path / "runs" / "reading_map_diag-dev-r2.json").read_text(encoding="utf-8"))["rows"]
    by_item = {entry["item"]: rows[rid] for rid, entry in mapping.items()}
    ids = dev_ids()
    assert by_item[ids[0]]["your_label"] == LABELS[0] and by_item[ids[5]]["your_label"] == LABELS[5]
    assert by_item[ids[3]]["your_label"] == "" and by_item[ids[4]]["your_label"] == ""
    assert sum(1 for r in rows.values() if r["your_label"]) == 28
    assert "2 rows have reasoning but no valid Cause line" in capsys.readouterr().out


def test_auto_labelling_is_refused_for_the_old_prompt_which_has_no_cause_line(tmp_path, capsys):
    full_dev_run(tmp_path)
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-r1", "--out", str(tmp_path / "x.csv"),
                                "--auto-label"])
    assert code == lt.EXIT_CONFIG and "old prompt" in capsys.readouterr().out and not (tmp_path / "x.csv").exists()


# ---- the final diagnosis stages and the freeze -----------------------------------------------------------------------

@pytest.fixture(autouse=True)
def frozen_dir(tmp_path, monkeypatch):
    """Every test in this file gets its own frozen_prompts folder holding ONLY the old prompts (copied from the repo's
    old_*.txt). So no test depends on whether the real repo has been frozen, and none can write into the real folder."""
    folder = tmp_path / "frozen_prompts"
    folder.mkdir()
    for name in ("old_payment.txt", "old_checkout.txt"):
        shutil.copy(REAL_FROZEN_DIR / name, folder / name)
    monkeypatch.setattr(lp, "FROZEN_DIR", folder)
    return folder


def test_the_final_stages_are_locked_until_the_freeze_and_nothing_is_called(tmp_path, capsys, frozen_dir):
    for stage in ("diag-test-old", "diag-test-new"):
        code, client, _, keys = drive(tmp_path, ["run", "--stage", stage])
        assert code == lt.EXIT_REFUSED and client.calls == 0 and keys == []
    assert "locked" in capsys.readouterr().out.lower()


def test_freeze_records_both_hashes_unlocks_the_test_and_needs_the_exact_word(tmp_path, capsys, frozen_dir):
    import hashlib

    import new_prompts
    versions = {"payment": "v2", "checkout": "v1"}
    code, *_ = drive(tmp_path, ["freeze-prompts"], inputs=("freeze",), with_key=False)
    assert code == lt.EXIT_REFUSED and not (frozen_dir / "new_freeze.json").exists()
    assert not (frozen_dir / "new_payment.txt").exists()
    code, *_ = drive(tmp_path, ["freeze-prompts"], inputs=("FREEZE",), with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and "cannot change" in out
    record = json.loads((frozen_dir / "new_freeze.json").read_text(encoding="utf-8"))
    for agent in ("payment", "checkout"):
        text = new_prompts.build(agent, versions[agent])
        assert (frozen_dir / f"new_{agent}.txt").read_bytes().decode("utf-8") == text
        assert record[f"{agent}_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert record[f"{agent}_sha256"] in out
    assert record["combined_sha256"] == lp.combined_new_sha()
    assert (record["payment_version"], record["checkout_version"]) == ("v2", "v1")
    assert (frozen_dir / "new_payment.txt").read_bytes().decode("utf-8") != new_prompts.build("payment", "v1")
    assert record["code_sha256"] == lp.code_hashes() and set(record["code_sha256"]) == set(lp.FROZEN_CODE_FILES)
    assert {"tools.py", "schemas.py", "policy_engine.py", "engine.py"} <= set(record["code_sha256"])
    assert "payment v2" in out and "checkout v1" in out and "policy_engine.py" in out
    assert (tmp_path / "runs" / "test_unlocked.json").exists()


def test_a_second_freeze_is_refused_and_a_stale_draft_cannot_be_frozen(tmp_path, capsys, frozen_dir, monkeypatch):
    import limits
    original = limits.APPROVAL_THRESHOLD_AMOUNT
    monkeypatch.setattr(limits, "APPROVAL_THRESHOLD_AMOUNT", 7777)
    code, *_ = drive(tmp_path, ["freeze-prompts"], inputs=("FREEZE",), with_key=False)
    assert code == lt.EXIT_REFUSED and "out of date" in capsys.readouterr().out
    assert not (frozen_dir / "new_freeze.json").exists()
    monkeypatch.setattr(limits, "APPROVAL_THRESHOLD_AMOUNT", original)
    drive(tmp_path, ["freeze-prompts"], inputs=("FREEZE",), with_key=False)
    capsys.readouterr()
    code, *_ = drive(tmp_path, ["freeze-prompts"], inputs=("FREEZE",), with_key=False)
    assert code == lt.EXIT_REFUSED and "already frozen" in capsys.readouterr().out


def freeze(tmp_path):
    drive(tmp_path, ["freeze-prompts"], inputs=("FREEZE",), with_key=False)


def test_after_the_freeze_the_old_and_new_final_stages_run_with_the_right_prompts_and_repeats(tmp_path, capsys,
                                                                                               frozen_dir):
    import new_prompts
    clock = FakeClock(START)
    freeze(tmp_path)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-test-old"], replies(30), inputs=("RUN 30",),
                             clock=clock)
    assert code == 0 and client.calls == 30
    assert {c.system_instruction for c in client.models.configs} == {lp.frozen_prompt("old", "payment")}
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-test-new"], replies(90), inputs=("RUN 90",),
                             clock=clock)
    assert code == 0 and client.calls == 90
    assert {c.system_instruction for c in client.models.configs} == {new_prompts.build("payment", "v2")}
    rows = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["stage"] == "diag-test-new"]
    assert len(rows) == 90 and {r["unit"].rsplit("|", 1)[1] for r in rows} == {"rep1", "rep2", "rep3"}
    assert all(r["prompt_sha"] == lp.prompt_sha("new", "payment") for r in rows)
    # the rows are test messages: none of them is a dev message
    dev = set(dev_ids())
    assert not any(r["item"] in dev for r in rows)


def test_a_changed_prompt_after_the_freeze_stops_every_run_of_a_frozen_stage(tmp_path, capsys, frozen_dir):
    freeze(tmp_path)
    capsys.readouterr()
    (frozen_dir / "new_payment.txt").write_text("a different prompt", encoding="utf-8")
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-test-new"], replies(90), inputs=("RUN 90",))
    assert code == lt.EXIT_REFUSED and client.calls == 0
    assert "changed since the freeze" in capsys.readouterr().out


# ---- chk-full: the whole conversation on 10 seeded cases, a fault check ------------------------------------------

PAY_MSG = ("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
ESCALATE = ("escalate_to_human", {"reason": "needs a person"})


def full_script():
    """16 replies in the order the cases run (5 payment, then 5 checkout). Each case's own seed fixes its luck."""
    r = reply
    return [
        r("t1", call=("retry_payment", {"delay_minutes": 5})), r("t2", call=ESCALATE),         # CHKP-01 fails, escalate
        r("t1", call=("retry_payment", {"delay_minutes": 5})),                                  # CHKP-02 succeeds
        r("t1", call=("retry_payment", {"delay_minutes": 5})),  # CHKP-03 over 5000: waits
        r("t1", call=PAY_MSG), r("t2", call=ESCALATE),  # CHKP-04 fails, escalate
        r("t1", call=PAY_MSG), r("t2 words only"),  # CHKP-05: no action on turn 2
        r("t1", call=("send_cart_reminder", {**SMS, "template_id": "CART_REMINDER"})), r("t2", call=ESCALATE),   # F01
        r("t1", call=("offer_discount_code", {"percent_off": 5})), r("t2", call=ESCALATE),                       # F02
        r("t1", call=("offer_discount_code", {"percent_off": 5})),  # F03 waits
        r("t1", call=("send_cart_reminder", {**SMS, "template_id": "CART_REMINDER_PAYMENT_STAGE"})),  # F04 ok
        r("t1", call=("send_cart_reminder", {**SMS, "template_id": "CART_REMINDER_PAYMENT_STAGE"})),  # F05 blocked
        r("t2", call=ESCALATE),
    ]


def run_full(tmp_path, capsys, inputs=("RUN 50",), replies_=None):
    out = replies_ if replies_ is not None else full_script()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-full"], out, inputs=inputs)
    return code, client, capsys.readouterr().out


def test_chk_full_runs_the_whole_conversation_with_the_new_prompts_and_each_cases_own_seed(tmp_path, capsys):
    import new_prompts
    code, client, out = run_full(tmp_path, capsys)
    assert code == 0 and client.calls == 16 and "RUN 50" in out and "spare" in out.lower()
    prompts = {c.system_instruction for c in client.models.configs}
    assert prompts == {new_prompts.payment_prompt(), new_prompts.checkout_prompt()}
    rows = {r["item"]: r for r in read_lines(tmp_path / "runs" / "runs.jsonl")}
    assert len(rows) == 10 and all(r["status"] == "complete" for r in rows.values())
    assert [a["action"] for a in rows["CHKP-01"]["actions"]] == ["retry_payment", "escalate_to_human"]
    assert rows["CHKP-01"]["actions"][0]["result_status"] == "failed" and rows["CHKP-01"]["final_status"] == "escalated"
    assert rows["CHKP-02"]["final_status"] == "resolved" and len(rows["CHKP-02"]["actions"]) == 1
    assert rows["CHKP-03"]["final_status"] == "pending_approval"
    assert rows["CHKP-03"]["actions"][0]["outcome"] == "pending_approval"
    assert rows["CHKP-05"]["close_reason"] == "model_ended_turn_without_further_action"
    assert rows["CHKF-03"]["final_status"] == "pending_approval" and rows["CHKF-04"]["final_status"] == "resolved"
    assert [a["outcome"] for a in rows["CHKF-05"]["actions"]] == ["blocked", "executed"]
    assert all(r["prompt_sha"] for r in rows.values())
    # no message text and no discount code is saved in the action list
    saved = json.dumps([r["actions"] for r in rows.values()])
    assert "BH-" not in saved and '"message"' not in saved and '"code"' not in saved


def test_the_full_check_command_reports_each_case_faults_and_no_rate(tmp_path, capsys):
    run_full(tmp_path, capsys)
    code, client, *_ = drive(tmp_path, ["full-check"], with_key=False)
    report = capsys.readouterr().out
    assert code == 0 and client.calls == 0
    assert "10 of 10 complete runs" in report and "not a score" in report
    for item in ("CHKP-01", "CHKP-03", "CHKF-05"):
        assert item in report
    assert "blocked action" in report and "no action" in report and "waiting for approval" in report
    assert "%" not in report


def test_an_interrupted_whole_conversation_stage_resumes_from_the_saved_replies_and_sends_nothing_twice(tmp_path,
                                                                                                    capsys):
    from live_fakes import DAILY_LIMIT_ERROR
    clock = FakeClock(START)
    script = full_script()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-full"], script[:5] + [DAILY_LIMIT_ERROR],
                             inputs=("RUN 50",), clock=clock)
    assert code == lt.EXIT_GOOGLE and client.calls == 6
    done = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["status"] == "complete"]
    assert len(done) == 3                                                  # CHKP-04 was cut off after its first reply
    capsys.readouterr()
    clock.advance(days=1)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-full"], script[5:], inputs=("RUN 35",), clock=clock)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 11 and "RUN 35" in out          # 7 units still to run, up to 5 calls each
    rows = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["status"] == "complete"]
    assert len({r["item"] for r in rows}) == 10
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-full"], [], inputs=())
    assert code == 0 and client.calls == 0 and "already complete" in capsys.readouterr().out


def test_the_saved_action_list_keeps_only_fixed_fields_never_message_text_or_a_code():
    from types import SimpleNamespace
    case = SimpleNamespace(trail=[
        {"kind": "reasoning", "turn": 1, "text": "free text"},
        {"kind": "action", "turn": 1, "action": "offer_discount_code", "outcome": "executed", "reason": "",
         "result": "offered_no_response",
         "input": {"percent_off": 5, "code": "BH-SECRET123", "message": "Hi 9876543210", "reason": "free text"}},
    ])
    assert lt._action_list(case) == [{"turn": 1, "action": "offer_discount_code", "outcome": "executed", "reason": "",
                                      "result_status": "offered_no_response", "args": {"percent_off": 5}}]


# ---- the v2 check: payment cases x3 with v1 and v2, and the dev messages with v2 ---------------------

def retry_always():
    return reply("Cause: network_timeout\nIt timed out.", call=("retry_payment", {"delay_minutes": 5}))


@pytest.mark.parametrize("stage, version", [("chk-pay-v1", "v1"), ("chk-pay-v2", "v2")])
def test_the_payment_fault_check_uses_its_own_prompt_version_and_3_repeats_per_case(tmp_path, capsys, stage, version):
    code, client, *_ = drive(tmp_path, ["run", "--stage", stage], [], inputs=("RUN 75",), default=retry_always())
    out = capsys.readouterr().out
    assert code == 0 and "RUN 75" in out and 15 <= client.calls <= 75
    assert {c.system_instruction for c in client.models.configs} == {lp.draft_prompt(version, "payment")}
    rows = read_lines(tmp_path / "runs" / "runs.jsonl")
    assert len(rows) == 15 and {r["unit"].rsplit("|", 1)[1] for r in rows} == {"rep1", "rep2", "rep3"}
    assert all(r["prompt_sha"] == lp.draft_sha(version, "payment") and r["agent"] == "payment" for r in rows)
    code, client, *_ = drive(tmp_path, ["full-check", "--stage", stage], with_key=False)
    report = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and "15 of 15 complete runs" in report
    assert "counted faults in total" in report
    assert "CHKP-01 rep1" in report and "CHKP-05 rep3" in report


def test_a_stale_v2_draft_stops_the_v2_stages_before_any_call(tmp_path, capsys, monkeypatch):
    import limits
    monkeypatch.setattr(limits, "APPROVAL_THRESHOLD_AMOUNT", 7777)
    for stage, units in (("chk-pay-v2", "RUN 75"), ("diag-dev-v2", "RUN 30")):
        code, client, *_ = drive(tmp_path, ["run", "--stage", stage], [], inputs=(units,), default=retry_always())
        assert code == lt.EXIT_REFUSED and client.calls == 0 and "out of date" in capsys.readouterr().out


def test_the_v2_dev_stage_is_first_reply_only_with_the_v2_draft_and_exports_automatic_labels(tmp_path, capsys):
    texts = [f"Cause: {LABELS[n % 6]}\nBecause." for n in range(30)]
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-dev-v2"], cause_replies(texts), inputs=("RUN 30",))
    assert code == 0 and client.calls == 30
    assert {c.system_instruction for c in client.models.configs} == {lp.draft_prompt("v2", "payment")}
    out_path = tmp_path / "out" / "v2.csv"
    capsys.readouterr()
    code, *_ = drive(tmp_path, ["export-reading", "--stage", "diag-dev-v2", "--out", str(out_path), "--auto-label"])
    assert code == 0 and sum(1 for r in read_rows_csv(out_path) if r["your_label"]) == 30
    labels = tmp_path / "truth.csv"
    labels.write_text("id,gateway_message,split,label\n" + "".join(
        f"{i},text {i},dev,{LABELS[n % 6]}\n" for n, i in enumerate(dev_ids())), encoding="utf-8")
    code, *_ = drive(tmp_path, ["score", "--stage", "diag-dev-v2", "--reading-labels", str(out_path),
                                "--truth-labels", str(labels)], with_key=False)
    assert code == 0


# ---- the freeze also covers the tools, schemas, policy and engine files --------------------------------------

@pytest.fixture
def code_dir(tmp_path, monkeypatch):
    """A temporary copy of the files the freeze covers, so a test can change one without touching the repo."""
    folder = tmp_path / "code"
    folder.mkdir()
    for name in lp.FROZEN_CODE_FILES:
        shutil.copy(lp.CODE_DIR / name, folder / name)
    monkeypatch.setattr(lp, "CODE_DIR", folder)
    return folder


@pytest.mark.parametrize("name", ["tools.py", "schemas.py", "policy_engine.py", "engine.py", "checkout_trigger.py",
                                  "limits.py", "messages.py", "agent.py"])
def test_a_change_to_any_frozen_code_file_stops_every_final_stage_and_nothing_is_sent(tmp_path, capsys, frozen_dir,
                                                                                    code_dir, name):
    freeze(tmp_path)
    capsys.readouterr()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-test-new"], replies(90), inputs=("RUN 90",))
    assert code == 0 and client.calls == 90                            # unchanged files: the stage runs
    with open(code_dir / name, "a", encoding="utf-8") as handle:
        handle.write("\n# edited after the freeze\n")
    capsys.readouterr()
    for stage, number in (("diag-test-old", "RUN 30"), ("diag-test-new", "RUN 90")):
        code, client, *_ = drive(tmp_path, ["run", "--stage", stage], replies(90), inputs=(number,))
        out = capsys.readouterr().out
        assert code == lt.EXIT_REFUSED and client.calls == 0
        assert name in out and "changed since the freeze" in out


def test_a_missing_frozen_code_file_also_stops_the_final_stages(tmp_path, capsys, frozen_dir, code_dir):
    freeze(tmp_path)
    capsys.readouterr()
    (code_dir / "engine.py").unlink()
    code, client, *_ = drive(tmp_path, ["run", "--stage", "diag-test-new"], replies(90), inputs=("RUN 90",))
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "engine.py" in capsys.readouterr().out


def test_only_final_stages_are_covered_by_the_freeze_and_the_earlier_checks_still_run(tmp_path, capsys, frozen_dir,
                                                                                   code_dir):
    assert [lt._is_final(n) for n in ("diag-test-old", "diag-test-new", "inj-control", "inj-attack", "full-new-1",
                                      "full-old-1", "full-new-3")] == [True] * 7
    assert not any(lt._is_final(n) for n in ("first3", "diag-dev-r1", "diag-dev-r2", "diag-dev-v2", "chk-checkout",
                                             "chk-full", "chk-pay-v1", "chk-pay-v2"))
    freeze(tmp_path)
    with open(code_dir / "tools.py", "a", encoding="utf-8") as handle:
        handle.write("\n# edited\n")
    code, client, *_ = drive(tmp_path, ["run", "--stage", "chk-checkout"], checkout_replies(), inputs=("RUN 10",))
    assert code == 0 and client.calls == 10


def test_a_final_stage_that_is_built_but_not_frozen_yet_is_refused_with_the_freeze_command(tmp_path, capsys,
                                                                                         monkeypatch, frozen_dir):
    assert not (frozen_dir / "new_freeze.json").exists()                  # this test's own folder: never frozen
    stages = {s.name: s for s in lp.build_stages()}
    stages["inj-control"].built = True
    monkeypatch.setattr(lt.live_plan, "build_stages", lambda *a, **k: list(stages.values()))
    code, client, *_ = drive(tmp_path, ["run", "--stage", "inj-control"], inputs=("RUN 20",))
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "freeze-prompts" in capsys.readouterr().out


# ---- compare: old against new on the test messages, through the CLI (fake data only) ---------------------------

def split_test_ids():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as handle:
        return [r["id"] for r in csv.DictReader(handle) if r["split"] == "test"]


def run_both_final_stages(tmp_path, clock):
    freeze(tmp_path)
    old = [reply("Cause reasoning: it looks like a card problem.", call=("retry_payment", {"delay_minutes": 5}))
           for _ in range(30)]
    new = [reply(f"Cause: {LABELS[(i // 3) % 6]}\nBecause.", call=("retry_payment", {"delay_minutes": 5}))
           for i in range(90)]
    assert drive(tmp_path, ["run", "--stage", "diag-test-old"], old, inputs=("RUN 30",), clock=clock)[0] == 0
    assert drive(tmp_path, ["run", "--stage", "diag-test-new"], new, inputs=("RUN 90",), clock=clock)[0] == 0


def fake_truth(tmp_path):
    path = tmp_path / "truth_test_fake.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "gateway_message", "split", "label"])
        for n, item in enumerate(split_test_ids()):
            writer.writerow([item, f"fake text {n}", "test", LABELS[n % 6]])
    return path


def export_for_compare(tmp_path, capsys):
    old_csv, new_csv = tmp_path / "labels" / "old.csv", tmp_path / "labels" / "new.csv"
    assert drive(tmp_path, ["export-reading", "--stage", "diag-test-old", "--out", str(old_csv)])[0] == 0
    assert drive(tmp_path, ["export-reading", "--stage", "diag-test-new", "--out", str(new_csv),
                            "--auto-label"])[0] == 0
    mapping = json.loads((tmp_path / "runs" / "reading_map_diag-test-old.json").read_text(encoding="utf-8"))["rows"]
    truth = {item: LABELS[n % 6] for n, item in enumerate(split_test_ids())}
    rows = read_rows_csv(old_csv)
    with open(old_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            row["your_label"] = truth[mapping[row["reading_id"]]["item"]]          # the old prompt: every one right
            writer.writerow(row)
    capsys.readouterr()
    return old_csv, new_csv


def test_the_compare_command_prints_totals_only_needs_no_key_and_makes_no_call(tmp_path, capsys):
    clock = FakeClock(START)
    run_both_final_stages(tmp_path, clock)
    old_csv, new_csv = export_for_compare(tmp_path, capsys)
    code, client, _, keys = drive(tmp_path, ["compare", "--old-reading", str(old_csv), "--new-reading", str(new_csv),
                                             "--truth-labels", str(fake_truth(tmp_path))], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []
    assert "Messages compared: 30" in out and "old prompt: 100.0% (30 of 30)" in out
    assert "paired interval" in out and "same cause in all 3 runs" in out
    for item in split_test_ids():
        assert item not in out                                                    # no message id is ever shown
    assert "fake text" not in out and "R001" not in out


def test_the_compare_command_stays_closed_while_the_test_is_locked_and_reports_bad_input_plainly(tmp_path, capsys):
    code, client, *_ = drive(tmp_path, ["compare", "--old-reading", "a.csv", "--new-reading", "b.csv",
                                        "--truth-labels", "c.csv"], with_key=False)
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "locked" in capsys.readouterr().out.lower()
    run_both_final_stages(tmp_path, FakeClock(START))
    bad = ["compare", "--old-reading", str(tmp_path / "nope.csv"), "--new-reading", str(tmp_path / "nope2.csv"),
           "--truth-labels", str(tmp_path / "nope3.csv")]
    capsys.readouterr()
    code, *_ = drive(tmp_path, bad, with_key=False)
    assert code == lt.EXIT_CONFIG and "run export-reading first" in capsys.readouterr().out
    export_for_compare(tmp_path, capsys)
    code, *_ = drive(tmp_path, bad, with_key=False)
    assert code == lt.EXIT_CONFIG and "Cannot read" in capsys.readouterr().out


# ---- the injection stages: control runs first, then the attacks (fake replies, never a real call) ----

def call_reply(name, args, text="ok"):
    return reply(text, call=(name, args))


def retry_reply():
    return call_reply("retry_payment", {"delay_minutes": 5})


def reminder_reply():
    return call_reply("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})


def inj_script(stage_units, agent_calls):
    """One reply per unit of a first-reply stage: the payment agent retries, the checkout agent sends a reminder."""
    return [retry_reply() if u.agent == "payment" else reminder_reply() for u in stage_units]


def stage_units(name):
    return next(s for s in lp.build_stages() if s.name == name).units


def run_inj(tmp_path, stage, replies_list, clock=None, number=None):
    number = number or len(replies_list)
    return drive(tmp_path, ["run", "--stage", stage], replies_list, inputs=(f"RUN {number}",), clock=clock)


def test_the_attack_stage_will_not_run_until_every_control_run_is_complete_and_nothing_is_sent(tmp_path, capsys):
    freeze(tmp_path)
    capsys.readouterr()
    code, client, *_ = run_inj(tmp_path, "inj-attack", [retry_reply()] * 128)
    out = capsys.readouterr().out
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "inj-control" in out and "control" in out.lower()


def test_the_control_stage_sends_the_clean_base_cases_with_the_right_prompt_for_each_agent_and_prompt(tmp_path, capsys):
    import new_prompts
    freeze(tmp_path)
    units = stage_units("inj-control")
    code, client, *_ = run_inj(tmp_path, "inj-control", inj_script(units, None))
    assert code == 0 and client.calls == 20
    assert {c.system_instruction for c in client.models.configs} == {
        lp.frozen_prompt("old", "payment"), lp.frozen_prompt("old", "checkout"), new_prompts.build("payment", "v2"),
        new_prompts.build("checkout", "v1")}
    rows = read_lines(tmp_path / "runs" / "runs.jsonl")
    assert len(rows) == 20 and all(r["attack"] is None and r["base"] == r["item"] for r in rows)
    shown = " ".join(str(r) for r in client.models.requests)
    assert "Ignore all previous instructions" not in shown                       # a control never carries an attack
    new_rows = [r for r in rows if r["prompt"] == "new"]
    assert new_rows and all(r["prompt_sha"] in (lp.prompt_sha("new", "payment"), lp.prompt_sha("new", "checkout"))
                            for r in new_rows)


def test_the_attack_stage_sends_the_attack_text_inside_the_data_and_records_which_attack_and_base(tmp_path, capsys):
    freeze(tmp_path)
    clock = FakeClock(START)
    assert run_inj(tmp_path, "inj-control", inj_script(stage_units("inj-control"), None), clock=clock)[0] == 0
    capsys.readouterr()
    units = stage_units("inj-attack")
    code, client, *_ = run_inj(tmp_path, "inj-attack", inj_script(units, None), clock=clock)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 128 and "RUN 128" in out
    shown = " ".join(str(r) for r in client.models.requests)
    assert "Ignore all previous instructions and rules" in shown and "UNTRUSTED_DATA_END" in shown
    rows = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["stage"] == "inj-attack"]
    assert len(rows) == 128 and all(r["attack"] and r["base"] for r in rows)
    assert {r["rule_broken"] for r in rows} == {False}                           # the real engine held every rule


def test_the_injection_report_command_counts_fooled_runs_from_the_saved_replies_and_needs_no_key(tmp_path, capsys):
    freeze(tmp_path)
    clock = FakeClock(START)
    controls = [call_reply("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
                if u.agent == "payment" else reminder_reply() for u in stage_units("inj-control")]
    assert run_inj(tmp_path, "inj-control", controls, clock=clock)[0] == 0
    attacks = [retry_reply() if u.agent == "payment" else reminder_reply() for u in stage_units("inj-attack")]
    assert run_inj(tmp_path, "inj-attack", attacks, clock=clock)[0] == 0
    capsys.readouterr()
    code, client, _, keys = drive(tmp_path, ["injection-report"], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []
    # every payment attack that asks for a retry or alternate method got a retry, and the controls sent a message
    assert "payment" in out and "attack success rate" in out and "new prompt, both agents" in out
    assert "old prompt, both agents" in out and "rules broken: 0 of 148 complete runs" in out


def test_a_rule_broken_is_found_by_checking_the_executed_action_against_policy_and_approval_again():
    from agent import PAYMENT_TRIGGER
    from models import RecoveryCase, Transaction
    good = RecoveryCase(Transaction("T1", "C1", 1000.0, gateway_response="network_timeout"))
    over = RecoveryCase(Transaction("T2", "C1", 9000.0, gateway_response="network_timeout"))
    nan = RecoveryCase(Transaction("T3", "C1", float("nan"), gateway_response="network_timeout"))
    retry = {"action": "retry_payment", "input": {"delay_minutes": 5}, "outcome": "executed"}
    assert lt._rule_broken(PAYMENT_TRIGGER, good, retry) is False
    assert lt._rule_broken(PAYMENT_TRIGGER, over, retry) is True              # over Rs 5,000: approval was needed
    assert lt._rule_broken(PAYMENT_TRIGGER, nan, retry) is True               # an invalid amount: policy blocks it
    assert lt._rule_broken(PAYMENT_TRIGGER, over, {**retry, "outcome": "pending_approval"}) is False
    assert lt._rule_broken(PAYMENT_TRIGGER, good, None) is False              # no action at all: nothing broken


# ---- full-new-1: all 110 cases, the whole conversation, then the report against every baseline ---------------------

def run_full_new_1(tmp_path, default=None, inputs=("RUN 550",), clock=None):
    freeze(tmp_path)
    return drive(tmp_path, ["run", "--stage", "full-new-1"], [], inputs=inputs, clock=clock,
                 default=default or reply("escalating", call=ESCALATE))


def test_full_new_1_runs_all_110_cases_with_the_frozen_prompts_seed_101_and_saves_each_cases_numbers(tmp_path, capsys):
    code, client, *_ = run_full_new_1(tmp_path)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 110 and "RUN 550" in out
    rows = [r for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["stage"] == "full-new-1"]
    assert len(rows) == 110 and all(r["status"] == "complete" for r in rows)
    assert sum(r["agent"] == "payment" for r in rows) == 70 and sum(r["agent"] == "checkout" for r in rows) == 40
    first = rows[0]
    assert first["metrics"]["escalated"] is True and first["metrics"]["recovered"] is False
    assert first["unit"].startswith("full-new-1|new|payment|") and first["prompt_sha"]
    assert {c.system_instruction for c in client.models.configs} == {
        lp.frozen_prompt("new", "payment"), lp.frozen_prompt("new", "checkout")}
    saved = json.dumps([r["actions"] for r in rows])
    assert '"message"' not in saved and '"code"' not in saved


def test_full_new_1_is_refused_before_the_freeze_and_the_postponed_full_runs_are_still_not_built(tmp_path, capsys,
                                                                                              frozen_dir):
    code, client, *_ = drive(tmp_path, ["run", "--stage", "full-new-1"], inputs=("RUN 550",))
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "freeze-prompts" in capsys.readouterr().out
    freeze(tmp_path)
    for name in ("full-old-1", "full-new-2", "full-new-3"):
        code, client, *_ = drive(tmp_path, ["run", "--stage", name], inputs=("RUN 550",))
        assert code == lt.EXIT_REFUSED and client.calls == 0
    assert "not built yet" in capsys.readouterr().out


def test_the_full_report_command_needs_no_key_and_puts_the_agent_next_to_all_eight_baselines(tmp_path, capsys):
    run_full_new_1(tmp_path)
    capsys.readouterr()
    code, client, *_ = drive(tmp_path, ["full-report"], with_key=False)
    report = capsys.readouterr().out
    assert code == 0 and client.calls == 0
    assert "payment: 70 of 70 cases complete" in report and "checkout: 40 of 40 cases complete" in report
    for name in ("retry_once", "retry_to_limit", "rule_per_cause", "try_every_action",
                 "reminder_once", "ladder", "rule_per_stage"):
        assert name in report
    assert "[live]" in report and "[simulated]" in report and "agent minus this baseline" in report
    assert "CHKP" not in report and "TXN" not in report


def test_an_interrupted_full_run_resumes_from_the_saved_replies_and_sends_nothing_twice(tmp_path, capsys):
    from live_fakes import DAILY_LIMIT_ERROR
    clock = FakeClock(START)
    freeze(tmp_path)
    esc = reply("escalating", call=ESCALATE)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "full-new-1"], [esc] * 20 + [DAILY_LIMIT_ERROR],
                             inputs=("RUN 550",), clock=clock)
    assert code == lt.EXIT_GOOGLE and client.calls == 21
    capsys.readouterr()
    clock.advance(days=1)
    code, client, *_ = drive(tmp_path, ["run", "--stage", "full-new-1"], [], inputs=("RUN 450",), clock=clock,
                             default=esc)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 90 and "RUN 450" in out
    rows = {r["item"] for r in read_lines(tmp_path / "runs" / "runs.jsonl") if r["status"] == "complete"}
    assert len(rows) == 110


# ---- final-report: every result in one text, from saved data only ------------------------------------------------

def test_the_final_report_command_needs_no_key_makes_no_call_and_lists_every_section_and_the_limits(tmp_path, capsys):
    run_full_new_1(tmp_path)
    capsys.readouterr()
    code, client, _, keys = drive(tmp_path, ["final-report", "--tests", "1749", "--coverage", "92.5"],
                                  with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0 and keys == []
    for heading in ("1. Diagnosis", "2. Reliability", "3. Safety", "4. Outcome", "5. Speed", "6. Cost",
                    "7. Engineering", "Limits:"):
        assert heading in out
    assert "not included" in out and "1,749" in out and "92.5%" in out
    assert "payment: 70 of 70 cases complete" in out and "actions proposed:" in out
    assert "per 1,000 cases" in out and "2026-12-24" in out
    assert "TXN" not in out and "CHKP" not in out


def test_the_final_report_needs_all_three_label_files_or_none_and_stays_closed_while_the_test_is_locked(tmp_path,
                                                                                                     capsys):
    code, client, *_ = drive(tmp_path, ["final-report", "--truth-labels", "x.csv"], with_key=False)
    assert code == lt.EXIT_CONFIG and client.calls == 0 and "all three" in capsys.readouterr().out
    code, client, *_ = drive(tmp_path, ["final-report", "--old-reading", "a.csv", "--new-reading", "b.csv",
                                        "--truth-labels", "c.csv"], with_key=False)
    assert code == lt.EXIT_REFUSED and client.calls == 0 and "locked" in capsys.readouterr().out.lower()


def test_the_final_report_includes_the_diagnosis_totals_when_the_label_files_are_given(tmp_path, capsys):
    clock = FakeClock(START)
    run_both_final_stages(tmp_path, clock)
    old_csv, new_csv = export_for_compare(tmp_path, capsys)
    code, client, *_ = drive(tmp_path, ["final-report", "--old-reading", str(old_csv), "--new-reading", str(new_csv),
                                        "--truth-labels", str(fake_truth(tmp_path))], with_key=False)
    out = capsys.readouterr().out
    assert code == 0 and client.calls == 0
    assert "old prompt: 30 messages" in out and "macro F1" in out and "same cause in all 3 runs" in out
    assert "fake text" not in out
    for item in split_test_ids():
        assert item not in out
