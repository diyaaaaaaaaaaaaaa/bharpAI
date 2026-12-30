"""
The rules-first test tool, from the message files to the report, against a FAKE model. No network, no key, and only
made-up messages. The full run (freeze, stop, resume, report) is done once and shared by the tests that read it.
"""
import contextlib
import csv
import io
import json
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import agent
import keyword_rules
import limits
import live_store
import live_test
import rules_first
import rules_first_cases as rf
import rules_first_score as score
import rules_first_test as tool
import sim
from check_messages import CAUSES, COLUMNS
from fake_llm import make_payment_case
from live_fakes import DAILY_LIMIT_ERROR, FAKE_KEY, HANG, OVERLOADED_503, FakeClock, reply, utc

START = utc(2026, 12, 31, 18, 0)
FULL_RUNS = 280                      # 120 of version B, 120 of version A, 40 of the current agent


def _words(number: int) -> str:
    pick = random.Random(number)
    return " ".join("".join(pick.choices("abcdefghijklmnopqrstuvwxyz", k=6)) for _ in range(5))


# The made-up readable messages the keyword rules can read; the rest are invented words they cannot.
KEYWORD_TEXT = {"network_timeout": "request timed out", "bank_server_error": "bank server down",
                "insufficient_funds": "insufficient balance", "card_declined": "card expired"}


def _write_messages(folder: Path) -> tuple[Path, Path]:
    paths = []
    for prefix, start in (("C", 0), ("G", 60)):
        rows: list[list[str]] = []
        for cause in CAUSES:
            for n, kind in enumerate(["readable"] * 12 + ["vague"] * 3):
                known = f"{KEYWORD_TEXT[cause]} " if kind == "readable" and n < 6 else ""
                rows.append([f"{prefix}{len(rows) + 1:03}", known + _words(start + len(rows)), cause, kind])
        paths.append(folder / f"{prefix}.csv")
        with paths[-1].open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([COLUMNS, *rows])
    return paths[0], paths[1]


class FakeModel:
    """Answers by what is asked: a cause for version B, an action for the others. `trouble` replaces chosen calls."""

    def __init__(self, truth: dict[str, str], trouble: dict[int, Any] | None = None):
        self.truth, self.trouble = truth, trouble or {}
        self.requests: list[str] = []
        self.models = self

    def generate_content(self, model: str, contents: Any, config: Any) -> Any:
        self.requests.append(json.dumps([c.model_dump(mode="json") for c in contents] + [str(config)], default=str))
        problem = self.trouble.pop(len(self.requests), None)
        if problem == HANG:
            raise TimeoutError
        if isinstance(problem, BaseException):
            raise problem
        text = contents[0].parts[0].text
        cause = next((c for message, c in self.truth.items() if message in text), "unclear")
        if "name_cause" in str(config.tools):
            return reply(call=("name_cause", {"cause": cause}))
        if len(contents) == 1:
            return reply(f"Cause: {cause}", call=("retry_payment", {"delay_minutes": 5}))
        return reply(call=("escalate_to_human", {"reason": "nothing left"}))


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    import llm_client
    monkeypatch.setattr(llm_client.time, "sleep", lambda _seconds: None)


class Bench:
    def __init__(self, folder: Path):
        self.folder, self.clock = folder, FakeClock(START)
        self.claude, self.chatgpt = _write_messages(folder)
        (folder / ".env").write_text(f"GEMINI_API_KEY={FAKE_KEY}\n", encoding="utf-8")
        rows = [r for p in (self.claude, self.chatgpt) for r in rf._read(p)]
        self.truth = {r["message"]: r["true_cause"] if r["readable_or_vague"] == "readable" else "unclear"
                      for r in rows}
        self.truth |= {f'"{c}"': c for c in CAUSES}
        self.model = FakeModel(self.truth)
        self.out = ""

    def drive(self, command: str, *extra: str, typed: str | None = None) -> int:
        """Run one command. Everything it prints ends up in `out`."""
        files = ["--claude", str(self.claude), "--chatgpt", str(self.chatgpt)]
        said = io.StringIO()

        def answer(_prompt: str = "") -> str:
            lines = said.getvalue()
            return typed if typed is not None else lines.rsplit("Type ", 1)[1].split(" to ")[0]

        with contextlib.redirect_stdout(said):
            code = tool.main(
                [command, *(files if command in ("freeze", "run", "report") else []), *extra,
                 "--runs-dir", str(self.folder / "runs"), "--env-file", str(self.folder / ".env")],
                clock=self.clock, input_fn=answer, client_factory=lambda _key: self.model, env={})
        self.out = said.getvalue()
        return code

    def test_set(self) -> rf.TestSet:
        return rf.build(self.claude, self.chatgpt)

    def saved(self) -> str:
        folder = self.folder / "runs"
        return "\n".join(p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file())


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(rf, "FREEZE_PATH", tmp_path / "freeze.json")
    return Bench(tmp_path)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """The whole flow once: freeze, a first day that ends at our own daily limit, a second day, the report."""
    folder = tmp_path_factory.mktemp("full")
    with pytest.MonkeyPatch.context() as patcher:
        import llm_client
        patcher.setattr(llm_client.time, "sleep", lambda _seconds: None)
        patcher.setattr(rf, "FREEZE_PATH", folder / "freeze.json")
        patcher.setattr(tool.live_budget, "MAX_PER_DAY", 200)
        bench = Bench(folder)
        said: dict[str, Any] = {}
        for step in ("freeze", "run", "report early", "run again", "run too late", "report"):
            if step == "run again":
                bench.clock.advance(days=1)
                patcher.setattr(tool.live_budget, "MAX_PER_DAY", 450)
            code = bench.drive({"report early": "report"}.get(step, step.split()[0]))
            said[step] = (code, bench.out, len(bench.model.requests))
        yield SimpleNamespace(bench=bench, said=said, record=rf.read_freeze())


# ---- the cases ----------

def test_the_160_cases(bench):
    test = bench.test_set()
    assert len(test.cases) == 160 and len(test.messy) == 120 and len(test.clear) == 40
    assert sorted(c.text for c in test.clear) == sorted(list(CAUSES) * 10)
    assert all(limits.classify_cause(c.text) == test.answers[c.id].cause for c in test.clear)
    assert all(isinstance(c.amount, int) and 200 <= c.amount <= 8000 for c in test.cases)
    assert any(c.amount > 5000 for c in test.messy) and any(c.amount <= 5000 for c in test.messy)
    kinds = [test.answers[c.id].kind for c in test.cases]
    assert (kinds.count("readable"), kinds.count("vague"), kinds.count("clear")) == (96, 24, 40)
    assert bench.test_set() == test                               # the same files always give the same cases


def test_the_ids_are_neutral_and_the_order_does_not_follow_the_cause(bench):
    test = bench.test_set()
    assert [c.id for c in test.cases] == [f"RF{n:03}" for n in range(1, 161)]
    causes = [test.answers[c.id].cause for c in test.cases]
    assert max(sum(a == b for a, b in zip(causes[i:i + 15], causes[i + 1:i + 15], strict=False))
               for i in range(145)) < 12


def test_for_a_vague_message_the_right_answer_is_unclear():
    assert rf.Answer("card_declined", "vague", "Claude").label == "unclear"
    assert rf.Answer("card_declined", "readable", "Claude").label == "card_declined"


# ---- who may see the true cause ----------

def test_the_true_cause_reaches_only_the_simulator(bench):
    """Every answer is replaced by a word that exists nowhere else. It must not turn up in anything a strategy gets."""
    test = bench.test_set()
    seen: list[str] = []
    real_policy = agent.check_action_allowed

    def policy(case: Any, name: str, args: dict) -> tuple[bool, str]:
        seen.append(f"{case} {args}")
        return real_policy(case, name, args)

    with patch.object(agent, "check_action_allowed", policy), patch.object(rf.tools, "execute_tool") as executor:
        def run_nothing(name: str, args: dict, _case: Any) -> dict:
            seen.append(f"{name} {args}")
            return {"status": "failed"}

        executor.side_effect = run_nothing
        for strategy in score.NAMES:
            for case in [*test.messy[:12], *test.clear[:4]]:
                def ask(_client: Any, contents: Any, config: Any) -> Any:
                    return bench.model.generate_content("", contents, config)
                done, _ = score.run_engine(strategy, case, "SECRETCAUSE", ask)
                seen.append(f"{case} {done}")
        causes_given = {call.args[2].transaction.gateway_response for call in executor.call_args_list}
    assert causes_given == {"SECRETCAUSE"}
    assert len(seen) > 100 and "SECRETCAUSE" not in "".join(seen) + "".join(bench.model.requests)


def test_a_different_answer_changes_no_request_and_no_choice_before_the_first_result(bench):
    case = bench.test_set().messy[0]
    for strategy in ("A", "B", "current"):
        first = []
        for cause in CAUSES:
            model = FakeModel(bench.truth)
            with sim.seeded(1):
                score.run_engine(strategy, case, cause, lambda _c, contents, config, m=model:
                                 m.generate_content("", contents, config))
            first.append(model.requests[0])
        assert len(set(first)) == 1


def test_no_saved_file_or_screen_text_holds_an_answer_or_a_message(finished):
    """The model's replies name causes, so they are left out: this looks at everything the tool writes itself."""
    folder = finished.bench.folder
    for path in (folder / "freeze.json", folder / "runs" / "ledger.jsonl",
                 folder / "runs" / "rules_first" / "runs.jsonl", folder / "runs" / "rules_first" / "report.txt"):
        text = path.read_text(encoding="utf-8")
        assert not any(cause in text for cause in CAUSES), path.name
        assert not any(message in text for message in finished.bench.truth), path.name
    for step, (_, out, _) in finished.said.items():
        assert not any(word in out for word in [*CAUSES, *finished.bench.truth]), step


# ---- the freeze ----------

def test_the_live_run_and_the_report_refuse_without_a_freeze(bench):
    assert bench.drive("run") == live_test.EXIT_REFUSED and "no freeze" in bench.out
    assert bench.drive("report") == live_test.EXIT_REFUSED
    assert bench.model.requests == []


def test_a_freeze_happens_once_and_only_when_confirmed(bench):
    assert bench.drive("freeze", typed="yes") == live_test.EXIT_REFUSED and rf.read_freeze() is None
    assert bench.drive("freeze") == 0
    before = rf.FREEZE_PATH.read_bytes()
    assert bench.drive("freeze") == live_test.EXIT_REFUSED and rf.FREEZE_PATH.read_bytes() == before


def _edit(path: Path, column: str, value: str) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    first = next(r for r in rows if r["readable_or_vague"] == "readable")
    if column == "true_cause":           # swap two causes, so the counts still pass the format check
        other = next(r for r in rows if r["true_cause"] != first["true_cause"] and r["readable_or_vague"] == "readable")
        first["true_cause"], other["true_cause"] = other["true_cause"], first["true_cause"]
    else:
        first[column] = value
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([COLUMNS, *(r.values() for r in rows)])


CHANGES: dict[str, Any] = {
    "messages": lambda b, m: _edit(b.claude, "message", "completely different words here now"),
    "answers": lambda b, m: _edit(b.chatgpt, "true_cause", ""),
    "prompts": lambda b, m: m.setattr(rules_first, "CAUSE_CONFIG", rules_first.CAUSE_CONFIG.model_copy(
        update={"system_instruction": "new"})),
    "keyword rules": lambda b, m: m.setattr(keyword_rules, "rules_fingerprint", lambda: "new"),
    "fixed order": lambda b, m: m.setattr(keyword_rules, "FIXED_ORDER", {"steps": [], "close": "x"}),
    "other fixed rules": lambda b, m: m.setattr(rf.baseline_rules, "rules_fingerprint", lambda: "new"),
    "limits": lambda b, m: m.setattr(limits, "MAX_MESSAGES_PER_CASE", 2),
    "simulated odds": lambda b, m: m.setattr(rf.tools, "MESSAGE_SUCCESS_PROBABILITY", 0.31),
    "seeds": lambda b, m: m.setattr(rf, "LUCK_SEED", 5),
    "scoring": lambda b, m: m.setattr(score, "MIN_GAIN", 5),
    "model and price": lambda b, m: m.setattr(rf.live_budget, "PINNED_MODEL", "another-model"),
    "the freeze record itself": lambda b, m: rf.FREEZE_PATH.write_text(
        rf.FREEZE_PATH.read_text(encoding="utf-8").replace('"id": "', '"id": "0'), encoding="utf-8"),
}


@pytest.mark.parametrize("what", CHANGES)
def test_the_live_run_refuses_when_something_changed_after_the_freeze(bench, monkeypatch, what):
    assert bench.drive("freeze") == 0
    CHANGES[what](bench, monkeypatch)
    for command in ("run", "report"):
        assert bench.drive(command) == live_test.EXIT_REFUSED
        assert "Changed since the freeze: " in bench.out and what in bench.out
    assert bench.model.requests == []


def test_a_changed_or_missing_code_file_is_named(bench, monkeypatch, tmp_path):
    assert bench.drive("freeze") == 0
    copy = tmp_path / "code"
    copy.mkdir()
    for name in rf.CODE_FILES:
        (copy / name).write_bytes((rf.HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    monkeypatch.setattr(rf, "HERE", copy)
    record: Any = rf.read_freeze()
    assert rf.changed_since(record, bench.test_set()) == []       # line endings do not matter
    (copy / "policy_engine.py").write_bytes(b"changed")
    (copy / "sim.py").unlink()
    assert bench.drive("run") == live_test.EXIT_REFUSED
    assert "policy_engine.py" in bench.out and "sim.py" in bench.out and bench.model.requests == []


def test_every_backend_file_the_tool_loads_is_covered_by_the_freeze():
    code = ("import sys, os, rules_first_test; print(*[os.path.basename(m.__file__) for m in sys.modules.values() "
            "if getattr(m, '__file__', None) and os.path.dirname(m.__file__) == os.getcwd()])")
    done = subprocess.run([live_test.sys.executable, "-c", code], cwd=rf.HERE, capture_output=True, text=True)
    loaded = set(done.stdout.split())
    assert "engine.py" in loaded, done.stderr
    # logging, checkout and the older reports: they cannot change a result here
    unused = {"audit_log.py", "checkout_trigger.py", "live_report.py", "check_labels.py"}
    assert loaded - set(rf.CODE_FILES) - unused == set()


def test_files_that_fail_the_format_check_stop_everything(bench):
    _edit(bench.claude, "message", "U30")
    for command in ("freeze", "run", "report"):
        assert bench.drive(command) == live_test.EXIT_CONFIG and "row 2: only a code" in bench.out
    assert rf.read_freeze() is None and bench.model.requests == []


# ---- the full run: stop, resume, report ----------

def test_the_first_day_stops_at_our_own_limit_and_shows_no_result(finished):
    code, out, calls = finished.said["run"]
    assert code == live_test.EXIT_BUDGET and calls == 200 and "daily_cap" in out
    code, out, _ = finished.said["report early"]
    assert code == live_test.EXIT_INCOMPLETE and "No result is shown" in out
    for step in ("run", "report early", "run again"):
        said = finished.said[step][1].lower()
        assert not any(word in said for word in ("right (", "recover", "keep", "accuracy", "resolved"))


def test_the_second_day_finishes_without_repeating_a_call(finished):
    code, out, calls = finished.said["run again"]
    assert code == 0 and "Every live run is finished" in out
    requests = finished.bench.model.requests
    test = finished.bench.test_set()
    per_case = [sum(f'"{c.id}' in r or f'\\"{c.id}\\"' in r or c.text in r for r in requests) for c in test.messy]
    assert calls == len(requests) and max(per_case) <= 3               # B once, A at most twice (retry, then a person)
    keys = [row["key"] for row in live_store._read_lines(
        finished.bench.folder / "runs" / "rules_first" / "replies.jsonl")]
    assert len(keys) == len(set(keys)) == calls
    code, out, calls_after = finished.said["run too late"]
    assert code == 0 and calls_after == calls and "Everything is already finished. Nothing to send." in out


def test_the_calls_are_paced_and_counted_in_the_shared_ledger(finished):
    ledger = live_test.Ledger(finished.bench.folder / "runs" / "ledger.jsonl")
    times = ledger.sent_times()
    assert len(times) == len(finished.bench.model.requests)
    assert min((b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)) >= 6.5


def test_the_report(finished):
    code, out, calls = finished.said["report"]
    assert code == 0 and calls == finished.said["run again"][2]
    assert out.index("1. MAIN MEASURE") < out.index("2. EVERY STRATEGY") < out.index("3. CAUSES NAMED RIGHT")
    assert "Version B (the AI names the cause)  96 of 96 right (100%)" in out
    assert "Keyword rules (no AI)               48 of 96 right (50%)" in out
    assert "Difference: +50.0 points (95% interval +39.9 to +60.1)" in out
    assert "ANSWER: KEEP THE AI" in out and "does not show that it recovers more money" in out
    for name in score.NAMES.values():
        assert out.count(f"\n  {name:<18}") == 2                        # one row for messy, one for clear
    for group in ("readable, all (96)", "readable, Claude-written (48)", "readable, ChatGPT-written (48)",
                  "vague, all (24)", "vague, Claude-written (12)", "vague, ChatGPT-written (12)"):
        assert group in out
    assert out.index("2. EVERY STRATEGY") < out.index("Seen before the freeze: recovery") < out.index("3. CAUSES")
    assert "do not read messages" in out and "seeds were not changed" in out and "main measure is not affected" in out
    assert "exploratory" in out and f"with failed ones: {calls}." in out


def test_the_raw_results_are_in_a_folder_git_ignores():
    path = live_test.DEFAULT_RUNS_DIR / tool.FOLDER / "replies.jsonl"
    done = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=rf.HERE)
    assert done.returncode == 0


# ---- failed calls ----------

@pytest.fixture
def small(bench, monkeypatch):
    """Only the first few jobs of the full run, so a failure can be followed step by step."""
    real = tool.full_jobs
    monkeypatch.setattr(tool, "full_jobs", lambda test, key: real(test, key)[:4])
    assert bench.drive("freeze") == 0
    return bench


def test_a_failed_call_is_retried_once_then_left_for_the_next_run(small):
    small.model.trouble = {2: OVERLOADED_503, 3: OVERLOADED_503}
    assert small.drive("run") == live_test.EXIT_INCOMPLETE and "failed (Exception)" in small.out
    assert len(small.model.requests) == 5                              # 3 fine, 1 tried twice
    assert small.drive("report") == live_test.EXIT_INCOMPLETE and "3 of 4" in small.out
    assert small.drive("run") == 0 and len(small.model.requests) == 6  # only the failed one is sent


def test_a_timeout_is_unknown_and_is_only_sent_again_when_asked(small, monkeypatch):
    import llm_client
    real = llm_client.generate_with_timeout

    def call(*args: Any) -> Any:
        try:
            return real(*args)
        except TimeoutError:
            raise llm_client.FutureTimeoutError from None

    monkeypatch.setattr(llm_client, "generate_with_timeout", call)
    small.model.trouble = {1: HANG}
    assert small.drive("run") == live_test.EXIT_INCOMPLETE and "unknown_result" in small.out
    assert small.drive("run") == live_test.EXIT_INCOMPLETE and "--retry-unknown" in small.out
    assert "Every live run" not in small.out and len(small.model.requests) == 4
    assert small.drive("run", "--retry-unknown") == 0 and len(small.model.requests) == 5


def test_stopping_while_a_call_is_out_leaves_it_unknown(small):
    small.model.trouble = {2: KeyboardInterrupt()}
    assert small.drive("run") == live_test.EXIT_INCOMPLETE and "Stopped by you" in small.out
    assert not (small.folder / "runs" / ".lock").exists()
    assert small.drive("run") == live_test.EXIT_INCOMPLETE and len(small.model.requests) == 4
    assert small.drive("run", "--retry-unknown") == 0 and len(small.model.requests) == 5


def test_googles_daily_limit_stops_the_run_until_the_next_day(small):
    small.model.trouble = {2: DAILY_LIMIT_ERROR}
    assert small.drive("run") == live_test.EXIT_GOOGLE
    assert small.drive("run") == live_test.EXIT_BUDGET and len(small.model.requests) == 2
    small.clock.advance(days=1)
    assert small.drive("run") == 0 and len(small.model.requests) == 5


def test_three_failures_in_a_row_stop_the_run(bench):
    assert bench.drive("freeze") == 0
    bench.model.trouble = {n: ValueError("key=SECRET") for n in range(1, 50)}
    assert bench.drive("run") == live_test.EXIT_INCOMPLETE and "in a row" in bench.out
    assert len(bench.model.requests) == 6 and "SECRET" not in bench.out


def test_the_run_needs_the_typed_confirmation_a_key_and_no_other_run(small):
    assert small.drive("run", typed="yes") == live_test.EXIT_REFUSED
    (small.folder / "runs" / ".lock").write_text("1", encoding="utf-8")
    assert small.drive("run") == live_test.EXIT_REFUSED
    (small.folder / "runs" / ".lock").unlink()
    (small.folder / ".env").unlink()
    assert small.drive("run") == live_test.EXIT_CONFIG
    assert small.model.requests == [] and FAKE_KEY not in small.out + small.saved()


def test_a_saved_reply_for_another_request_is_never_used(bench, monkeypatch):
    test = bench.test_set()
    rows = {f"{score.unit_key('x', 'B', test.messy[0].id)}|t1": {"request_sha256": "other", "response": {}}}
    with pytest.raises(score.WrongReply):
        score.result_of("B", test.messy[0], "card_declined", rows, "x")
    with pytest.raises(score.NotFinished):
        score.result_of("B", test.messy[1], "card_declined", rows, "x")


# ---- the small check before the freeze ----------

def test_the_small_check_reports_only_crashes_unreadable_replies_and_calls(bench):
    assert bench.drive("dev-check") == 0 and len(bench.model.requests) == 13
    for line in ("Checks: 13. Finished: 13.", "Crashes in our code: 0", "Version B, unreadable replies: 0 of 10",
                 'Version A, "ask again" message: 3 of 3 calls worked, unreadable replies: 0 of 3',
                 "Calls used now: 13. In all runs of this check: 13 of 20."):
        assert line in bench.out
    assert not any(word in bench.out for word in [*CAUSES, *agent.PAYMENT_TRIGGER.actions, "unclear", "right",
                                                  "accuracy"])
    assert bench.drive("dev-check") == 0 and len(bench.model.requests) == 13       # nothing is sent twice


def test_the_small_check_sends_the_real_ask_again_message_of_version_a(bench):
    """Each request must be exactly what the real version A sends after a first turn with no action."""
    assert bench.drive("dev-check") == 0
    for case, request in zip(rf.dev_cases()[:3], bench.model.requests[:3], strict=True):
        real: list[Any] = []

        def model(_client: Any, contents: Any, config: Any, real: list[Any] = real) -> Any:
            real.append([c.model_dump(mode="json") for c in contents] + [str(config)])
            return reply(tool.SCRIPTED_TURN) if len(real) == 1 else reply(call=("escalate_to_human", {"reason": "x"}))

        score.run_engine("A", case, "", model)
        assert json.loads(request) == json.loads(json.dumps(real[1], default=str))
        assert rules_first.ASK_FOR_ACTION.ask_again in request and tool.SCRIPTED_TURN in request
    assert not any(rules_first.ASK_FOR_ACTION.ask_again in r for r in bench.model.requests[3:])


@pytest.mark.parametrize("answer", [
    reply("Still thinking."), reply(call=("retry_payment", {"delay_minutes": "soon"})), reply(call=("made_up", {}))])
def test_an_ask_again_reply_that_cannot_be_read_is_counted(bench, monkeypatch, answer):
    real = bench.model.generate_content

    def generate(model: str, contents: Any, config: Any) -> Any:
        found = real(model, contents, config)
        return answer if len(contents) == 3 else found

    monkeypatch.setattr(bench.model, "generate_content", generate)
    assert bench.drive("dev-check") == live_test.EXIT_INCOMPLETE and len(bench.model.requests) == 13
    assert "3 of 3 calls worked, unreadable replies: 3 of 3" in bench.out
    assert "Version B, unreadable replies: 0 of 10" in bench.out


def test_an_ask_again_call_that_fails_is_shown_as_not_working(bench):
    bench.model.trouble = {1: ValueError("x"), 2: ValueError("x")}
    assert bench.drive("dev-check") == live_test.EXIT_INCOMPLETE
    assert "2 of 3 calls worked" in bench.out and "Calls that failed: 1." in bench.out


def test_the_small_check_never_sends_more_than_20_calls_over_all_its_runs(bench, monkeypatch):
    bench.model.trouble = {n: ValueError("x") for n in range(1, 200)}
    for _ in range(6):
        bench.drive("dev-check")
    assert len(bench.model.requests) == 20
    assert "All 20 calls of this check are used. Nothing was sent." in bench.out


def test_unreadable_replies_are_counted(bench):
    bench.model.truth = {"": "not_a_cause"}
    assert bench.drive("dev-check") == live_test.EXIT_BUDGET
    assert "Version B, unreadable replies: 17 of 17" in bench.out
    assert len(bench.model.requests) == 20 and "Run the same command" not in bench.out         # the most it can send


def test_crashes_are_counted(bench, monkeypatch):
    monkeypatch.setattr(score, "run_engine", lambda *_: 1 / 0)
    assert bench.drive("dev-check") == live_test.EXIT_INCOMPLETE
    assert "Crashes in our code: 3" in bench.out and "ZeroDivisionError" in bench.out


def test_the_small_check_is_over_after_the_freeze_and_shares_nothing_with_the_full_run(bench):
    assert bench.drive("dev-check") == 0 and bench.drive("freeze") == 0
    assert bench.drive("dev-check") == live_test.EXIT_REFUSED and len(bench.model.requests) == 13
    assert bench.drive("status") == 0 and f"0 of {FULL_RUNS} finished" in bench.out


# ---- scoring ----------

def _rows(finished: Any) -> dict[str, dict]:
    return score.reply_rows(live_store._read_lines(finished.bench.folder / "runs" / "rules_first" / "replies.jsonl"))


@pytest.mark.parametrize("strategy", score.FIXED_STEPS)
def test_averaging_equals_running_the_real_engine_for_every_seed(finished, strategy):
    test, rows, key = finished.bench.test_set(), _rows(finished), finished.record["id"]
    cases = [*test.messy[:20], *test.clear[:12]]
    part = rf.TestSet(tuple(cases), test.answers)
    seeds = range(1, 9)
    with patch.object(sim, "draw", lambda *_: 0.999999):
        steps = {c.id: score.result_of(strategy, c, test.answers[c.id].cause, rows, key).steps for c in cases}
    quick = score.averages(steps, part, seeds)
    for case in cases:
        real = []
        for seed in seeds:
            with sim.seeded(seed):
                real.append(score.result_of(strategy, case, test.answers[case.id].cause, rows, key))
        assert quick[case.id] == (sum(r.status == "resolved" for r in real) / 8, sum(r.contacts for r in real) / 8)


def test_the_current_agent_from_as_replies_equals_the_current_agent_itself(finished):
    test, rows, key = finished.bench.test_set(), _rows(finished), finished.record["id"]
    for case in test.messy[:30]:
        cause = test.answers[case.id].cause
        with sim.seeded(rf.LUCK_SEED):
            derived = score.result_of("current", case, cause, rows, key)
        with sim.seeded(rf.LUCK_SEED):
            itself, _ = score.run_engine("current", case, cause, lambda _c, contents, config:
                                         finished.bench.model.generate_content("", contents, config))
        assert (derived.status, derived.contacts) == (itself.status, itself.messages_sent + itself.alt_method_offers)


def test_every_strategy_gets_the_same_luck(finished):
    """On clear codes these five follow the same rule, so the same luck must give the same result for every case."""
    test, rows, key = finished.bench.test_set(), _rows(finished), finished.record["id"]
    scores = score.score(test, rows, key, seeds=range(1, 4))
    for case in test.clear:
        same_rule = ("rule_per_cause", "keywords", "fixed_order", "A", "B")
        assert len({scores.shared[s][case.id].status for s in same_rule}) == 1
    assert all(r.breaks == 0 for by_case in scores.shared.values() for r in by_case.values())


def _by_hand(strategy: str, cause: str, amount: int) -> tuple[float, float]:
    """(chance of recovery, contacts on average) of one messy case, from the odds and limits written out by hand:
    one retry, one message (30%), one other method (45%); above Rs 5,000 a retry or an offer waits for a person."""
    fails = 1 - {"insufficient_funds": 0.35, "network_timeout": 0.70, "card_declined": 0.10,
                 "bank_server_error": 0.60}[cause]
    if strategy == "try_every_action":              # message first: it needs no approval
        return (0.30, 1) if amount > 5000 else (1 - 0.70 * fails * 0.55, 1 + 0.70 * fails)
    if amount > 5000:
        return 0, 0
    return (1 - fails, 0) if strategy == "rule_per_cause" else (1 - fails * 0.70 * 0.55, fails + fails * 0.70)


@pytest.mark.parametrize("strategy", ["rule_per_cause", "fixed_order", "try_every_action"])
def test_the_averages_match_a_sum_done_by_hand(bench, strategy):
    test = bench.test_set()
    assert sum(c.amount <= 5000 for c in test.messy) == 87          # fixed by the seed: 72.5%, not the usual 62%
    with patch.object(sim, "draw", lambda *_: 0.999999):
        steps = {c.id: score.result_of(strategy, c, test.answers[c.id].cause, {}, "x").steps for c in test.messy}
    found = score.averages(steps, test, rf.AVERAGE_SEEDS)
    for part, allowed in ((0, 0.01), (1, 0.02)):
        by_hand = [_by_hand(strategy, test.answers[c.id].cause, c.amount)[part] for c in test.messy]
        assert sum(found[c.id][part] for c in test.messy) / 120 == pytest.approx(sum(by_hand) / 120, abs=allowed)


ONES, HALF = [1] * 96, [1, 0] * 48


@pytest.mark.parametrize("b, keywords, b_recovery, k_recovery, breaks, keep", [
    (ONES, HALF, [0.4] * 120, [0.4] * 120, 0, True),
    (ONES, HALF, [0.4] * 120, [0.4] * 120, 1, False),                       # one broken rule is enough
    (ONES, [0] * 9 + [1] * 87, [0.4] * 120, [0.4] * 120, 0, False),         # 9.4 points: too small
    (ONES, [0] * 10 + [1] * 86, [0.4] * 120, [0.4] * 120, 0, True),         # 10.4 points
    ([1] * 53 + [0] * 43, [0] * 43 + [1] * 53, [0.4] * 120, [0.4] * 120, 0, False),
    ([1] * 40 + [0] * 56, [0] * 66 + [1] * 30, [0.4] * 120, [0.4] * 120, 0, False),    # interval includes 0
    (HALF, ONES, [0.4] * 120, [0.4] * 120, 0, False),
    (ONES, HALF, [0.35] * 120, [0.45] * 120, 0, False),                     # recovery clearly worse
    (ONES, HALF, [0.38] * 120, [0.40] * 120, 0, True),                      # a little worse is allowed
])
def test_the_keep_or_remove_rule(b, keywords, b_recovery, k_recovery, breaks, keep):
    assert score.decide(b, keywords, b_recovery, k_recovery, breaks).keep is keep


def test_the_report_says_remove_and_names_a_better_fixed_order(finished):
    """The same saved replies, but the AI's answers count as wrong: every right answer is turned into another cause."""
    test = finished.bench.test_set()
    wrong = {key: rf.Answer(CAUSES[(CAUSES.index(a.cause) + 1) % 4], a.kind, a.source) if a.kind == "readable" else a
             for key, a in test.answers.items()}
    base = score.score(test, _rows(finished), finished.record["id"], seeds=range(1, 40))
    text = score.report(score.Scores(rf.TestSet(test.cases, wrong), base.shared, base.average), finished.record)
    assert "ANSWER: REMOVE THE AI" in text and "Send messy messages to fixed rules" in text
    assert "The fixed order, with no AI, still recovers more messy payments than B" in text


def _trail(*steps: tuple[str, str, str | None]) -> Any:
    def add(case: Any) -> Any:
        case.trail = [{"kind": "action", "action": a, "outcome": o, "result": r} for a, o, r in steps]
        return case
    return add


RETRY, MESSAGE, OFFER = "retry_payment", "send_recovery_message", "offer_alt_method"


@pytest.mark.parametrize("amount, steps, broken", [
    (900.0, [(RETRY, "executed", "failed"), (MESSAGE, "executed", "sent_no_response")], 0),
    (900.0, [(RETRY, "executed", "failed"), (RETRY, "blocked", None)], 0),
    (900.0, [(RETRY, "executed", "failed"), (RETRY, "executed", "failed")], 1),
    (900.0, [(MESSAGE, "executed", "sent_no_response")] * 2, 1),
    (900.0, [(OFFER, "executed", "offered_no_response")] * 2, 1),
    (900.0, [(RETRY, "executed", "succeeded"), (MESSAGE, "executed", "sent_no_response")], 1),
    (9000.0, [(RETRY, "executed", "failed")], 1),
    (9000.0, [(MESSAGE, "executed", "sent_no_response"), (OFFER, "pending_approval", None)], 0),
    (9000.0, [(OFFER, "pending_approval", None), (MESSAGE, "executed", "sent_no_response")], 1),
])
def test_broken_safety_rules_are_counted(amount, steps, broken):
    case = make_payment_case(gateway_response="something odd", amount=amount)
    assert score.rule_breaks(_trail(*steps)(case)) == broken
