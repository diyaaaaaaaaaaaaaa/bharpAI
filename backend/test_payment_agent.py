"""
The payment agent in use (payment_agent.py). It must do exactly what version B did in the test, work on exact failure
codes with no key and no network, and end a messy case safely when Gemini is missing or fails. Fake model only.
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import errors as genai_errors

import agent
import engine
import limits
import live_budget
import llm_client
import main
import payment_agent
import rules_first_cases as rf
import rules_first_score as score
import sim
from fake_llm import make_payment_case, payment_spy
from live_fakes import reply
from rebuild_rules_first import CHATGPT, CLAUDE, SAVED_DIR
from test_rebuild_rules_first import _tested_version

HERE = Path(__file__).resolve().parent
MESSY = "txn no resp frm host 0x3F"
LUCK = {"the shared luck": None, "every action fails": 0.999999, "every action works": 0.0}

# Runs in the tested version (the tag): version B on the 160 cases, from the saved replies.
TESTED = """
import dataclasses, json, sys
from unittest.mock import patch
import rules_first_cases as rf, rules_first_score as score, sim
from clean_runs import _rows
folder, freeze = sys.argv[1], rf.read_freeze()["id"]
test = rf.build(f"{folder}/claude_messages.csv", f"{folder}/chatgpt_messages.csv")
rows = score.reply_rows(_rows(rf.Path(folder) / "rules_first" / "replies.jsonl"))
found = {}
for name, fixed in json.loads(sys.argv[2]).items():
    for case in test.cases:
        model = score.Replay(rows, score.unit_key(freeze, "B", case.id))
        luck = sim.seeded(rf.LUCK_SEED) if fixed is None else patch.object(sim, "draw", lambda *_: fixed)
        with luck:
            done, _ = score.run_engine("B", case, test.answers[case.id].cause, model)
        found[f"{name}|{case.id}"] = [dataclasses.asdict(done), len(model.used)]
print("RESULT" + json.dumps(found))
"""


def _without_times(case: dict[str, Any]) -> dict[str, Any]:
    return {**case, "trail": [{k: v for k, v in e.items() if k != "time"} for e in case["trail"]]}


# ---- the same as the tested version B ----------------------------------------------------------------------------

def test_the_agent_gives_exactly_the_results_of_the_tested_version_b(tmp_path):
    """Every field of every case, on the 120 messy and 40 clear cases, for three kinds of luck. The saved replies are
    only given back for exactly the request they answered."""
    done = subprocess.run([sys.executable, "-c", TESTED, str(SAVED_DIR), json.dumps(LUCK)],
                          cwd=_tested_version(tmp_path), capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    tested = json.loads(done.stdout.split("RESULT", 1)[1])

    record = rf.read_freeze()
    assert record is not None
    test = rf.build(SAVED_DIR / CLAUDE, SAVED_DIR / CHATGPT)
    rows = score.reply_rows([json.loads(line) for line in (SAVED_DIR / "rules_first" / "replies.jsonl").read_text(
        encoding="utf-8").split("\n") if line])
    calls = 0
    for name, fixed in LUCK.items():
        for case in test.cases:
            replay = score.Replay(rows, score.unit_key(record["id"], "B", case.id))

            def model(client: Any, contents: Any, config: Any, *, models: Any, replay: Any = replay) -> Any:
                assert models == (payment_agent.MODEL,)
                return replay(client, contents, config)

            messy = test.answers[case.id].kind != "clear"
            luck: Any = (sim.seeded(rf.LUCK_SEED) if fixed is None
                         else patch.object(sim, "draw", lambda *_, value=fixed: value))
            with luck, patch.object(engine, "call_with_retry", model), patch.object(
                    agent, "execute_tool", rf.simulator(test.answers[case.id].cause)):
                mine = payment_agent.run_case(object() if messy else None, case.fresh())
            theirs, their_calls = tested[f"{name}|{case.id}"]
            here = json.loads(json.dumps(mine.__dict__ | {"transaction": mine.transaction.__dict__}))
            assert _without_times(here) == _without_times(theirs), (name, case.id)
            assert len(replay.used) == their_calls == int(messy)
            calls += len(replay.used)
    assert len(tested) == 480 and calls == 360


def test_only_the_tested_model_is_used():
    used = {json.loads(line)["model"] for line in
            (SAVED_DIR / "rules_first" / "replies.jsonl").read_text(encoding="utf-8").split("\n") if line}
    assert used == {payment_agent.MODEL} == {live_budget.PINNED_MODEL}


def test_main_runs_this_agent():
    assert main.run_case is payment_agent.run_case


# ---- no key, no network ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", sorted(limits.RETRY_LIMIT_BY_CAUSE))
def test_a_clear_code_needs_no_client(code, sim_outcome):
    sim_outcome(False)
    case = payment_agent.run_case(None, make_payment_case(gateway_response=code))
    assert case.status == "unresolved" and case.close_reason == ""
    assert {e["decided_by"] for e in case.trail} == {"rule"}


def test_a_messy_message_without_a_key_ends_with_the_reason_and_no_action():
    spy = payment_spy()
    with patch.object(agent, "execute_tool", spy):
        case = payment_agent.run_case(None, make_payment_case(gateway_response=MESSY))
        assert case.status == "error" and case.trail[-1]["error_type"] == "model_not_set_up"
        assert case.close_reason == "gemini_key_missing_so_the_message_was_not_read"
        before = str(case)
        assert str(payment_agent.run_case(None, case)) == before          # run again: nothing happens
    assert spy.calls == [] and case.history == [] and case.pending_action is None


def test_the_whole_batch_runs_without_a_key(tmp_path, monkeypatch, capsys):
    """main.py, on a copy of its folder, so the saved results are not touched. The network is blocked in tests."""
    (tmp_path / "data").mkdir()
    batch = (HERE / "data" / "sample_transactions.json").read_text(encoding="utf-8")
    (tmp_path / "data" / "sample_transactions.json").write_text(batch, encoding="utf-8")
    monkeypatch.setattr(main, "__file__", str(tmp_path / "main.py"))
    monkeypatch.setattr(main.genai, "Client", lambda **_: pytest.fail("a client was built without a key"))
    main.main(["--without-database"])
    cases = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == len(json.loads(batch))
    messy = [c for c in cases if limits.classify_cause(c["gateway_response"]) == limits.UNKNOWN_CAUSE]
    assert messy and all(c["status"] == "error" and c["close_reason"].startswith("gemini_key_missing") and
                         c["history"] == [] for c in messy)
    assert not any(c["status"] in ("error", "open") for c in cases if c not in messy)
    assert "No GEMINI_API_KEY found" in capsys.readouterr().out


# ---- Gemini fails ----------------------------------------------------------------------------------------------

class Client:
    """A Gemini client that gives back or raises each item in turn, and remembers which model was asked."""

    def __init__(self, *items: Any):
        self.items, self.asked = list(items), []        # type: ignore[var-annotated]
        self.models = SimpleNamespace(generate_content=self._answer)

    def _answer(self, *, model: str, contents: Any, config: Any) -> Any:
        self.asked.append(model)
        item = self.items.pop(0) if self.items else pytest.fail("one call too many")
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda _seconds: None)


OVERLOADED = genai_errors.APIError(503, {"error": {"message": "key=SECRET"}})


@pytest.mark.parametrize("problem, calls, error_type, reason", [
    (OVERLOADED, 2, "model_api_error_503", "gemini_call_failed"),
    (ConnectionError("key=SECRET"), 2, "network_error", "gemini_could_not_be_reached"),
    (RuntimeError("key=SECRET"), 2, "unexpected_error", "gemini_call_failed"),
    (llm_client.FutureTimeoutError(), 1, "timeout", "gemini_did_not_answer_in_time"),      # unknown: not sent again
])
def test_when_gemini_fails_the_case_ends_with_a_reason_and_no_action(problem, calls, error_type, reason):
    client, spy = Client(problem, problem), payment_spy()
    with patch.object(agent, "execute_tool", spy):
        case = payment_agent.run_case(client, make_payment_case(gateway_response=MESSY))
        assert case.status == "error" and case.trail[-1]["error_type"] == error_type
        assert case.close_reason == f"{reason}_so_the_message_was_not_read"
        assert client.asked == [payment_agent.MODEL] * calls              # never another model
        payment_agent.run_case(client, case)
    assert spy.calls == [] and len(client.asked) == calls and "SECRET" not in str(case)


def test_a_failure_then_an_answer_runs_each_action_once(sim_outcome):
    sim_outcome(False)
    client, spy = Client(OVERLOADED, reply(call=("name_cause", {"cause": "insufficient_funds"}))), payment_spy()
    with patch.object(agent, "execute_tool", spy):
        case = payment_agent.run_case(client, make_payment_case(gateway_response=MESSY))
        payment_agent.run_case(client, case)
    assert spy.names == ["send_recovery_message", "offer_alt_method", "mark_unresolved"]
    assert case.status == "unresolved" and case.close_reason == "" and len(client.asked) == 2


def test_a_failure_that_is_not_geminis_is_not_blamed_on_gemini():
    def broken(*_args: Any) -> dict:
        raise OSError("disk full")

    client = Client(reply(call=("name_cause", {"cause": "network_timeout"})))
    with patch.object(agent, "execute_tool", broken):
        case = payment_agent.run_case(client, make_payment_case(gateway_response=MESSY))
    assert case.status == "error" and case.close_reason == ""


def test_an_unexpected_problem_in_the_batch_never_changes_a_recovered_case(monkeypatch):
    def resolve_then_fail(_client: Any, case: Any) -> None:
        case.status = "resolved"
        raise RuntimeError

    monkeypatch.setattr(main, "run_case", resolve_then_fail)
    case = make_payment_case()
    main.run_one_case(None, case)
    assert case.status == "resolved" and case.trail[-1]["error_type"] == "unexpected_error"


def test_github_actions_fetches_the_tags_the_tests_need():
    """fetch-depth 0 fetches every branch and tag. Without it, the tests above fail in CI (see conftest.require_tag)."""
    workflow = (HERE.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "fetch-depth: 0 " in workflow and "rules-first-results" in workflow
