"""
Two optional trigger settings, both off by default:
- no_action: when the model calls no action, ask once more, then escalate to a person;
- propose: another way to choose the next action (a rule, say), with who decided it saved in the history.

The escalation and every proposed action go through the same checks as any other action.
"""
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import types

import agent
import engine
from engine import MAX_LOOP_ITERATIONS, Decision, EngineConfigError, NoActionRule, run
from fake_llm import Call, FakeLLM, Turn, make_payment_case

ASK = "You did not call an action. Call exactly one action now."
RULE = NoActionRule(ask_again=ASK, then="escalate_to_human")
ASKING = replace(agent.PAYMENT_TRIGGER, no_action=RULE)
RETRY = Call("retry_payment", {"delay_minutes": 5})
NOTHING = Turn(text="I think it timed out.")


def _run(trigger: engine.Trigger, llm: Any, case: Any) -> Any:
    no_client: Any = None
    with patch.object(engine, "call_with_retry", llm):
        return run(trigger, no_client, case)


def _actions(case: Any) -> list[dict]:
    return [e for e in case.trail if e["kind"] == "action"]


def _texts(contents: list[Any]) -> list[str]:
    return [p.text for c in contents if c.role == "user" for p in c.parts if p.text]


# ---- ask once more, then a person ----------------------------------------------------------------

def test_the_model_is_asked_once_more_and_its_action_then_runs(sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([NOTHING, Turn(calls=[RETRY])])
    case = _run(ASKING, llm, make_payment_case())
    assert llm.calls_made == 2
    assert _texts(llm.contents_seen[1])[-1] == ASK
    assert (case.status, case.close_reason) == ("resolved", "")


def test_no_action_twice_goes_to_a_person():
    llm = FakeLLM([NOTHING], repeat_last=True)
    case = _run(ASKING, llm, make_payment_case())
    assert llm.calls_made == 2
    assert (case.status, case.close_reason) == ("escalated", "no_action_escalated")
    asked, last = _actions(case)
    assert (asked["action"], asked["outcome"], asked["decided_by"]) == ("", "asked_again", "system")
    assert (last["action"], last["outcome"], last["decided_by"]) == ("escalate_to_human", "executed", "system")
    assert "asked once more" in last["input"]["reason"]


def test_the_model_is_asked_only_once_in_a_whole_case(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([NOTHING, Turn(calls=[RETRY]), NOTHING, Turn(calls=[RETRY])])
    case = _run(ASKING, llm, make_payment_case())
    assert llm.calls_made == 3
    assert case.status == "escalated" and case.attempts_made == 1


def test_the_escalation_goes_through_the_policy_and_is_never_forced():
    asked: list[str] = []

    def refuse(_case: Any, name: str, _args: dict) -> tuple[bool, str]:
        asked.append(name)
        return False, "refused by the test"

    case = _run(replace(ASKING, policy=refuse), FakeLLM([NOTHING], repeat_last=True), make_payment_case())
    assert asked == ["escalate_to_human"]
    assert (case.status, case.close_reason) == ("unresolved", "model_ended_turn_without_further_action")
    assert _actions(case)[-1]["outcome"] == "blocked"


@pytest.mark.parametrize("candidates", [
    None, [SimpleNamespace(content=types.Content(role="model", parts=[]))],
])
def test_an_empty_reply_is_never_sent_back_to_the_model(candidates):
    seen: list[list[Any]] = []

    def empty(_client: Any, contents: list[Any], _config: Any) -> Any:
        seen.append(list(contents))
        return SimpleNamespace(text=None, function_calls=None, candidates=candidates)

    case = _run(ASKING, empty, make_payment_case())
    assert [c.role for c in seen[1]] == ["user", "user"]
    assert case.status == "escalated"


# ---- who decided ---------------------------------------------------------------------------------

def _proposing(**source: Any) -> engine.Trigger:
    def propose(_client: Any, _case: Any, _contents: list[Any], _config: Any) -> Decision:
        return Decision(FakeLLM([Turn(calls=[RETRY])])(None, []), **source)
    return replace(agent.PAYMENT_TRIGGER, propose=propose)


def _no_model(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("the model was called")


def test_a_cause_named_by_the_model_never_unlocks_another_retry(sim_outcome):
    sim_outcome(False)
    trigger = _proposing(decided_by="rule", cause="network_timeout", cause_from="model")
    case = _run(trigger, _no_model, make_payment_case(gateway_response="txn no response 0x3F"))
    assert case.attempts_made == 1
    assert [e["outcome"] for e in _actions(case)] == ["executed"] + ["blocked"] * (MAX_LOOP_ITERATIONS - 1)


@pytest.mark.parametrize("source", [
    {"decided_by": "person"}, {"decided_by": "rule", "cause": "network_timeout"},
])
def test_a_decision_with_an_unknown_source_cannot_be_built(source):
    with pytest.raises(ValueError):
        Decision(None, **source)


# ---- a wrong setting stops startup ---------------------------------------------------------------

@pytest.mark.parametrize("bad", [{"no_action": NoActionRule(ask_again=ASK, then="not_a_real_action")}])
def test_a_wrong_setting_stops_startup(bad):
    with pytest.raises(EngineConfigError):
        replace(agent.PAYMENT_TRIGGER, **bad)
