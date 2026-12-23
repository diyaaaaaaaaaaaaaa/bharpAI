"""
Phase 1, fix 3: every model-proposed action is validated BEFORE policy, approval or
execution. Order: case still open -> validate -> policy -> approval -> execute.

Invalid arguments never run, never end the case, and are logged as `action_invalid`
(separate from policy blocks). The model gets a short reason and tries again; the bad
turn still uses up one of the turns, so a model that never stops sending junk ends safely.

Every test runs against both agents (payment and checkout).
"""
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

import audit_log
from agent import MAX_LOOP_ITERATIONS
from fake_llm import (
    Call,
    FakeLLM,
    Turn,
    checkout_spy,
    make_checkout_case,
    make_payment_case,
    payment_spy,
    run_checkout,
    run_payment,
)


@dataclass
class Agent:
    make_case: Callable[..., Any]
    run: Callable[..., Any]
    spy: Callable[[], Any]
    counters: list[str]
    good: Call                    # a valid call for this agent
    bad_calls: list[Any]          # (id, Call) pairs that must all be rejected


ESCALATE = Call("escalate_to_human", {"reason": "x"})
LONG = "x" * 501

PAYMENT_BAD = [
    ("unknown_action", Call("refund_everything", {"amount": 1})),
    ("other_agents_action", Call("offer_discount_code", {"percent_off": 10})),
    ("action_name_not_text", Call(123, {})),
    ("action_name_missing", Call(None, {})),
    ("no_arguments_at_all", Call("retry_payment", None)),
    ("empty_arguments", Call("retry_payment", {})),
    ("arguments_not_an_object", Call("retry_payment", [5])),
    ("extra_argument", Call("retry_payment", {"delay_minutes": 5, "force": True})),
    ("number_as_text", Call("retry_payment", {"delay_minutes": "5"})),
    ("number_as_bool_true", Call("retry_payment", {"delay_minutes": True})),
    ("number_as_bool_false", Call("retry_payment", {"delay_minutes": False})),
    ("number_as_null", Call("retry_payment", {"delay_minutes": None})),
    ("number_as_list", Call("retry_payment", {"delay_minutes": [5]})),
    ("fraction", Call("retry_payment", {"delay_minutes": 5.5})),
    ("negative", Call("retry_payment", {"delay_minutes": -5})),
    ("zero", Call("retry_payment", {"delay_minutes": 0})),
    ("nan", Call("retry_payment", {"delay_minutes": math.nan})),
    ("infinity", Call("retry_payment", {"delay_minutes": math.inf})),
    ("negative_infinity", Call("retry_payment", {"delay_minutes": -math.inf})),
    ("unknown_channel", Call("send_recovery_message", {"channel": "pigeon", "template_id": "PAY_TRY_AGAIN"})),
    ("channel_not_text", Call("send_recovery_message", {"channel": 7, "template_id": "PAY_TRY_AGAIN"})),
    ("unknown_template", Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_MADE_UP"})),
    ("template_wrong_case", Call("send_recovery_message", {"channel": "sms", "template_id": "pay_try_again"})),
    ("template_not_text", Call("send_recovery_message", {"channel": "sms", "template_id": 5})),
    ("checkout_template_in_payment", Call("send_recovery_message", {"channel": "sms", "template_id": "CART_REMINDER"})),
    ("missing_template", Call("send_recovery_message", {"channel": "sms"})),
    ("missing_channel", Call("send_recovery_message", {"template_id": "PAY_TRY_AGAIN"})),
    ("free_text_message_only", Call("send_recovery_message", {"channel": "sms", "message": "hi"})),
    ("free_text_message_added",
     Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN", "message": "hi"})),
    ("long_free_text_message", Call("send_recovery_message", {"channel": "sms", "message": LONG})),
    ("empty_method_list", Call("offer_alt_method", {"methods": []})),
    ("duplicate_methods", Call("offer_alt_method", {"methods": ["upi", "upi"]})),
    ("unknown_method", Call("offer_alt_method", {"methods": ["bitcoin"]})),
    ("methods_as_text", Call("offer_alt_method", {"methods": "upi"})),
    ("method_not_text", Call("offer_alt_method", {"methods": [5]})),
    ("empty_reason", Call("escalate_to_human", {"reason": ""})),
    ("very_long_reason", Call("mark_unresolved", {"reason": "x" * 301})),
    ("missing_reason", Call("mark_unresolved", {})),
]
CHECKOUT_BAD = [
    ("unknown_action", Call("refund_everything", {"amount": 1})),
    ("other_agents_action", Call("retry_payment", {"delay_minutes": 5})),
    ("no_arguments_at_all", Call("offer_discount_code", None)),
    ("empty_arguments", Call("offer_discount_code", {})),
    ("extra_argument", Call("offer_discount_code", {"percent_off": 10, "free": True})),
    ("percent_as_text", Call("offer_discount_code", {"percent_off": "10"})),
    ("percent_as_bool", Call("offer_discount_code", {"percent_off": True})),
    ("percent_fraction", Call("offer_discount_code", {"percent_off": 10.5})),
    ("percent_zero", Call("offer_discount_code", {"percent_off": 0})),
    ("percent_negative", Call("offer_discount_code", {"percent_off": -10})),
    ("percent_nan", Call("offer_discount_code", {"percent_off": math.nan})),
    ("percent_infinity", Call("offer_discount_code", {"percent_off": math.inf})),
    ("model_written_code", Call("offer_discount_code", {"percent_off": 10, "code": "MYCODE"})),
    ("empty_model_code", Call("offer_discount_code", {"percent_off": 10, "code": ""})),
    ("model_code_not_text", Call("offer_discount_code", {"percent_off": 10, "code": 123})),
    ("unknown_platform", Call("send_retarget_ad", {"platform": "tiktok"})),
    ("missing_platform", Call("send_retarget_ad", {})),
    ("unknown_channel", Call("send_cart_reminder", {"channel": "pigeon", "template_id": "CART_REMINDER"})),
    ("unknown_template", Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_MADE_UP"})),
    ("payment_template_in_checkout", Call("send_cart_reminder", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})),
    ("missing_template", Call("send_cart_reminder", {"channel": "sms"})),
    ("free_text_message_only", Call("send_cart_reminder", {"channel": "sms", "message": "hi"})),
    ("free_text_message_added",
     Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER", "message": "x"})),
    ("long_free_text_message", Call("send_cart_reminder", {"channel": "sms", "message": LONG})),
    ("empty_reason", Call("escalate_to_human", {"reason": ""})),
]

PAYMENT = Agent(
    make_case=make_payment_case, run=run_payment, spy=payment_spy,
    counters=["attempts_made", "messages_sent"],
    good=Call("retry_payment", {"delay_minutes": 5}), bad_calls=PAYMENT_BAD,
)
CHECKOUT = Agent(
    make_case=make_checkout_case, run=run_checkout, spy=checkout_spy,
    counters=["reminders_sent", "discounts_offered"],
    good=Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"}), bad_calls=CHECKOUT_BAD,
)
AGENTS = [pytest.param(PAYMENT, id="payment"), pytest.param(CHECKOUT, id="checkout")]
CASES = [
    pytest.param(agent, call, id=f"{label}-{name}")
    for label, agent in (("payment", PAYMENT), ("checkout", CHECKOUT))
    for name, call in agent.bad_calls
]


def _events() -> list[dict[str, Any]]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.parametrize("agent,bad", CASES)
def test_invalid_arguments_never_reach_policy_approval_or_the_executor(agent, bad):
    llm = FakeLLM([Turn(calls=[bad]), Turn(calls=[ESCALATE])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)

    assert spy.names == ["escalate_to_human"], f"an invalid call reached the executor: {spy.names}"
    assert all(getattr(case, name) == 0 for name in agent.counters)
    assert case.guardrail_blocks == []
    assert case.approval_flags == []
    assert getattr(case, "pending_action", None) is None
    events = [e["event_type"] for e in _events()]
    assert events.count("action_invalid") == 1
    assert "action_blocked" not in events and "requires_approval" not in events
    # The case was not ended by the bad call: the model got another turn and chose.
    assert llm.calls_made == 2
    assert case.status == "escalated"


@pytest.mark.parametrize("agent,bad", CASES)
def test_the_model_is_told_why_in_a_short_reply(agent, bad):
    llm = FakeLLM([Turn(calls=[bad]), Turn(calls=[ESCALATE])])
    agent.run(llm, agent.make_case(), agent.spy())
    reply = llm.contents_seen[1][-1].parts[0].function_response.response
    assert reply["error"] == "invalid_arguments"
    assert 0 < len(reply["reason"]) <= 400


@pytest.mark.parametrize("agent", AGENTS)
def test_a_model_that_keeps_sending_bad_arguments_ends_safely(agent):
    llm = FakeLLM([Turn(calls=[agent.bad_calls[3][1]])], repeat_last=True)
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)                      # must not raise
    assert llm.calls_made == MAX_LOOP_ITERATIONS    # every bad turn used up a turn
    assert spy.calls == []
    assert case.status == "unresolved"
    closed = [e for e in _events() if e["event_type"] == "case_closed"]
    assert closed[0]["details"]["reason"] == "max_iterations_reached"
    assert [e["event_type"] for e in _events()].count("action_invalid") == MAX_LOOP_ITERATIONS


@pytest.mark.parametrize("agent", AGENTS)
def test_only_the_first_call_is_judged_so_a_bad_first_call_skips_the_rest(agent):
    llm = FakeLLM([Turn(calls=[agent.bad_calls[3][1], agent.good]), Turn(calls=[ESCALATE])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert spy.names == ["escalate_to_human"]
    events = [e["event_type"] for e in _events()]
    assert events.count("action_invalid") == 1 and events.count("action_skipped") == 1


@pytest.mark.parametrize("whole", [10, 10.0, 1e1])
def test_a_whole_number_sent_as_a_float_runs_as_an_int_checkout(whole, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[Call("offer_discount_code", {"percent_off": whole})])])
    case = make_checkout_case(cart_value=1000.0)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    name, args, _ = spy.calls[0]
    assert name == "offer_discount_code"
    assert args["percent_off"] == 10 and set(args) == {"percent_off", "code"}   # the server adds the code
    assert type(args["percent_off"]) is int      # the executor never sees the raw float


@pytest.mark.parametrize("whole", [5, 5.0])
def test_a_whole_number_sent_as_a_float_runs_as_an_int_payment(whole, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[Call("retry_payment", {"delay_minutes": whole})])])
    case = make_payment_case()
    spy = payment_spy()
    run_payment(llm, case, spy)
    assert spy.calls[0][1] == {"delay_minutes": 5}
    assert type(spy.calls[0][1]["delay_minutes"]) is int


def test_pending_action_and_logs_hold_the_validated_arguments_not_the_raw_ones():
    # 10.0 over the approval limit: what a human would approve must be the clean int.
    llm = FakeLLM([Turn(calls=[Call("offer_discount_code", {"percent_off": 10.0})])])
    case = make_checkout_case(cart_value=5000.0)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    assert case.status == "pending_approval"
    assert case.pending_action == {
        "action": "offer_discount_code",
        "input": {"percent_off": 10},               # no code: the server makes it only if it runs
    }
    assert type(case.pending_action["input"]["percent_off"]) is int
    assert type(case.approval_flags[0]["input"]["percent_off"]) is int
    assert spy.calls == []


@pytest.mark.parametrize("agent", AGENTS)
def test_valid_calls_still_run_as_before(agent, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[agent.good])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert spy.names == [agent.good.name]
    assert case.status == "resolved"
    assert "action_invalid" not in [e["event_type"] for e in _events()]
