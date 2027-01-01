"""
Every model-proposed action is validated BEFORE policy, approval or
execution. Order: case still open -> validate -> policy -> approval -> execute.

Invalid arguments never run, never end the case, and are logged as `action_invalid`
(separate from policy blocks). The model gets a short reason and tries again; the bad
turn still uses up one of the turns, so a model that never stops sending junk ends safely.

Bad arguments of each kind are sent to the payment agent, and those of the other actions to the checkout agent.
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

PAYMENT_BAD = [
    ("unknown_action", Call("refund_everything", {"amount": 1})),
    ("other_agents_action", Call("offer_discount_code", {"percent_off": 10})),
    ("no_arguments_at_all", Call("retry_payment", None)), ("arguments_not_an_object", Call("retry_payment", [5])),
    ("extra_argument", Call("retry_payment", {"delay_minutes": 5, "force": True})),
    ("number_as_text", Call("retry_payment", {"delay_minutes": "5"})),
    ("number_as_bool_true", Call("retry_payment", {"delay_minutes": True})),
    ("fraction", Call("retry_payment", {"delay_minutes": 5.5})),
    ("negative", Call("retry_payment", {"delay_minutes": -5})), ("zero", Call("retry_payment", {"delay_minutes": 0})),
    ("nan", Call("retry_payment", {"delay_minutes": math.nan})),
    ("unknown_template", Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_MADE_UP"})),
    ("free_text_message_added",
     Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN", "message": "hi"})),
    ("empty_method_list", Call("offer_alt_method", {"methods": []})),
    ("very_long_reason", Call("mark_unresolved", {"reason": "x" * 301})),
]
CHECKOUT_BAD = [
    ("percent_as_text", Call("offer_discount_code", {"percent_off": "10"})),
    ("percent_zero", Call("offer_discount_code", {"percent_off": 0})),
    ("model_written_code", Call("offer_discount_code", {"percent_off": 10, "code": "MYCODE"})),
    ("unknown_platform", Call("send_retarget_ad", {"platform": "tiktok"})),
    ("free_text_message_added",
     Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER", "message": "x"})),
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


@pytest.mark.parametrize("agent", AGENTS[:1])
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


@pytest.mark.parametrize("whole", [10.0])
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
