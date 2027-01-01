"""
One action per turn, and nothing runs once a case is closed.

If the model sends several tool calls in one reply, only the FIRST may run. The rest
get a "skipped" reply (Gemini needs a reply to every call) and the model gets another
turn to choose again. A case that is already closed or waiting is never touched.

Every test runs against both agents (payment and checkout).
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

import audit_log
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
    first: Call                  # an action that resolves the case when the simulation succeeds
    second: Call                 # a different, allowed action
    blocked_fields: dict[str, Any]   # case fields that make `first` blocked by policy
    counter: str                 # counter that `first` raises when it runs
    waiting_fields: dict[str, Any]   # case fields that would make `needs_approval` wait
    needs_approval: Call         # an action that would need approval with waiting_fields
    quiet: Call                  # an action that never needs approval, and its counter
    quiet_counter: str


PAYMENT = Agent(
    make_case=make_payment_case,
    run=run_payment,
    spy=payment_spy,
    first=Call("retry_payment", {"delay_minutes": 5}),
    second=Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}),
    blocked_fields={"attempts_made": 3},
    counter="attempts_made",
    waiting_fields={"amount": 6000.0},
    needs_approval=Call("retry_payment", {"delay_minutes": 5}),
    quiet=Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}),
    quiet_counter="messages_sent",
)
CHECKOUT = Agent(
    make_case=make_checkout_case,
    run=run_checkout,
    spy=checkout_spy,
    first=Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"}),
    second=Call("send_retarget_ad", {"platform": "meta"}),
    blocked_fields={"reminders_sent": 1},
    counter="reminders_sent",
    waiting_fields={"cart_value": 5000.0},
    needs_approval=Call("offer_discount_code", {"percent_off": 10}),
    quiet=Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"}),
    quiet_counter="reminders_sent",
)
AGENTS = [pytest.param(PAYMENT, id="payment"), pytest.param(CHECKOUT, id="checkout")]
ESCALATE = Call("escalate_to_human", {"reason": "x"})
UNRESOLVED = Call("mark_unresolved", {"reason": "x"})


def _events() -> list[dict[str, Any]]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.parametrize("agent", AGENTS)
def test_second_call_never_runs_after_the_first_resolves(agent, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[agent.first, agent.second])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert spy.names == [agent.first.name]
    assert case.status == "resolved"
    assert llm.calls_made == 1


@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("closer", [UNRESOLVED])
def test_success_followed_by_a_closing_call_stays_resolved(agent, closer, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[agent.first, closer])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert case.status == "resolved"
    assert spy.names == [agent.first.name]


@pytest.mark.parametrize("agent", AGENTS)
def test_escalate_followed_by_an_action_never_runs_the_action(agent):
    llm = FakeLLM([Turn(calls=[ESCALATE, agent.first])])
    case = agent.make_case()
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert case.status == "escalated"
    assert spy.names == ["escalate_to_human"]
    assert getattr(case, agent.counter) == 0


@pytest.mark.parametrize("agent", AGENTS)
def test_skipped_calls_are_logged_and_never_counted(agent, sim_outcome):
    sim_outcome(False)
    # The skipped call would have needed approval, but it was never judged at all.
    llm = FakeLLM([Turn(calls=[agent.quiet, agent.needs_approval]), Turn(calls=[ESCALATE])])
    case = agent.make_case(**agent.waiting_fields)
    agent.run(llm, case, agent.spy())
    events = [e["event_type"] for e in _events()]
    skipped = [e for e in _events() if e["event_type"] == "action_skipped"]
    assert len(skipped) == 1 and skipped[0]["details"]["action"] == agent.needs_approval.name
    assert getattr(case, agent.quiet_counter) == 1    # only the first call counted
    assert case.guardrail_blocks == []
    assert case.approval_flags == []
    assert getattr(case, "pending_action", None) is None
    assert "requires_approval" not in events
    assert case.status == "escalated"
