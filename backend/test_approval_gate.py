"""
Phase 1, fix 1: approval is checked BEFORE an action runs.

If an action needs human approval, it must never reach the executor. The case stops at
`pending_approval` and the exact action and arguments are saved on `pending_action`, so
what a human later approves is exactly what would run.

Every test runs against both agents (payment and checkout) where it applies.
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
    name: str
    make_case: Callable[..., Any]
    run: Callable[..., Any]
    spy: Callable[[], Any]
    count_field: str                 # the counter that must NOT go up for a waiting action
    over_limit: dict[str, Any]       # case fields that put the action over the approval limit
    at_limit: dict[str, Any]         # case fields exactly at the approval limit
    approval_call: Call              # a call that needs approval when over_limit
    exhausted: dict[str, Any]        # extra fields that make policy block approval_call


PAYMENT = Agent(
    name="payment",
    make_case=make_payment_case,
    run=run_payment,
    spy=payment_spy,
    count_field="attempts_made",
    over_limit={"amount": 6000.0},
    at_limit={"amount": 5000.0},
    approval_call=Call("retry_payment", {"delay_minutes": 5}),
    exhausted={"attempts_made": 3},
)
CHECKOUT = Agent(
    name="checkout",
    make_case=make_checkout_case,
    run=run_checkout,
    spy=checkout_spy,
    count_field="discounts_offered",
    over_limit={"cart_value": 5000.0},   # 10% of 5000 = 500, above the 300 limit
    at_limit={"cart_value": 3000.0},     # 10% of 3000 = 300, exactly at the limit
    approval_call=Call("offer_discount_code", {"percent_off": 10, "code": "SAVE10"}),
    exhausted={"discounts_offered": 1},
)
AGENTS = [pytest.param(PAYMENT, id="payment"), pytest.param(CHECKOUT, id="checkout")]


def _events() -> list[dict[str, Any]]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def _waiting(agent: Agent, extra: list[Turn] | None = None):
    """Run a case whose first action needs approval. `extra` turns come after it."""
    llm = FakeLLM([Turn(calls=[agent.approval_call], text="Try it.")] + (extra or []))
    case = agent.make_case(**agent.over_limit)
    spy = agent.spy()
    agent.run(llm, case, spy)
    return case, spy, llm


@pytest.mark.parametrize("agent", AGENTS)
def test_action_needing_approval_never_reaches_the_executor(agent):
    case, spy, _ = _waiting(agent)
    assert spy.calls == [], f"executor was called with {spy.names} for an action awaiting approval"


@pytest.mark.parametrize("agent", AGENTS)
def test_waiting_action_does_not_raise_any_counter(agent):
    case, _, _ = _waiting(agent)
    assert getattr(case, agent.count_field) == 0
    assert getattr(case, "messages_sent", 0) == 0 and getattr(case, "reminders_sent", 0) == 0


@pytest.mark.parametrize("agent", AGENTS)
def test_case_stops_at_pending_approval_and_stays_there(agent):
    # The model would happily keep going; the loop must stop after the first turn.
    later = [Turn(calls=[Call("mark_unresolved", {"reason": "later"})])]
    case, spy, llm = _waiting(agent, extra=later)
    assert case.status == "pending_approval"
    assert llm.calls_made == 1, "the loop kept asking the model after approval was required"
    assert spy.calls == []


@pytest.mark.parametrize("agent", AGENTS)
def test_pending_action_holds_the_exact_action_and_arguments(agent):
    case, _, _ = _waiting(agent)
    pending = getattr(case, "pending_action", None)
    assert pending == {"action": agent.approval_call.name, "input": agent.approval_call.args}


@pytest.mark.parametrize("agent", AGENTS)
def test_audit_log_records_the_request_and_no_execution(agent):
    _waiting(agent)
    types_seen = [e["event_type"] for e in _events()]
    assert "requires_approval" in types_seen
    assert "action_executed" not in types_seen


@pytest.mark.parametrize("agent", AGENTS)
def test_waiting_action_is_still_flagged_on_the_case(agent):
    case, _, _ = _waiting(agent)
    assert len(case.approval_flags) == 1
    assert case.approval_flags[0]["action"] == agent.approval_call.name
    assert case.guardrail_blocks == []


@pytest.mark.parametrize("agent", AGENTS)
def test_policy_block_is_reported_as_blocked_not_as_waiting(agent):
    # Policy says no (limit already used). Approval must not even be considered.
    llm = FakeLLM([
        Turn(calls=[agent.approval_call]),
        Turn(calls=[Call("escalate_to_human", {"reason": "blocked"})]),
    ])
    case = agent.make_case(**agent.over_limit, **agent.exhausted)
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert len(case.guardrail_blocks) == 1
    assert case.approval_flags == []
    assert getattr(case, "pending_action", None) is None
    assert case.status == "escalated"
    assert "escalate_to_human" in spy.names and agent.approval_call.name not in spy.names
    assert "requires_approval" not in [e["event_type"] for e in _events()]


@pytest.mark.parametrize("agent", AGENTS)
def test_amount_exactly_at_the_limit_still_runs_without_approval(agent, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(calls=[agent.approval_call])])
    case = agent.make_case(**agent.at_limit)
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert spy.names == [agent.approval_call.name]
    assert case.status == "resolved"
    assert case.approval_flags == []
    assert getattr(case, "pending_action", None) is None


@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("closing,expected", [("escalate_to_human", "escalated"), ("mark_unresolved", "unresolved")])
def test_closing_a_case_never_needs_approval(agent, closing, expected):
    llm = FakeLLM([Turn(calls=[Call(closing, {"reason": "x"})])])
    case = agent.make_case(cart_value=99999.0) if agent is CHECKOUT else agent.make_case(amount=99999.0)
    spy = agent.spy()
    agent.run(llm, case, spy)
    assert spy.names == [closing]
    assert case.status == expected
    assert case.approval_flags == []
    assert getattr(case, "pending_action", None) is None


def test_payment_alternate_method_over_the_limit_also_waits():
    # offer_alt_method is the other money-moving payment action.
    llm = FakeLLM([Turn(calls=[Call("offer_alt_method", {"methods": ["upi"]})])])
    case = make_payment_case(amount=6000.0)
    spy = payment_spy()
    run_payment(llm, case, spy)
    assert spy.calls == []
    assert case.status == "pending_approval"
    assert getattr(case, "pending_action", None) == {"action": "offer_alt_method", "input": {"methods": ["upi"]}}


def test_waiting_action_appears_in_case_history():
    case, _, _ = _waiting(PAYMENT)
    assert case.history[-1]["action"] == "retry_payment"
    assert case.history[-1]["result"] == {"status": "pending_approval"}
    assert case.history[-1]["requires_approval"] is True
