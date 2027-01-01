"""
Approval is checked BEFORE an action runs.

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
    approval_call=Call("offer_discount_code", {"percent_off": 10}),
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
