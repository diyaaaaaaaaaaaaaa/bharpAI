"""
Test support: a fake LLM and case builders. Never calls Gemini.

The engine (engine.py) calls `call_with_retry(client, contents, config)` and reads
`.text`, `.function_calls` and `.candidates[0].content` from the reply.
FakeLLM stands in for that function and plays back a script of turns.

Tests should go through `run_payment` and `run_checkout` below instead of
calling the loop directly, so that only this file knows how the model is patched.
"""
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from google.genai import types

import agent
import checkout_trigger
import engine
from checkout_trigger import CheckoutCase, CheckoutSession
from models import RecoveryCase, Transaction


@dataclass
class Call:
    """One tool call the fake model asks for."""
    name: Any
    args: Any = field(default_factory=dict)   # may be None or anything: the model can send junk


@dataclass
class Turn:
    """One model reply: some reasoning text and zero or more tool calls."""
    calls: list[Call] = field(default_factory=list)
    text: str = ""


class FakeLLM:
    """
    Plays back `turns` in order. Once the script runs out it repeats the last
    turn if `repeat_last` is True (a model that never stops asking), otherwise
    it returns a turn with no tool calls (the model ends its turn).
    """

    def __init__(self, turns: list[Turn], repeat_last: bool = False):
        self.turns = turns
        self.repeat_last = repeat_last
        self.calls_made = 0
        self.contents_seen: list[Any] = []

    def __call__(self, client: Any, contents: Any, config: Any = None) -> Any:
        self.contents_seen.append(list(contents))
        index = self.calls_made
        self.calls_made += 1
        if index < len(self.turns):
            turn = self.turns[index]
        elif self.repeat_last and self.turns:
            turn = self.turns[-1]
        else:
            turn = Turn()
        function_calls = [
            SimpleNamespace(name=c.name, args=dict(c.args) if isinstance(c.args, dict) else c.args)
            for c in turn.calls
        ]
        return SimpleNamespace(
            text=turn.text,
            function_calls=function_calls,
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
        )


def make_payment_case(
    amount: float = 1000.0, gateway_response: str = "network_timeout", **fields: Any
) -> RecoveryCase:
    txn = Transaction("TESTTXN001", "CUSTTEST", amount, gateway_response)
    case = RecoveryCase(transaction=txn)
    for name, value in fields.items():
        # a field of the transaction (such as transaction_id) is set there, anything else on the case
        setattr(txn if hasattr(txn, name) else case, name, value)
    return case


def make_checkout_case(
    cart_value: float = 1000.0, drop_off_stage: str = "payment_details", **fields: Any
) -> CheckoutCase:
    session = CheckoutSession(
        session_id="TESTCART001",
        customer_id="CUSTTEST",
        cart_value=cart_value,
        drop_off_stage=drop_off_stage,
        device_type="mobile",
        minutes_since_dropoff=30,
    )
    case = CheckoutCase(session=session)
    for name, value in fields.items():
        # a field of the session (such as session_signal) is set there, anything else on the case
        setattr(session if hasattr(session, name) else case, name, value)
    return case


class ExecutorSpy:
    """Wraps the real simulated executor and records every call, so a test can prove
    an action did (or did not) reach the executor, not just check the final status."""

    def __init__(self, real: Any):
        self.real = real
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(args)
        return self.real(*args, **kwargs)

    @property
    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


def payment_spy() -> ExecutorSpy:
    return ExecutorSpy(agent.execute_tool)


def checkout_spy() -> ExecutorSpy:
    return ExecutorSpy(checkout_trigger.execute_checkout_action)


def run_payment(llm: FakeLLM, case: RecoveryCase, spy: ExecutorSpy | None = None) -> RecoveryCase:
    """Run the payment loop, with the old agent that lets the model choose, against the fake model (no real client)."""
    no_client: Any = None
    with patch.object(engine, "call_with_retry", llm):
        if spy is None:
            return agent.run_old_agent(no_client, case)
        with patch.object(agent, "execute_tool", spy):
            return agent.run_old_agent(no_client, case)


def run_checkout(llm: FakeLLM, case: CheckoutCase, spy: ExecutorSpy | None = None) -> CheckoutCase:
    """Run the checkout loop against the fake model (no real client is needed)."""
    no_client: Any = None
    with patch.object(engine, "call_with_retry", llm):
        if spy is None:
            return checkout_trigger.run_checkout_case(no_client, case)
        with patch.object(checkout_trigger, "execute_checkout_action", spy):
            return checkout_trigger.run_checkout_case(no_client, case)
