"""
Runs the baselines (rules in baseline_rules.py) through the REAL engine.

A scripted stand-in replaces only the model. Validation, policy, approval, caps, one action per
turn and the 5-turn limit are the engine's own, the same as for the agent. Never builds a Gemini
client. The audit log is silenced here (it would write a file and print for every action).
"""
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from google.genai import types

import baseline_rules
import engine
import sim
from agent import PAYMENT_TRIGGER
from checkout_trigger import CHECKOUT_TRIGGER, CheckoutCase, CheckoutSession
from models import RecoveryCase, Transaction


class ScriptedClient:
    """Answers like the model would: one action per turn, chosen only from what a model can see."""

    def __init__(self, kind: str, strategy: str):
        self.kind = kind
        self.strategy = strategy
        self.proposals: list[tuple[str, dict, int]] = []     # (action, arguments, turn index)

    def generate(self, contents: list[Any]) -> Any:
        first_message = contents[0].parts[0].text
        replies = [
            part.function_response.response
            for content in contents[1:] if content.role == "user"
            for part in content.parts if part.function_response is not None
        ]
        name, args = baseline_rules.next_action(self.kind, self.strategy, first_message, replies)
        self.proposals.append((name, args, len(replies)))
        return SimpleNamespace(
            text="",
            function_calls=[SimpleNamespace(name=name, args=dict(args))],
            candidates=[SimpleNamespace(content=types.Content(
                role="model", parts=[types.Part.from_function_call(name=name, args=dict(args))]))],
        )


def _no_log(*_args: Any, **_kwargs: Any) -> None:
    return None


def run_case(kind: str, strategy: str, case: Any) -> ScriptedClient:
    """Run one case to the end. The case is changed in place; the scripted client (with its proposals) is returned."""
    trigger = {"payment": PAYMENT_TRIGGER, "checkout": CHECKOUT_TRIGGER}[kind]
    client = ScriptedClient(kind, strategy)

    def ask(_client: Any, contents: list[Any], _config: Any) -> Any:
        return client.generate(contents)

    with patch.object(engine, "call_with_retry", ask), patch.object(engine, "log_event", _no_log):
        engine.run(trigger, client, case)    # type: ignore[arg-type]
    return client


def build_cases(kind: str, rows: list[dict]) -> list[Any]:
    if kind == "payment":
        return [RecoveryCase(Transaction(**row)) for row in rows]
    if kind == "checkout":
        return [CheckoutCase(CheckoutSession(**row)) for row in rows]
    raise ValueError(f"unknown kind {kind!r}")


def run_batch(
    kind: str, strategy: str, rows: list[dict], seed: int, clients_out: list[ScriptedClient] | None = None
) -> list[Any]:
    """Run every row with the seeded simulation (same seed, same luck for the same action)."""
    cases = build_cases(kind, rows)
    with sim.seeded(seed):
        for case in cases:
            client = run_case(kind, strategy, case)
            if clients_out is not None:
                clients_out.append(client)
    return cases


def resolved_count(kind: str, strategy: str, rows: list[dict], seed: int) -> int:
    return sum(case.status == "resolved" for case in run_batch(kind, strategy, rows, seed))


