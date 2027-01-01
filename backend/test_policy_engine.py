"""
Proves the guardrails actually work, independent of whether the LLM
ever happens to trigger them in a given batch run. This is
better evidence than a live example: it
shows the mechanism is correct by construction, not by luck.

Run with: pytest  (from the backend/ folder)
"""
from models import RecoveryCase, Transaction
from policy_engine import (
    MAX_MESSAGES_PER_CASE,
    check_action_allowed,
)


def make_case(attempts_made=0, messages_sent=0, amount=1000.0, gateway_response="network_timeout"):
    txn = Transaction("TEST001", "CUSTTEST", amount, gateway_response)
    case = RecoveryCase(transaction=txn)
    case.attempts_made = attempts_made
    case.messages_sent = messages_sent
    return case


def test_message_allowed_first_time():
    case = make_case(messages_sent=0)
    allowed, _ = check_action_allowed(case, "send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
    assert allowed, "Expected the first message to be allowed"


def test_message_blocked_second_time():
    case = make_case(messages_sent=MAX_MESSAGES_PER_CASE)
    message = {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}
    allowed, reason = check_action_allowed(case, "send_recovery_message", message)
    assert not allowed, "Expected a second message to be BLOCKED, but it was allowed"
    assert reason
