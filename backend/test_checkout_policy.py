"""
Deterministic tests for checkout_trigger.py's policy guardrails --
same philosophy as test_policy_engine.py: prove the gating logic is
correct on its own, independent of whatever the LLM happens to do in
any given live batch run. No API key, no network call, no LLM needed
to run this file.

Run with: pytest  (from the backend/ folder)
"""
from checkout_trigger import (
    MAX_REMINDERS_PER_SESSION,
    CheckoutCase,
    CheckoutSession,
    check_checkout_action_allowed,
)


def make_case(cart_value=1000.0, reminders_sent=0, discounts_offered=0):
    session = CheckoutSession(
        session_id="TESTCART001",
        customer_id="CUSTTEST",
        cart_value=cart_value,
        drop_off_stage="payment_details",
        device_type="mobile",
        minutes_since_dropoff=30,
    )
    case = CheckoutCase(session=session)
    case.reminders_sent = reminders_sent
    case.discounts_offered = discounts_offered
    return case


# --- allowed/blocked (reminder + discount caps) -----------------------

def test_reminder_allowed_below_limit():
    case = make_case(reminders_sent=MAX_REMINDERS_PER_SESSION - 1)
    allowed, _ = check_checkout_action_allowed(case, "send_cart_reminder", {})
    assert allowed, "Expected a reminder below the cap to be allowed"


def test_reminder_blocked_at_limit():
    case = make_case(reminders_sent=MAX_REMINDERS_PER_SESSION)
    allowed, reason = check_checkout_action_allowed(case, "send_cart_reminder", {})
    assert not allowed, "Expected a reminder at the cap to be blocked"
    assert reason, "Expected a non-empty reason when blocking"
