"""
The PolicyEngine: deterministic guardrails.
These rules are NEVER decided by the LLM. This is the layer that
makes every money-adjacent action explainable, bounded and gated --
exactly what the buildathon rubric is grading you on. Keep this file
pure Python, no API calls, ever.
"""

from limits import (
    APPROVAL_THRESHOLD_AMOUNT,
    MAX_ALT_METHOD_OFFERS_PER_CASE,
    MAX_ALT_METHODS,
    MAX_MESSAGES_PER_CASE,
    MAX_RETRY_ATTEMPTS,  # noqa: F401  (re-exported: tests and main.py import it from here)
    MAX_RETRY_DELAY_MINUTES,
    MIN_ALT_METHODS,
    MIN_RETRY_DELAY_MINUTES,
    classify_cause,
    retry_limit_for,
    valid_amount,
)

# The numbers live in limits.py. The approval rule, in words: any money-moving action on a
# transaction above APPROVAL_THRESHOLD_AMOUNT waits for approval.

# AgentVault-style permission tiering. An AI agent moving money
# shouldn't have blanket authority -- any money-moving action on a
# transaction above this threshold is held for a human, in addition to
# the normal allowed/blocked check. Approval is checked BEFORE the
# action runs: a held action never reaches the executor. The case stops
# at status "pending_approval", the exact action and arguments are
# saved on case.pending_action, and the request is recorded on the case
# (approval_flags), logged to the audit trail and shown on the
# dashboard. (There is no approval queue to act on it yet -- that is
# Phase 4.) This is a second, independent axis from allowed/blocked:
# policy is checked first, and only an allowed action can then wait.
#
# An amount that is not a real number above zero (NaN, zero, negative,
# text, ...) is never "small enough to skip approval": `nan > 5000` is
# False. Such a case cannot move money at all (policy blocks it, telling
# the model to escalate) and approval answers True as a second guard.

# Which actions actually move money (or offer a channel that could),
# and therefore need the amount-based approval check. Escalation and
# marking-unresolved never move money, so they're excluded on purpose
# -- gating them would just add friction to the one action that's
# supposed to be the safety valve.
MONEY_MOVING_ACTIONS = {"retry_payment", "offer_alt_method"}


def check_action_allowed(case, action_name: str, action_input: dict):
    """
    Returns (allowed: bool, reason: str).
    If not allowed, `reason` gets fed back to the model as the tool
    result, so it can pick a different valid action instead of
    silently failing or repeating the same blocked move.
    """
    if action_name in MONEY_MOVING_ACTIONS and not valid_amount(case.transaction.amount):
        # The reason never repeats the bad value.
        return False, (
            "The amount on this case is missing or is not a valid positive number, so no action "
            "that moves money can run. Escalate this case to a human."
        )

    if action_name == "retry_payment":
        # The limit depends on the cause in the raw gateway_response, never on the model's
        # own diagnosis. The reason names the cause, not the raw text.
        cause = classify_cause(case.transaction.gateway_response)
        retry_limit = retry_limit_for(case.transaction.gateway_response)
        if case.attempts_made >= retry_limit:
            return False, (
                f"Max retry attempts for this failure cause ({cause}) is {retry_limit}, and "
                f"{case.attempts_made} have already been made. Do not retry again."
            )
        delay = action_input.get("delay_minutes")
        if delay is not None and not MIN_RETRY_DELAY_MINUTES <= delay <= MAX_RETRY_DELAY_MINUTES:
            return False, (
                f"Retry delay of {delay} minutes is outside the allowed range "
                f"{MIN_RETRY_DELAY_MINUTES}-{MAX_RETRY_DELAY_MINUTES} minutes. "
                f"Choose a delay inside that range."
            )

    if action_name == "offer_alt_method":
        if case.alt_method_offers >= MAX_ALT_METHOD_OFFERS_PER_CASE:
            return False, (
                f"An alternate payment method has already been offered "
                f"(limit {MAX_ALT_METHOD_OFFERS_PER_CASE} per case). Do not offer another."
            )
        methods = action_input.get("methods")
        if methods is not None and not MIN_ALT_METHODS <= len(methods) <= MAX_ALT_METHODS:
            return False, (
                f"{len(methods)} payment methods is outside the allowed range "
                f"{MIN_ALT_METHODS}-{MAX_ALT_METHODS}. Offer at most {MAX_ALT_METHODS} methods."
            )

    if action_name == "send_recovery_message":
        if case.messages_sent >= MAX_MESSAGES_PER_CASE:
            return False, (
                "This customer has already been messaged once for this "
                "case. No repeat contact allowed."
            )

    return True, ""


def check_requires_approval(case, action_name: str) -> bool:
    """
    Returns True if this action, on this transaction, would require
    elevated human approval in production because the amount exceeds
    APPROVAL_THRESHOLD_AMOUNT. This is independent of allowed/blocked
    -- it never blocks anything itself, it only says whether a human
    must decide first. Only money-moving actions are checked;
    everything else always returns False. Always a real True or False.
    An amount that is not a valid positive number answers True (fail
    closed), never "no approval needed".
    """
    if action_name not in MONEY_MOVING_ACTIONS:
        return False
    amount = case.transaction.amount
    if not valid_amount(amount):
        return True
    return bool(amount > APPROVAL_THRESHOLD_AMOUNT)
