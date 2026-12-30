"""
Razorpay's error reasons and our clear failure codes.

Only a reason that Razorpay documents, matched exactly, and that means the same as one of our codes is in the table.
Every other reason goes to the AI as a messy message, together with Razorpay's description. The messy text always has a
colon, so it can never look like a clear code to limits.classify_cause.

Source: https://razorpay.com/docs/errors/payments/list and https://razorpay.com/docs/errors/payments/cards,
read on 2026-12-30. The meaning of our codes is in new_prompts.py.
"""
CODE_FOR_REASON = {
    # not enough money or credit
    "insufficient_funds": "insufficient_funds",
    "credit_limit_exceeded": "insufficient_funds",
    # the card or its bank refused it: declined, expired, blocked, or wrong card details
    "card_declined": "card_declined",
    "card_expired": "card_declined",
    "debit_instrument_blocked": "card_declined",
    "debit_instrument_inactive": "card_declined",
    "card_number_invalid": "card_declined",
    "incorrect_card_details": "card_declined",
    "incorrect_card_expiry_date": "card_declined",
    "incorrect_cvv": "card_declined",
    # the system of the bank, the card issuer or the gateway was down or broken
    "bank_technical_error": "bank_server_error",
    "bank_not_available": "bank_server_error",
    "bank_cutoff_in_progress": "bank_server_error",
    "issuer_technical_error": "bank_server_error",
    "gateway_technical_error": "bank_server_error",
    # the request itself timed out. (payment_timed_out is not here: it can also mean that the customer was too slow)
    "request_timed_out": "network_timeout",
}


def gateway_text(reason: str | None, description: str | None) -> str:
    """What the case gets as the answer of the gateway: a clear code, or a messy text for the AI."""
    if reason in CODE_FOR_REASON:
        return CODE_FOR_REASON[reason]
    return f"{reason or 'no reason given'}: {description or 'no description'}"
