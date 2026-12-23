"""
Every limit in one place. Change a number here and nothing else.

These are plain numbers on purpose: no logic is hidden in a prompt, and the policy engine,
the argument schemas and the tool definitions sent to Gemini all read from this file.
Over-limit actions are rejected with a reason. A value is never reduced to fit.
"""
from decimal import Decimal, InvalidOperation

# ---- payment engine ---------------------------------------------------------------------
MAX_RETRY_ATTEMPTS = 3                  # the overall maximum, whatever the cause
MAX_MESSAGES_PER_CASE = 1
APPROVAL_THRESHOLD_AMOUNT = 5000        # rupees; money-moving actions above this wait for approval
# How many retries a case may have, by why the payment failed. The cause comes from the raw
# gateway_response (see classify_cause), never from the model's diagnosis. Anything not listed,
# including empty or unclear text, gets UNKNOWN_CAUSE_RETRY_LIMIT. The overall maximum still applies.
RETRY_LIMIT_BY_CAUSE = {
    "network_timeout": 3,
    "bank_server_error": 3,
    "insufficient_funds": 1,
    "card_declined": 1,
}
UNKNOWN_CAUSE = "unknown"
UNKNOWN_CAUSE_RETRY_LIMIT = 1
MIN_RETRY_DELAY_MINUTES = 1
MAX_RETRY_DELAY_MINUTES = 60
MAX_ALT_METHOD_OFFERS_PER_CASE = 1
MIN_ALT_METHODS = 1
MAX_ALT_METHODS = 3

# ---- checkout engine --------------------------------------------------------------------
MAX_REMINDERS_PER_SESSION = 1
MAX_DISCOUNTS_PER_SESSION = 1
DISCOUNT_VALUE_APPROVAL_THRESHOLD = 300.0   # rupees of discount above which approval is needed
MIN_DISCOUNT_PERCENT = 1
MAX_DISCOUNT_PERCENT = 15
MAX_DISCOUNT_VALUE_RUPEES = 750             # most discount (rupees) one session may be given
MAX_RETARGET_ADS_PER_SESSION = 1

# ---- text limits (argument validation, schemas.py) -----------------------------------------
MAX_REASON_LENGTH = 300     # escalation / close-out reasons
MAX_ERROR_LENGTH = 300      # length of the validation reason sent back to the model

# ---- case trail (trail.py) ---------------------------------------------------------------------
MAX_REASONING_LENGTH = 1000   # the model's reasoning per turn; longer text is cut and marked
MAX_SKIPPED_SAVED_PER_TURN = 3  # skipped calls saved one by one in a reply; the rest become ONE summary entry
MAX_TRAIL_NAME_LENGTH = 64    # an action name the model made up is cut to this

# ---- untrusted text (untrusted.py) -----------------------------------------------------------------
MAX_UNTRUSTED_TEXT_LENGTH = 200   # each outside text field, before it reaches the model; cut and marked if longer

# ---- customer messages (messages.py) -----------------------------------------------------------
SMS_MAX_SEPTETS = 160       # GSM-7 length of a filled-in SMS (some characters count as two)
MAX_FIELD_LENGTH = 40       # longest business name etc. allowed in a message
MAX_DIGIT_RUN = 5           # a run of 6 or more digits in a field is refused (could look like an OTP)
MAX_LINK_LENGTH = 200
DISCOUNT_CODE_LENGTH = 10   # random characters after "BH-"


def valid_amount(value: object) -> bool:
    """
    True only for a real, finite number above zero (int, float or Decimal; never True/False).
    NaN, infinity, zero, negatives, text, None and everything else are NOT valid amounts. Both
    policies use this before any money check, because comparisons like `nan > 5000` are False
    and would make a broken amount look small enough to skip approval.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return False
    try:
        number = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except InvalidOperation:
        return False
    return number.is_finite() and number > 0


def discount_value(cart_value: float, percent_off: int | float) -> Decimal:
    """Rupees given away, computed exactly (no float rounding). `repr` keeps the float's own digits."""
    return Decimal(repr(cart_value)) * Decimal(repr(percent_off)) / Decimal(100)


def classify_cause(gateway_response: object) -> str:
    """
    The failure cause for a raw gateway_response: a key of RETRY_LIMIT_BY_CAUSE, or UNKNOWN_CAUSE.
    Matches the whole text exactly, ignoring only letter case and spaces around it. It never looks
    for a cause inside longer text, so "card_declined network_timeout" is unknown. Policy and the
    reports in main.py both use this, so they cannot disagree.
    """
    if not isinstance(gateway_response, str) or not gateway_response.isascii():
        return UNKNOWN_CAUSE      # (non-ASCII look-alikes, such as the Kelvin sign, never match)
    cause = gateway_response.strip(" ").lower()
    return cause if cause in RETRY_LIMIT_BY_CAUSE else UNKNOWN_CAUSE


def retry_limit_for(gateway_response: object) -> int:
    """Most retries allowed for this gateway_response: the cause's limit, never above the overall maximum."""
    cause_limit = RETRY_LIMIT_BY_CAUSE.get(classify_cause(gateway_response), UNKNOWN_CAUSE_RETRY_LIMIT)
    return min(cause_limit, MAX_RETRY_ATTEMPTS)
