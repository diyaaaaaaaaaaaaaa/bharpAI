"""
Every limit in one place. Change a number here and nothing else.

These are plain numbers on purpose: no logic is hidden in a prompt, and the policy engine,
the argument schemas and the tool definitions sent to Gemini all read from this file.
Over-limit actions are rejected with a reason. A value is never reduced to fit.
"""
from decimal import Decimal

# ---- payment engine ---------------------------------------------------------------------
MAX_RETRY_ATTEMPTS = 3
MAX_MESSAGES_PER_CASE = 1
APPROVAL_THRESHOLD_AMOUNT = 5000        # rupees; money-moving actions above this wait for approval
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

# ---- customer messages (messages.py) -----------------------------------------------------------
SMS_MAX_SEPTETS = 160       # GSM-7 length of a filled-in SMS (some characters count as two)
MAX_FIELD_LENGTH = 40       # longest business name etc. allowed in a message
MAX_DIGIT_RUN = 5           # a run of 6 or more digits in a field is refused (could look like an OTP)
MAX_LINK_LENGTH = 200
DISCOUNT_CODE_LENGTH = 10   # random characters after "BH-"


def discount_value(cart_value: float, percent_off: int | float) -> Decimal:
    """Rupees given away, computed exactly (no float rounding). `repr` keeps the float's own digits."""
    return Decimal(repr(cart_value)) * Decimal(repr(percent_off)) / Decimal(100)
