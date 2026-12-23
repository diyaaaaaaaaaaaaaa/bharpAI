"""limits.py is the one place for every limit. These pin each value, so changing one is a deliberate edit."""
from decimal import Decimal

import limits


def test_existing_values_are_unchanged():
    assert limits.MAX_RETRY_ATTEMPTS == 3
    assert limits.MAX_MESSAGES_PER_CASE == 1
    assert limits.APPROVAL_THRESHOLD_AMOUNT == 5000
    assert limits.MAX_REMINDERS_PER_SESSION == 1
    assert limits.MAX_DISCOUNTS_PER_SESSION == 1
    assert limits.DISCOUNT_VALUE_APPROVAL_THRESHOLD == 300.0
    assert limits.MAX_REASON_LENGTH == 300
    # MAX_TEXT_LENGTH (500) and MAX_CODE_LENGTH (32) are gone on purpose: the model no longer sends text or codes
    assert not hasattr(limits, "MAX_TEXT_LENGTH") and not hasattr(limits, "MAX_CODE_LENGTH")


def test_new_caps():
    assert (limits.MIN_DISCOUNT_PERCENT, limits.MAX_DISCOUNT_PERCENT) == (1, 15)
    assert limits.MAX_DISCOUNT_VALUE_RUPEES == 750
    assert limits.MAX_ALT_METHOD_OFFERS_PER_CASE == 1
    assert (limits.MIN_ALT_METHODS, limits.MAX_ALT_METHODS) == (1, 3)
    assert limits.MAX_RETARGET_ADS_PER_SESSION == 1
    assert (limits.MIN_RETRY_DELAY_MINUTES, limits.MAX_RETRY_DELAY_MINUTES) == (1, 60)


def test_discount_value_is_exact():
    assert limits.discount_value(5000.0, 15) == Decimal("750")
    assert limits.discount_value(7500.01, 10) == Decimal("750.001")
    assert limits.discount_value(8333.333333333334, 9) > Decimal("750")
    assert 8333.333333333334 * (9 / 100.0) <= 750           # float maths gets this one wrong


def test_the_modules_still_expose_their_old_names():
    import checkout_trigger
    import policy_engine

    assert policy_engine.MAX_RETRY_ATTEMPTS == limits.MAX_RETRY_ATTEMPTS
    assert policy_engine.MAX_MESSAGES_PER_CASE == limits.MAX_MESSAGES_PER_CASE
    assert policy_engine.APPROVAL_THRESHOLD_AMOUNT == limits.APPROVAL_THRESHOLD_AMOUNT
    assert checkout_trigger.MAX_REMINDERS_PER_SESSION == limits.MAX_REMINDERS_PER_SESSION
    assert checkout_trigger.MAX_DISCOUNTS_PER_SESSION == limits.MAX_DISCOUNTS_PER_SESSION
    assert checkout_trigger.DISCOUNT_VALUE_APPROVAL_THRESHOLD == limits.DISCOUNT_VALUE_APPROVAL_THRESHOLD


def test_message_and_code_limits():
    assert limits.SMS_MAX_SEPTETS == 160
    assert limits.MAX_FIELD_LENGTH == 40
    assert limits.MAX_DIGIT_RUN == 5            # a run of 6 or more digits in a field is refused
    assert limits.MAX_LINK_LENGTH == 200
    assert limits.DISCOUNT_CODE_LENGTH == 10
