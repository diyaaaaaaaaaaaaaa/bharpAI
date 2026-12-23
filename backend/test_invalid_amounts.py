"""
Safety fix: an invalid amount or cart value must never skip approval.

`NaN > 5000` is False, so a NaN amount used to look "small" and skip approval. A zero or
negative amount looked small too, and a text amount crashed the approval check. For checkout, a
negative cart value made a negative discount that passed every limit.

Rules proven here, for both agents:
- an action that moves (or gives away) money is BLOCKED when the amount is not a finite number
  above zero, with a reason that tells the model to escalate and never repeats the bad value;
- the approval rule fails closed (it answers True), so approval can never be skipped;
- escalating or closing the case is still allowed, so the case can end safely;
- nothing money-moving ever reaches the executor;
- normal amounts behave exactly as before.
"""
from decimal import Decimal
from typing import Any

import pytest

from checkout_trigger import check_checkout_action_allowed, check_checkout_requires_approval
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
from limits import APPROVAL_THRESHOLD_AMOUNT
from policy_engine import check_action_allowed, check_requires_approval

BAD_AMOUNTS: list[Any] = [
    float("nan"), float("inf"), float("-inf"), 0, 0.0, -0.0, -1, -0.01, -1000.0, 1e-400,
    "1000", "abc", "", "nan", None, True, False, [], [1000], {}, (5,), b"5", Decimal("NaN"), Decimal("-5"), Decimal(0),
]
IDS = [repr(v)[:18] for v in BAD_AMOUNTS]

RETRY = {"delay_minutes": 5}
ALT = {"methods": ["upi"]}
DISCOUNT = {"percent_off": 10}
SAFE_TO_CLOSE = {"reason": "needs a person"}


# ---- payment ------------------------------------------------------------------------------

@pytest.mark.parametrize("amount", BAD_AMOUNTS, ids=IDS)
@pytest.mark.parametrize("name, args", [("retry_payment", RETRY), ("offer_alt_method", ALT)])
def test_payment_money_moving_actions_are_blocked_for_an_invalid_amount(amount, name, args):
    case = make_payment_case(amount=amount)
    allowed, reason = check_action_allowed(case, name, args)
    assert allowed is False
    assert "escalate" in reason.lower()


@pytest.mark.parametrize("amount", BAD_AMOUNTS, ids=IDS)
@pytest.mark.parametrize("name", ["retry_payment", "offer_alt_method"])
def test_payment_approval_fails_closed_for_an_invalid_amount(amount, name):
    assert check_requires_approval(make_payment_case(amount=amount), name) is True


@pytest.mark.parametrize("amount", BAD_AMOUNTS, ids=IDS)
@pytest.mark.parametrize("name", ["escalate_to_human", "mark_unresolved"])
def test_payment_closing_actions_are_still_allowed_and_never_need_approval(amount, name):
    case = make_payment_case(amount=amount)
    assert check_action_allowed(case, name, SAFE_TO_CLOSE) == (True, "")
    assert check_requires_approval(case, name) is False


@pytest.mark.parametrize("amount", BAD_AMOUNTS, ids=IDS)
def test_payment_nothing_money_moving_reaches_the_executor_and_the_case_can_escalate(amount, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([
        Turn(calls=[Call("retry_payment", RETRY)]),
        Turn(calls=[Call("offer_alt_method", ALT)]),
        Turn(calls=[Call("escalate_to_human", SAFE_TO_CLOSE)]),
    ])
    case = make_payment_case(amount=amount)
    spy = payment_spy()
    run_payment(llm, case, spy)
    assert spy.names == ["escalate_to_human"]
    assert case.status == "escalated"
    assert case.attempts_made == 0 and case.alt_method_offers == 0
    assert len(case.guardrail_blocks) == 2 and case.pending_action is None


@pytest.mark.parametrize("amount, needs", [
    (0.01, False), (1, False), (1000.0, False), (APPROVAL_THRESHOLD_AMOUNT, False),
    (APPROVAL_THRESHOLD_AMOUNT + 0.01, True), (9000.0, True), (1e9, True), (Decimal("5000.01"), True),
])
def test_payment_normal_amounts_behave_as_before(amount, needs):
    case = make_payment_case(amount=amount)
    assert check_action_allowed(case, "retry_payment", RETRY) == (True, "")
    assert check_requires_approval(case, "retry_payment") is needs


# ---- checkout -----------------------------------------------------------------------------

@pytest.mark.parametrize("value", BAD_AMOUNTS, ids=IDS)
def test_checkout_a_discount_is_blocked_for_an_invalid_cart_value(value):
    case = make_checkout_case(cart_value=value)
    allowed, reason = check_checkout_action_allowed(case, "offer_discount_code", DISCOUNT)
    assert allowed is False
    assert "escalate" in reason.lower()


@pytest.mark.parametrize("value", BAD_AMOUNTS, ids=IDS)
def test_checkout_approval_fails_closed_for_an_invalid_cart_value(value):
    case = make_checkout_case(cart_value=value)
    assert check_checkout_requires_approval(case, "offer_discount_code", DISCOUNT) is True


@pytest.mark.parametrize("value", BAD_AMOUNTS, ids=IDS)
@pytest.mark.parametrize("name, args", [
    ("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"}),
    ("send_retarget_ad", {"platform": "meta"}),
    ("escalate_to_human", SAFE_TO_CLOSE),
    ("mark_unresolved", SAFE_TO_CLOSE),
])
def test_checkout_actions_that_give_away_no_money_are_not_blocked_or_held(value, name, args):
    case = make_checkout_case(cart_value=value)
    assert check_checkout_action_allowed(case, name, args) == (True, "")
    assert check_checkout_requires_approval(case, name, args) is False


@pytest.mark.parametrize("value", BAD_AMOUNTS, ids=IDS)
def test_checkout_a_discount_never_reaches_the_executor_and_the_case_can_escalate(value, sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([
        Turn(calls=[Call("offer_discount_code", DISCOUNT)]),
        Turn(calls=[Call("escalate_to_human", SAFE_TO_CLOSE)]),
    ])
    case = make_checkout_case(cart_value=value)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    assert spy.names == ["escalate_to_human"]
    assert case.status == "escalated"
    assert case.discounts_offered == 0 and case.pending_action is None and len(case.guardrail_blocks) == 1


@pytest.mark.parametrize("value, pct, blocked, needs", [
    (1000.0, 10, False, False),       # discount 100: fine
    (4000.0, 10, False, True),        # discount 400: needs approval
    (3000.0, 10, False, False),       # discount exactly 300: no approval
    (3000.01, 10, False, True),       # just above 300
    (5000.0, 15, False, True),        # discount exactly 750: allowed, needs approval
    (5001.0, 15, True, True),         # above 750: blocked by the cap
    (0.01, 1, False, False),
])
def test_checkout_normal_cart_values_behave_as_before(value, pct, blocked, needs):
    case = make_checkout_case(cart_value=value)
    args = {"percent_off": pct}
    allowed, _ = check_checkout_action_allowed(case, "offer_discount_code", args)
    assert allowed is (not blocked)
    assert check_checkout_requires_approval(case, "offer_discount_code", args) is needs


# ---- the reason never repeats the bad value ---------------------------------------------------

def test_the_reason_is_the_same_whatever_the_bad_value_so_it_cannot_repeat_it():
    payment = {check_action_allowed(make_payment_case(amount=v), name, args)[1]
               for v in BAD_AMOUNTS for name, args in (("retry_payment", RETRY), ("offer_alt_method", ALT))}
    checkout = {check_checkout_action_allowed(make_checkout_case(cart_value=v), "offer_discount_code", DISCOUNT)[1]
                for v in BAD_AMOUNTS}
    assert len(payment) == 1 and len(checkout) == 1
