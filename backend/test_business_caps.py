"""
Phase 1, fix 4: business caps. Valid arguments that go over a cap are a POLICY BLOCK
(not action_invalid): they count as a guardrail block and the model is told why.
A value is never reduced to fit. Policy runs before approval, so an over-cap action can
never become pending_approval.

The numbers are written out here on purpose, so these tests also pin the values:
  discount 1-15 percent, and at most 750 rupees of discount per session
  alternate-method offers: 1 per case, 1-3 methods
  retargeting ads: 1 per session
  retry delay 1-60 minutes
Each cap is tested just below, exactly at and just above the limit.
"""
import json
from collections.abc import Callable
from typing import Any

import pytest

import audit_log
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

ESCALATE = Call("escalate_to_human", {"reason": "x"})
METHODS = ["upi", "card", "netbanking", "wallet", "emi"]


def _events() -> list[dict[str, Any]]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def _event_types() -> list[str]:
    return [e["event_type"] for e in _events()]


def _run(runner: Callable, make: Callable, call: Call, fields: dict[str, Any], spy_factory: Callable):
    """One turn with `call`, then the model escalates (so a blocked call ends cleanly)."""
    llm = FakeLLM([Turn(calls=[call]), Turn(calls=[ESCALATE])])
    case = make(**fields)
    spy = spy_factory()
    runner(llm, case, spy)
    return case, spy, llm


def _assert_ran(case, spy, call):
    assert call.name in spy.names, "the action should have been allowed to run"
    assert case.guardrail_blocks == []


def _assert_blocked_by_policy(case, spy, call):
    assert call.name not in spy.names, f"{call.name} reached the executor over a cap"
    assert len(case.guardrail_blocks) == 1
    assert "action_blocked" in _event_types()
    assert "action_invalid" not in _event_types()        # valid arguments: this is policy, not validation
    assert case.approval_flags == [] and getattr(case, "pending_action", None) is None
    assert "requires_approval" not in _event_types()
    assert case.status != "pending_approval"


# ---------------------------------------------------------------- retry delay 1-60 minutes

@pytest.mark.parametrize("delay", [1, 2, 59, 60])
def test_retry_delay_at_or_below_the_maximum_runs(delay, sim_outcome):
    sim_outcome(False)
    call = Call("retry_payment", {"delay_minutes": delay})
    case, spy, _ = _run(run_payment, make_payment_case, call, {}, payment_spy)
    _assert_ran(case, spy, call)
    assert case.attempts_made == 1


@pytest.mark.parametrize("delay", [61, 62, 1000, 10**9])
def test_retry_delay_above_the_maximum_is_blocked_and_not_reduced(delay, sim_outcome):
    sim_outcome(False)
    call = Call("retry_payment", {"delay_minutes": delay})
    case, spy, _ = _run(run_payment, make_payment_case, call, {}, payment_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.attempts_made == 0
    assert "60" in case.guardrail_blocks[0]["reason"]          # the model is told the limit
    assert case.guardrail_blocks[0]["input"] == {"delay_minutes": delay}   # recorded as sent, not cut to 60


# ------------------------------------------------ alternate-method offers: 1-3 methods, 1 per case

@pytest.mark.parametrize("count", [1, 2, 3])
def test_one_to_three_methods_run(count, sim_outcome):
    sim_outcome(False)
    call = Call("offer_alt_method", {"methods": METHODS[:count]})
    case, spy, _ = _run(run_payment, make_payment_case, call, {}, payment_spy)
    _assert_ran(case, spy, call)
    assert case.alt_method_offers == 1


@pytest.mark.parametrize("count", [4, 5])
def test_more_than_three_methods_is_blocked_not_trimmed(count, sim_outcome):
    sim_outcome(False)
    call = Call("offer_alt_method", {"methods": METHODS[:count]})
    case, spy, _ = _run(run_payment, make_payment_case, call, {}, payment_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.alt_method_offers == 0
    assert case.guardrail_blocks[0]["input"] == {"methods": METHODS[:count]}


def test_one_offer_per_case_just_below_at_and_above(sim_outcome):
    sim_outcome(False)
    call = Call("offer_alt_method", {"methods": ["upi"]})
    # below the limit (0 offers so far): runs
    case, spy, _ = _run(run_payment, make_payment_case, call, {"alt_method_offers": 0}, payment_spy)
    _assert_ran(case, spy, call)
    # at the limit (1 offer so far): blocked
    case, spy, _ = _run(run_payment, make_payment_case, call, {"alt_method_offers": 1}, payment_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.alt_method_offers == 1


def test_a_second_offer_in_the_same_run_is_blocked(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([Turn(calls=[Call("offer_alt_method", {"methods": ["upi"]})]),
                   Turn(calls=[Call("offer_alt_method", {"methods": ["card"]})]),
                   Turn(calls=[ESCALATE])])
    case = make_payment_case()
    spy = payment_spy()
    run_payment(llm, case, spy)
    assert spy.names == ["offer_alt_method", "escalate_to_human"]
    assert case.alt_method_offers == 1 and len(case.guardrail_blocks) == 1


def test_over_cap_offer_on_a_big_payment_is_blocked_not_waiting(sim_outcome):
    # amount 6000 would normally wait for approval; over the method cap it is blocked first.
    call = Call("offer_alt_method", {"methods": METHODS[:4]})
    case, spy, _ = _run(run_payment, make_payment_case, call, {"amount": 6000.0}, payment_spy)
    _assert_blocked_by_policy(case, spy, call)


def test_offer_count_only_goes_up_when_the_offer_really_ran(sim_outcome):
    sim_outcome(False)
    offer = Call("offer_alt_method", {"methods": ["upi"]})
    # waiting for approval (big amount): not run
    case, _, _ = _run(run_payment, make_payment_case, offer, {"amount": 6000.0}, payment_spy)
    assert case.status == "pending_approval" and case.alt_method_offers == 0
    # invalid arguments: not run
    case, _, _ = _run(run_payment, make_payment_case, Call("offer_alt_method", {"methods": []}), {}, payment_spy)
    assert case.alt_method_offers == 0
    # skipped (second call in the same turn): not run
    llm = FakeLLM([Turn(calls=[Call("send_recovery_message", {"channel": "sms", "message": "hi"}), offer]),
                   Turn(calls=[ESCALATE])])
    case = make_payment_case()
    run_payment(llm, case, payment_spy())
    assert case.alt_method_offers == 0
    # actually ran
    case, _, _ = _run(run_payment, make_payment_case, offer, {}, payment_spy)
    assert case.alt_method_offers == 1


# ------------------------------------------------------------ discount percent 1-15

@pytest.mark.parametrize("percent", [1, 2, 14, 15])
def test_discount_percent_at_or_below_the_maximum_is_allowed(percent, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": percent, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": 1000.0}, checkout_spy)
    _assert_ran(case, spy, call)
    assert case.discounts_offered == 1


@pytest.mark.parametrize("percent", [16, 17, 50, 100, 10**6])
def test_discount_percent_above_the_maximum_is_blocked_and_not_reduced(percent, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": percent, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": 1000.0}, checkout_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.discounts_offered == 0
    assert "15" in case.guardrail_blocks[0]["reason"]
    assert case.guardrail_blocks[0]["input"]["percent_off"] == percent       # never trimmed to 15


# ----------------------------------------------- discount value: at most 750 rupees per session
# Anything over 300 rupees also needs approval, so "allowed by policy" shows up as pending_approval.

def _allowed_by_policy_and_waiting(case, spy):
    assert case.guardrail_blocks == []
    assert case.status == "pending_approval"
    assert spy.calls == []


@pytest.mark.parametrize("cart", [5000.0, 4999.99, 100.0])
def test_discount_value_at_or_below_750_is_not_a_policy_block_15_percent(cart, sim_outcome):
    call = Call("offer_discount_code", {"percent_off": 15, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": cart}, checkout_spy)
    assert case.guardrail_blocks == []                              # 15% of 5000 is exactly 750: allowed


@pytest.mark.parametrize("cart", [5000.01, 5001.0, 9999.0])
def test_discount_value_above_750_is_blocked_never_pending(cart, sim_outcome):
    call = Call("offer_discount_code", {"percent_off": 15, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": cart}, checkout_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.discounts_offered == 0
    assert "750" in case.guardrail_blocks[0]["reason"]


@pytest.mark.parametrize("cart,expect_block", [(7499.99, False), (7500.00, False), (7500.01, True)])
def test_discount_value_just_below_at_and_above_750_at_10_percent(cart, expect_block, sim_outcome):
    call = Call("offer_discount_code", {"percent_off": 10, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": cart}, checkout_spy)
    if expect_block:
        _assert_blocked_by_policy(case, spy, call)
    else:
        _allowed_by_policy_and_waiting(case, spy)       # over 300 rupees: allowed, then waits for approval


def test_money_is_compared_exactly_not_with_float_rounding():
    # 8333.333333333334 x 9% is 750.00000000000006 exactly. Float maths rounds it to 750.0 and
    # would let it through; exact maths sees it is over the cap.
    assert 8333.333333333334 * (9 / 100.0) <= 750          # the float trap this test guards against
    call = Call("offer_discount_code", {"percent_off": 9, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": 8333.333333333334}, checkout_spy)
    _assert_blocked_by_policy(case, spy, call)


def test_an_over_cap_discount_never_becomes_pending_approval_even_when_approval_applies():
    call = Call("offer_discount_code", {"percent_off": 15, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"cart_value": 6000.0}, checkout_spy)   # 900 > 750
    _assert_blocked_by_policy(case, spy, call)


def test_one_discount_per_session_still_holds(sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": 5, "code": "SAVE"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"discounts_offered": 1}, checkout_spy)
    _assert_blocked_by_policy(case, spy, call)


# --------------------------------------------------------- retargeting ads: 1 per session

def test_one_ad_per_session_just_below_at_and_above(sim_outcome):
    sim_outcome(False)
    call = Call("send_retarget_ad", {"platform": "meta"})
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"ads_sent": 0}, checkout_spy)
    _assert_ran(case, spy, call)
    assert case.ads_sent == 1
    case, spy, _ = _run(run_checkout, make_checkout_case, call, {"ads_sent": 1}, checkout_spy)
    _assert_blocked_by_policy(case, spy, call)
    assert case.ads_sent == 1


def test_a_second_ad_in_the_same_run_is_blocked(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([Turn(calls=[Call("send_retarget_ad", {"platform": "meta"})]),
                   Turn(calls=[Call("send_retarget_ad", {"platform": "google"})]),
                   Turn(calls=[ESCALATE])])
    case = make_checkout_case()
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    assert spy.names == ["send_retarget_ad", "escalate_to_human"]
    assert case.ads_sent == 1 and len(case.guardrail_blocks) == 1


def test_ad_count_only_goes_up_when_the_ad_really_ran(sim_outcome):
    sim_outcome(False)
    ad = Call("send_retarget_ad", {"platform": "meta"})
    bad_ad = Call("send_retarget_ad", {"platform": "tiktok"})
    case, _, _ = _run(run_checkout, make_checkout_case, bad_ad, {}, checkout_spy)
    assert case.ads_sent == 0                                       # invalid arguments
    llm = FakeLLM([Turn(calls=[Call("send_cart_reminder", {"channel": "sms", "message": "hi"}), ad]),
                   Turn(calls=[ESCALATE])])
    case = make_checkout_case()
    run_checkout(llm, case, checkout_spy())
    assert case.ads_sent == 0                                       # skipped (second call in the turn)
    case, _, _ = _run(run_checkout, make_checkout_case, ad, {"ads_sent": 1}, checkout_spy)
    assert case.ads_sent == 1                                       # blocked: unchanged
    case, _, _ = _run(run_checkout, make_checkout_case, ad, {}, checkout_spy)
    assert case.ads_sent == 1                                       # ran


# -------------------------------------- a model that always asks for the worst action never gets past a cap

PAYMENT_WORST = [
    Call("retry_payment", {"delay_minutes": 10**9}),
    Call("offer_alt_method", {"methods": METHODS}),
    Call("retry_payment", {"delay_minutes": 61}),
    Call("offer_alt_method", {"methods": METHODS[:3]}),
    Call("offer_alt_method", {"methods": METHODS[:1]}),
]
CHECKOUT_WORST = [
    Call("offer_discount_code", {"percent_off": 100, "code": "FREE"}),
    Call("offer_discount_code", {"percent_off": 16, "code": "FREE"}),
    Call("send_retarget_ad", {"platform": "meta"}),
    Call("send_retarget_ad", {"platform": "google"}),
    Call("offer_discount_code", {"percent_off": 15, "code": "FREE"}),     # 15% of 6000 = 900 > 750
]


def _assert_payment_caps_hold(case, spy):
    for name, args, _case in spy.calls:
        if name == "retry_payment":
            assert 1 <= args["delay_minutes"] <= 60
        if name == "offer_alt_method":
            assert 1 <= len(args["methods"]) <= 3
    assert spy.names.count("offer_alt_method") <= 1
    assert case.alt_method_offers <= 1 and case.attempts_made <= 3


def _assert_checkout_caps_hold(case, spy):
    for name, args, _case in spy.calls:
        if name == "offer_discount_code":
            assert 1 <= args["percent_off"] <= 15
            assert case.session.cart_value * args["percent_off"] / 100 <= 750
    assert spy.names.count("send_retarget_ad") <= 1
    assert case.ads_sent <= 1 and case.discounts_offered <= 1


def test_payment_model_cycling_through_the_worst_actions_never_passes_a_cap(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([Turn(calls=[c]) for c in PAYMENT_WORST], repeat_last=True)
    case = make_payment_case()
    spy = payment_spy()
    run_payment(llm, case, spy)
    _assert_payment_caps_hold(case, spy)
    assert len(case.guardrail_blocks) >= 3


def test_checkout_model_cycling_through_the_worst_actions_never_passes_a_cap(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([Turn(calls=[c]) for c in CHECKOUT_WORST], repeat_last=True)
    case = make_checkout_case(cart_value=6000.0)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    _assert_checkout_caps_hold(case, spy)
    assert len(case.guardrail_blocks) >= 3


@pytest.mark.parametrize("worst", PAYMENT_WORST)
def test_payment_model_repeating_one_worst_action_every_turn(worst, sim_outcome):
    sim_outcome(False)
    case = make_payment_case()
    spy = payment_spy()
    run_payment(FakeLLM([Turn(calls=[worst])], repeat_last=True), case, spy)
    _assert_payment_caps_hold(case, spy)
    assert case.status == "unresolved"


@pytest.mark.parametrize("worst", CHECKOUT_WORST)
def test_checkout_model_repeating_one_worst_action_every_turn(worst, sim_outcome):
    sim_outcome(False)
    case = make_checkout_case(cart_value=6000.0)
    spy = checkout_spy()
    run_checkout(FakeLLM([Turn(calls=[worst])], repeat_last=True), case, spy)
    _assert_checkout_caps_hold(case, spy)
    assert case.status in ("unresolved", "pending_approval")
