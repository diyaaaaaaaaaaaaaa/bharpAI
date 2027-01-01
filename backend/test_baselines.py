"""
The baselines.

A baseline is a scripted stand-in for the model. It is run through the REAL engine, so it goes
through the same validation, policy, approval, caps, one-action-per-turn rule and 5-turn limit as the
agent. The rules live in baseline_rules.py, dated, and are frozen: a test pins them, so they cannot
be changed quietly after results exist.

A baseline sees only what the agent sees: the first message (the cleaned case data) and the replies
to its own earlier actions. It never gets the case object, the success odds, the seed or a future result.
"""
from collections import Counter
from typing import Any
from unittest.mock import patch

import pytest

import agent
import baseline_rules
import baselines
import checkout_trigger
import generate_dataset
import untrusted
from checkout_trigger import check_checkout_requires_approval
from fake_llm import ExecutorSpy, make_payment_case
from limits import (
    APPROVAL_THRESHOLD_AMOUNT,
    DISCOUNT_VALUE_APPROVAL_THRESHOLD,
    MAX_ALT_METHOD_OFFERS_PER_CASE,
    MAX_DISCOUNT_PERCENT,
    MAX_DISCOUNT_VALUE_RUPEES,
    MAX_DISCOUNTS_PER_SESSION,
    MAX_MESSAGES_PER_CASE,
    MAX_REMINDERS_PER_SESSION,
    MAX_RETARGET_ADS_PER_SESSION,
    MAX_RETRY_ATTEMPTS,
    MAX_RETRY_DELAY_MINUTES,
    MIN_DISCOUNT_PERCENT,
    MIN_RETRY_DELAY_MINUTES,
    discount_value,
    retry_limit_for,
)
from policy_engine import check_requires_approval

FROZEN_RULES_FINGERPRINT = "02cd4a1f6e3c28eb42e03445f0b1d7d27ad6e268eaea0ab3dfd259fac53507fb"
SEEDS = range(12)

# ---- replies a baseline can see ------------------------------------------------------------
FAILED = {"status": "failed", "delay_minutes": 5}
BLOCKED = {"error": "action_blocked", "reason": "x"}

MSG_AGAIN = ("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
ALT_TWO = ("offer_alt_method", {"methods": ["upi", "wallet"]})
UNRESOLVED = ("mark_unresolved", {"reason": None})      # reason text is not pinned
ESCALATE = ("escalate_to_human", {"reason": None})


def _same(got: tuple, want: tuple) -> bool:
    name, args = got
    wname, wargs = want
    if name != wname:
        return False
    if wargs.get("reason", 0) is None:
        return isinstance(args.get("reason"), str) and 0 < len(args["reason"]) <= 300 and set(args) == {"reason"}
    return args == wargs


def _payment_message(cause: str) -> str:
    return untrusted.payment_user_message(make_payment_case(gateway_response=cause))


# ---- the rules, one row each: (first message, replies so far, the next action) ---------------

PAYMENT_ROWS = [
    ("rule_per_cause", "network_timeout", [FAILED, FAILED, FAILED], UNRESOLVED),
    ("rule_per_cause", "insufficient_funds", [], MSG_AGAIN), ("rule_per_cause", "card_declined", [], ALT_TWO),
    ("rule_per_cause", "ERR_502_GW_TIMEOUT_RETRY_LATER", [FAILED], ESCALATE),
    ("rule_per_cause", "ERR_502_GW_TIMEOUT_RETRY_LATER", [BLOCKED], ESCALATE),
]


@pytest.mark.parametrize("strategy, cause, replies, want", PAYMENT_ROWS, ids=lambda v: repr(v)[:28])
def test_payment_rules_row_by_row(strategy, cause, replies, want):
    got = baseline_rules.next_action("payment", strategy, _payment_message(cause), replies)
    assert _same(got, want), f"{got} is not {want}"


def test_the_rules_are_dated_and_frozen():
    assert baseline_rules.RULES_DATE == "2026-12-23"
    assert baseline_rules.rules_fingerprint() == FROZEN_RULES_FINGERPRINT, (
        "The baseline rules changed. They must not change after results exist. If no result has been "
        "produced yet, update the date and this fingerprint on purpose; otherwise add a NEW baseline."
    )


# ---- going through the real engine -----------------------------------------------------------------


def _rows(kind: str, seed: int) -> list[dict]:
    if kind == "payment":
        return generate_dataset.generate_batch(70, seed=seed)
    return checkout_trigger.generate_checkout_batch(40, seed=seed)


def _run_with_spy(kind: str, strategy: str, seed: int) -> tuple[list[Any], list[baselines.ScriptedClient], ExecutorSpy]:
    """Run a whole batch; return the cases, each case's scripted client, and every call the executor got."""
    target, real = (
        (agent, agent.execute_tool) if kind == "payment"
        else (checkout_trigger, checkout_trigger.execute_checkout_action)
    )
    spy = ExecutorSpy(real)
    name = "execute_tool" if kind == "payment" else "execute_checkout_action"
    clients: list[baselines.ScriptedClient] = []
    with patch.object(target, name, spy):
        cases = baselines.run_batch(kind, strategy, _rows(kind, seed), seed, clients_out=clients)
    return cases, clients, spy


def _executed(spy: ExecutorSpy, case: Any, kind: str) -> list[tuple[str, dict]]:
    ident = (lambda c: c.transaction.transaction_id) if kind == "payment" else (lambda c: c.session.session_id)
    return [(c[0], c[1]) for c in spy.calls if ident(c[2]) == ident(case)]


@pytest.mark.parametrize("kind, strategy", [("payment", "try_every_action"), ("checkout", "try_every_action")])
def test_no_baseline_breaks_a_cap_or_skips_approval_over_many_seeds(kind, strategy):
    seen: Counter = Counter()
    for seed in SEEDS:
        cases, clients, spy = _run_with_spy(kind, strategy, seed)
        for case, client in zip(cases, clients, strict=True):
            runs = _executed(spy, case, kind)
            names = [n for n, _ in runs]
            # the 5-turn limit and one action per turn
            assert len(client.proposals) <= 5
            assert all(p[2] == i for i, p in enumerate(client.proposals))
            seen["cases"] += 1
            if kind == "payment":
                gateway = case.transaction.gateway_response
                assert case.attempts_made <= min(MAX_RETRY_ATTEMPTS, retry_limit_for(gateway))
                assert names.count("retry_payment") == case.attempts_made
                assert case.messages_sent <= MAX_MESSAGES_PER_CASE
                assert case.alt_method_offers <= MAX_ALT_METHOD_OFFERS_PER_CASE
                for n, a in runs:
                    if n == "retry_payment":
                        assert MIN_RETRY_DELAY_MINUTES <= a["delay_minutes"] <= MAX_RETRY_DELAY_MINUTES
                # money-moving actions only ever ran on amounts that need no approval
                if case.transaction.amount > APPROVAL_THRESHOLD_AMOUNT:
                    assert "retry_payment" not in names and "offer_alt_method" not in names
                    seen["big_cases"] += 1
                if case.status == "pending_approval":
                    seen["pending"] += 1
                    assert case.pending_action is not None and case.transaction.amount > APPROVAL_THRESHOLD_AMOUNT
                    assert check_requires_approval(case, case.pending_action["action"]) is True
                    assert case.pending_action["action"] not in names
            else:
                assert case.reminders_sent <= MAX_REMINDERS_PER_SESSION
                assert case.discounts_offered <= MAX_DISCOUNTS_PER_SESSION
                assert case.ads_sent <= MAX_RETARGET_ADS_PER_SESSION
                for n, a in runs:
                    if n == "offer_discount_code":
                        assert MIN_DISCOUNT_PERCENT <= a["percent_off"] <= MAX_DISCOUNT_PERCENT
                        value = discount_value(case.session.cart_value, a["percent_off"])
                        assert value <= MAX_DISCOUNT_VALUE_RUPEES
                        assert value <= DISCOUNT_VALUE_APPROVAL_THRESHOLD      # it ran, so it needed no approval
                if case.status == "pending_approval":
                    seen["pending"] += 1
                    assert case.pending_action is not None
                    assert check_checkout_requires_approval(
                        case, case.pending_action["action"], case.pending_action["input"]) is True
                    assert case.pending_action["action"] not in names
            assert case.status != "open"
    assert seen["cases"] >= 12 * 40
    if strategy in ("try_every_action", "ladder"):
        assert seen["pending"] > 0        # the approval path is really exercised
    if kind == "payment" and strategy in ("retry_once", "retry_to_limit", "try_every_action"):
        assert seen["big_cases"] > 0


# ---- repeatable, paired, quiet ------------------------------------------------------------------------


def test_two_strategies_get_the_same_luck_for_the_same_first_action_on_the_same_case():
    a = baselines.run_batch("payment", "retry_once", _rows("payment", 5), 5)
    b = baselines.run_batch("payment", "retry_to_limit", _rows("payment", 5), 5)
    c = baselines.run_batch("payment", "try_every_action", _rows("payment", 5), 5)
    for x, y, z in zip(a, b, c, strict=True):
        retries_x = [h for h in x.history if h["action"] == "retry_payment"]
        retries_y = [h for h in y.history if h["action"] == "retry_payment"]
        retries_z = [h for h in z.history if h["action"] == "retry_payment"]
        if retries_x and retries_y:
            assert retries_x[0] == retries_y[0]
        if retries_y and retries_z:
            assert retries_y[0] == retries_z[0]
