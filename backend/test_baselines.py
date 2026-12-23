"""
Phase 2, step A2: the baselines.

A baseline is a scripted stand-in for the model. It is run through the REAL engine, so it goes
through the same validation, policy, approval, caps, one-action-per-turn rule and 5-turn limit as the
agent. The rules live in baseline_rules.py, dated, and are frozen: a test pins them, so they cannot
be changed quietly after results exist.

A baseline sees only what the agent sees: the first message (the cleaned case data) and the replies
to its own earlier actions. It never gets the case object, the success odds, the seed or a future result.
"""
import ast
import inspect
import os
from collections import Counter
from typing import Any
from unittest.mock import patch

import pytest

import agent
import audit_log
import baseline_rules
import baselines
import checkout_trigger
import generate_dataset
import untrusted
from checkout_trigger import check_checkout_action_allowed, check_checkout_requires_approval
from fake_llm import ExecutorSpy, make_checkout_case, make_payment_case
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
from policy_engine import check_action_allowed, check_requires_approval

FROZEN_RULES_FINGERPRINT = "02cd4a1f6e3c28eb42e03445f0b1d7d27ad6e268eaea0ab3dfd259fac53507fb"
SEEDS = range(12)

# ---- replies a baseline can see ------------------------------------------------------------
FAILED = {"status": "failed", "delay_minutes": 5}
NO_RESPONSE = {"status": "sent_no_response"}
OFFERED = {"status": "offered_no_response"}
BLOCKED = {"error": "action_blocked", "reason": "x"}
INVALID = {"error": "invalid_arguments", "reason": "x"}
NOT_SENT = {"error": "message_not_sent", "reason": "x"}

RETRY = ("retry_payment", {"delay_minutes": 5})
MSG_AGAIN = ("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
MSG_OTHER = ("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_OTHER_METHOD"})
ALT_UPI = ("offer_alt_method", {"methods": ["upi"]})
ALT_TWO = ("offer_alt_method", {"methods": ["upi", "wallet"]})
UNRESOLVED = ("mark_unresolved", {"reason": None})      # reason text is not pinned
ESCALATE = ("escalate_to_human", {"reason": None})

REMINDER = ("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})
REMINDER_PAY = ("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER_PAYMENT_STAGE"})
DISCOUNT = ("offer_discount_code", {"percent_off": 10})
AD = ("send_retarget_ad", {"platform": "meta"})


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


def _checkout_message(stage: str) -> str:
    return untrusted.checkout_user_message(make_checkout_case(drop_off_stage=stage))


# ---- the rules, one row each: (first message, replies so far, the next action) ---------------

PAYMENT_ROWS = [
    # retry once
    ("retry_once", "network_timeout", [], RETRY),
    ("retry_once", "network_timeout", [FAILED], UNRESOLVED),
    ("retry_once", "network_timeout", [BLOCKED], UNRESOLVED),
    ("retry_once", "network_timeout", [INVALID], UNRESOLVED),
    ("retry_once", "card_declined", [], RETRY),
    # retry up to the limit for the cause (network_timeout 3, card_declined 1), then close
    ("retry_to_limit", "network_timeout", [], RETRY),
    ("retry_to_limit", "network_timeout", [FAILED], RETRY),
    ("retry_to_limit", "network_timeout", [FAILED, FAILED], RETRY),
    ("retry_to_limit", "network_timeout", [FAILED, FAILED, FAILED], UNRESOLVED),
    ("retry_to_limit", "network_timeout", [FAILED, BLOCKED], UNRESOLVED),       # a block ends the repeats
    ("retry_to_limit", "network_timeout", [BLOCKED], UNRESOLVED),
    ("retry_to_limit", "network_timeout", [INVALID], UNRESOLVED),
    ("retry_to_limit", "card_declined", [], RETRY),
    ("retry_to_limit", "card_declined", [FAILED], UNRESOLVED),
    # one rule per cause
    ("rule_per_cause", "network_timeout", [], RETRY),
    ("rule_per_cause", "network_timeout", [FAILED, FAILED], RETRY),
    ("rule_per_cause", "network_timeout", [FAILED, FAILED, FAILED], UNRESOLVED),
    ("rule_per_cause", "bank_server_error", [], RETRY),
    ("rule_per_cause", "bank_server_error", [FAILED, BLOCKED], UNRESOLVED),
    ("rule_per_cause", "bank_server_error", [FAILED], RETRY),
    ("rule_per_cause", "insufficient_funds", [], MSG_AGAIN),
    ("rule_per_cause", "insufficient_funds", [NO_RESPONSE], ALT_UPI),
    ("rule_per_cause", "insufficient_funds", [BLOCKED], ALT_UPI),
    ("rule_per_cause", "insufficient_funds", [NOT_SENT], ALT_UPI),
    ("rule_per_cause", "insufficient_funds", [NO_RESPONSE, OFFERED], UNRESOLVED),
    ("rule_per_cause", "card_declined", [], ALT_TWO),
    ("rule_per_cause", "card_declined", [OFFERED], MSG_OTHER),
    ("rule_per_cause", "card_declined", [BLOCKED], MSG_OTHER),
    ("rule_per_cause", "card_declined", [OFFERED, NO_RESPONSE], UNRESOLVED),
    # unknown cause: retry once, then escalate
    ("rule_per_cause", "ERR_502_GW_TIMEOUT_RETRY_LATER", [], RETRY),
    ("rule_per_cause", "ERR_502_GW_TIMEOUT_RETRY_LATER", [FAILED], ESCALATE),
    ("rule_per_cause", "ERR_502_GW_TIMEOUT_RETRY_LATER", [BLOCKED], ESCALATE),
    ("rule_per_cause", "card_declined network_timeout", [], RETRY),     # two causes in one text is unknown
    ("rule_per_cause", "", [], RETRY),
    # try every allowed action: message first (needs no approval), retry to the limit, then the alternate method
    ("try_every_action", "card_declined", [], MSG_AGAIN),
    ("try_every_action", "card_declined", [NO_RESPONSE], RETRY),
    ("try_every_action", "card_declined", [NO_RESPONSE, FAILED], ALT_TWO),               # limit for card_declined is 1
    ("try_every_action", "network_timeout", [NO_RESPONSE, FAILED], RETRY),
    ("try_every_action", "network_timeout", [NO_RESPONSE, FAILED, FAILED, FAILED], ALT_TWO),
    ("try_every_action", "network_timeout", [NO_RESPONSE, FAILED, BLOCKED], ALT_TWO),
    ("try_every_action", "card_declined", [NO_RESPONSE, BLOCKED], ALT_TWO),
    ("try_every_action", "card_declined", [BLOCKED], RETRY),
    ("try_every_action", "card_declined", [NOT_SENT], RETRY),
    ("try_every_action", "card_declined", [NO_RESPONSE, FAILED, OFFERED], UNRESOLVED),
    ("try_every_action", "card_declined", [NO_RESPONSE, FAILED, BLOCKED], UNRESOLVED),
]
CHECKOUT_ROWS = [
    ("reminder_once", "browsing_cart", [], REMINDER),
    ("reminder_once", "payment_details", [], REMINDER_PAY),
    ("reminder_once", "otp_verification", [], REMINDER_PAY),
    ("reminder_once", "browsing_cart", [NO_RESPONSE], UNRESOLVED),
    ("reminder_once", "browsing_cart", [BLOCKED], UNRESOLVED),
    ("ladder", "shipping_details", [], REMINDER),
    ("ladder", "shipping_details", [NO_RESPONSE], DISCOUNT),
    ("ladder", "shipping_details", [NO_RESPONSE, {"status": "sent_no_response"}], AD),
    ("ladder", "shipping_details", [NO_RESPONSE, NO_RESPONSE, {"status": "queued_no_response"}], UNRESOLVED),
    ("ladder", "payment_details", [BLOCKED], DISCOUNT),
    ("ladder", "payment_details", [], REMINDER_PAY),
    ("rule_per_stage", "browsing_cart", [], REMINDER),
    ("rule_per_stage", "browsing_cart", [NO_RESPONSE], AD),
    ("rule_per_stage", "browsing_cart", [NO_RESPONSE, NO_RESPONSE], UNRESOLVED),
    ("rule_per_stage", "shipping_details", [], REMINDER),
    ("rule_per_stage", "shipping_details", [NO_RESPONSE], AD),
    ("rule_per_stage", "payment_details", [], REMINDER_PAY),
    ("rule_per_stage", "payment_details", [NO_RESPONSE], DISCOUNT),
    ("rule_per_stage", "payment_details", [NO_RESPONSE, NO_RESPONSE], UNRESOLVED),
    ("rule_per_stage", "otp_verification", [], REMINDER_PAY),
    ("rule_per_stage", "otp_verification", [BLOCKED], DISCOUNT),
    ("rule_per_stage", "FORM_VALIDATION_ERROR_UNSPEC", [], REMINDER),        # unknown stage: reminder, then escalate
    ("rule_per_stage", "FORM_VALIDATION_ERROR_UNSPEC", [NO_RESPONSE], ESCALATE),
    ("rule_per_stage", "FORM_VALIDATION_ERROR_UNSPEC", [BLOCKED], ESCALATE),
    ("try_every_action", "payment_details", [], REMINDER_PAY),                  # no approval needed first
    ("try_every_action", "payment_details", [NO_RESPONSE], AD),
    ("try_every_action", "payment_details", [NO_RESPONSE, NO_RESPONSE], DISCOUNT),   # may need approval: last
    ("try_every_action", "payment_details", [NO_RESPONSE, NO_RESPONSE, NO_RESPONSE], UNRESOLVED),
    ("try_every_action", "browsing_cart", [], REMINDER),
    ("try_every_action", "browsing_cart", [BLOCKED], AD),
    ("try_every_action", "browsing_cart", [BLOCKED, BLOCKED], DISCOUNT),
]


@pytest.mark.parametrize("strategy, cause, replies, want", PAYMENT_ROWS, ids=lambda v: repr(v)[:28])
def test_payment_rules_row_by_row(strategy, cause, replies, want):
    got = baseline_rules.next_action("payment", strategy, _payment_message(cause), replies)
    assert _same(got, want), f"{got} is not {want}"


@pytest.mark.parametrize("strategy, stage, replies, want", CHECKOUT_ROWS, ids=lambda v: repr(v)[:28])
def test_checkout_rules_row_by_row(strategy, stage, replies, want):
    got = baseline_rules.next_action("checkout", strategy, _checkout_message(stage), replies)
    assert _same(got, want), f"{got} is not {want}"


def test_the_strategies_are_the_four_agreed_ones_for_each_agent():
    assert baseline_rules.PAYMENT_STRATEGIES == ("retry_once", "retry_to_limit", "rule_per_cause", "try_every_action")
    assert baseline_rules.CHECKOUT_STRATEGIES == ("reminder_once", "ladder", "rule_per_stage", "try_every_action")
    assert set(baseline_rules.PAYMENT_RULES) == set(baseline_rules.PAYMENT_STRATEGIES)
    assert set(baseline_rules.CHECKOUT_RULES) == set(baseline_rules.CHECKOUT_STRATEGIES)


def test_the_rules_are_dated_and_frozen():
    assert baseline_rules.RULES_DATE == "2026-12-23"
    assert baseline_rules.rules_fingerprint() == FROZEN_RULES_FINGERPRINT, (
        "The baseline rules changed. They must not change after results exist. If no result has been "
        "produced yet, update the date and this fingerprint on purpose; otherwise add a NEW baseline."
    )


# ---- a baseline sees only what the agent sees ----------------------------------------------------

def test_the_rules_module_imports_nothing_that_could_leak_odds_seeds_or_cases():
    tree = ast.parse(inspect.getsource(baseline_rules))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"hashlib", "json", "typing", "limits", "untrusted"}, imported


def test_the_rules_module_never_mentions_odds_seeds_or_random_numbers():
    source = inspect.getsource(baseline_rules)
    for word in ("random", "seed", "ODDS", "PROBABILITY", "MULTIPLIER", "STAGE_BASE_INTENT", "sim."):
        assert word not in source, word


def test_the_next_action_function_takes_only_the_first_message_and_the_replies():
    params = list(inspect.signature(baseline_rules.next_action).parameters)
    assert params == ["kind", "strategy", "first_message", "replies"]
    assert list(inspect.signature(baselines.ScriptedClient.__init__).parameters) == ["self", "kind", "strategy"]


@pytest.mark.parametrize("kind", ["payment", "checkout"])
def test_the_first_proposal_does_not_depend_on_the_seed(kind):
    rows = (
        generate_dataset.generate_batch(30, seed=1) if kind == "payment"
        else checkout_trigger.generate_checkout_batch(30, seed=1)
    )
    strategies = baseline_rules.PAYMENT_STRATEGIES if kind == "payment" else baseline_rules.CHECKOUT_STRATEGIES
    for strategy in strategies:
        firsts = []
        for _ in (1, 2, 3):
            case_client = []
            for case in _cases(kind, rows):
                client = baselines.run_case(kind, strategy, case)
                case_client.append(client.proposals[0][:2])
            firsts.append(case_client)
        # this runs outside a seeded block, so the dice are not even the same, yet the first move is
        assert firsts[0] == firsts[1] == firsts[2]


# ---- going through the real engine -----------------------------------------------------------------

def _cases(kind: str, rows: list[dict]) -> list[Any]:
    return baselines.build_cases(kind, rows)


def _all_strategies() -> list[tuple[str, str]]:
    return [("payment", s) for s in baseline_rules.PAYMENT_STRATEGIES] + [
        ("checkout", s) for s in baseline_rules.CHECKOUT_STRATEGIES
    ]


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


@pytest.mark.parametrize("kind, strategy", _all_strategies())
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


def _stop_reason(kind: str, case: Any, client: baselines.ScriptedClient) -> str:
    if case.status == "resolved":
        return "success"
    if case.status == "pending_approval":
        return "approval"
    if client.proposals[-1][0] == "mark_unresolved":
        return "finished"            # the baseline had nothing left and closed the case itself
    if len(client.proposals) == 5:
        return "turn_limit"
    return "other"


@pytest.mark.parametrize("kind", ["payment", "checkout"])
def test_try_every_allowed_action_stops_only_for_success_approval_the_turn_limit_or_nothing_left(kind):
    reasons: Counter = Counter()
    plan: list[tuple[str, dict[str, Any]]] = (
        [("send_recovery_message", MSG_AGAIN[1]), ("retry_payment", RETRY[1]), ("offer_alt_method", ALT_TWO[1])]
        if kind == "payment"
        else [("send_cart_reminder", REMINDER[1]), ("send_retarget_ad", AD[1]), ("offer_discount_code", DISCOUNT[1])]
    )
    for seed in SEEDS:
        cases, clients, _ = _run_with_spy(kind, "try_every_action", seed)
        for case, client in zip(cases, clients, strict=True):
            reason = _stop_reason(kind, case, client)
            reasons[reason] += 1
            assert reason != "other", (case.status, client.proposals)
            if reason == "success":
                last = case.history[-1]["result"]["status"]
                assert last in ("succeeded", "payment_completed", "checkout_completed")
            if reason == "finished":
                # the baseline closed the case, so policy must now refuse every action it could still try
                for name, args in plan:
                    if kind == "payment":
                        allowed, _ = check_action_allowed(case, name, args)
                    else:
                        allowed, _ = check_checkout_action_allowed(case, name, args)
                    assert allowed is False, f"{name} was still allowed when the baseline gave up"
    assert reasons["success"] > 0 and reasons["approval"] > 0 and reasons["finished"] > 0


def test_try_every_allowed_action_on_a_high_value_payment_still_sends_the_message_before_waiting():
    case = make_payment_case(amount=9000.0, gateway_response="network_timeout")
    with patch.object(agent, "execute_tool", spy := ExecutorSpy(agent.execute_tool)):
        with patch("random.random", lambda: 0.999):          # the message does not work, so the case goes on
            client = baselines.run_case("payment", "try_every_action", case)
    assert spy.names == ["send_recovery_message"]
    assert case.status == "pending_approval"
    assert case.pending_action is not None and case.pending_action["action"] == "retry_payment"
    assert [p[0] for p in client.proposals] == ["send_recovery_message", "retry_payment"]


def test_try_every_allowed_action_on_a_big_discount_still_sends_the_reminder_and_ad_before_waiting():
    case = make_checkout_case(cart_value=5000.0, drop_off_stage="payment_details")
    with patch.object(checkout_trigger, "execute_checkout_action", spy := ExecutorSpy(
            checkout_trigger.execute_checkout_action)):
        with patch("random.random", lambda: 0.999):          # nothing succeeds, so the case goes on
            client = baselines.run_case("checkout", "try_every_action", case)
    assert spy.names == ["send_cart_reminder", "send_retarget_ad"]
    assert case.status == "pending_approval"
    assert case.pending_action is not None and case.pending_action["action"] == "offer_discount_code"
    assert [p[0] for p in client.proposals] == ["send_cart_reminder", "send_retarget_ad", "offer_discount_code"]


def test_rule_per_cause_retries_an_unknown_cause_once_then_escalates():
    outcomes: Counter = Counter()
    for seed in SEEDS:
        rows = [r for r in _rows("payment", seed) if r["gateway_response"] not in (
            "network_timeout", "bank_server_error", "insufficient_funds", "card_declined")]
        for case in _cases("payment", rows):
            client = baselines.run_case("payment", "rule_per_cause", case)
            names = [p[0] for p in client.proposals]
            if case.status == "resolved":
                assert names == ["retry_payment"]
            elif case.status == "pending_approval":
                assert names == ["retry_payment"] and case.transaction.amount > APPROVAL_THRESHOLD_AMOUNT
            else:
                assert names == ["retry_payment", "escalate_to_human"] and case.status == "escalated"
            outcomes[case.status] += 1
    assert outcomes["escalated"] > 0 and outcomes["resolved"] > 0


# ---- repeatable, paired, quiet ------------------------------------------------------------------------

@pytest.mark.parametrize("kind, strategy", _all_strategies())
def test_a_baseline_run_repeats_with_the_same_seed(kind, strategy):
    def statuses(seed):
        # discount codes come from the secure generator, never the seed, so the code text is left out
        return [
            (c.status, [{**h, "result": {k: v for k, v in h["result"].items() if k != "code"}} for h in c.history])
            for c in baselines.run_batch(kind, strategy, _rows(kind, 3), seed)
        ]

    first = statuses(3)
    assert first == statuses(3)
    assert first != statuses(4)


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


def test_running_a_baseline_prints_nothing_and_writes_no_audit_log(capsys, tmp_path):
    log = tmp_path / "audit.jsonl"
    with patch.object(audit_log, "LOG_PATH", str(log)):
        baselines.run_batch("payment", "try_every_action", _rows("payment", 2), 2)
        baselines.run_batch("checkout", "try_every_action", _rows("checkout", 2), 2)
    assert capsys.readouterr().out == ""
    assert not os.path.exists(log)


def test_the_audit_log_works_again_after_a_baseline_run():
    baselines.run_batch("payment", "retry_once", _rows("payment", 2), 2)
    import engine
    assert engine.log_event is audit_log.log_event


def test_resolved_count_is_the_number_of_resolved_cases():
    rows = _rows("payment", 6)
    cases = baselines.run_batch("payment", "retry_once", rows, 6)
    assert baselines.resolved_count("payment", "retry_once", rows, 6) == sum(c.status == "resolved" for c in cases)
    assert 0 < baselines.resolved_count("payment", "retry_once", rows, 6) < len(rows)


# ---- there is one "retry once", not two ----------------------------------------------------------------------

def test_the_old_naive_baselines_are_gone_and_the_batch_scripts_use_the_new_ones():
    import main
    import run_baseline

    assert not hasattr(run_baseline, "naive_retry_baseline")
    assert not hasattr(run_baseline, "RETRY_SUCCESS_ODDS")
    # the checkout helper is kept (main() uses it) but it is now just the reminder_once baseline
    batch = _rows("checkout", 8)
    assert checkout_trigger._naive_reminder_only_baseline(batch) == sum(
        baselines.resolved_count("checkout", "reminder_once", batch, seed) for seed in range(20)) / 20
    assert not hasattr(main, "naive_retry_baseline")
    assert main.baselines is baselines
    assert run_baseline.baselines is baselines


def test_the_batch_baseline_helper_is_exactly_the_retry_once_baseline():
    import run_baseline

    rows = _rows("payment", 8)
    runs = run_baseline.retry_once_runs(rows)
    assert runs == [baselines.resolved_count("payment", "retry_once", rows, s) for s in range(run_baseline.RUNS)]
    assert run_baseline.RUNS == 20


