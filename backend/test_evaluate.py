"""
Phase 2, step A3: the evaluation report (simulated, no live model).

What was decided BEFORE any result existed (and is pinned here, so it cannot drift):
  main measure   recovery rate; a case waiting for approval counts as NOT recovered
  main baseline  "retry_once" for payments, "reminder_once" for checkout
  sample         seeds 0..999, 70 payment cases and 40 checkout cases per seed, 95% intervals

The "by hand" checks below work the expected recovery rates out from the success odds written
into this file (not imported), so changing the odds in the code makes them fail on purpose.
"""
import io
import json
import math
from contextlib import redirect_stdout
from typing import Any
from unittest.mock import patch

import pytest

import audit_log
import baseline_rules
import baselines
import checkout_trigger
import evaluate
import generate_dataset
import sim
import tools
from fake_llm import make_checkout_case, make_payment_case
from limits import classify_cause

TEST_SEEDS = range(40)


@pytest.fixture(scope="module")
def raw() -> dict:
    return evaluate.collect(TEST_SEEDS)


@pytest.fixture(scope="module")
def report(raw: dict) -> dict:
    return evaluate.build_report(
        raw, TEST_SEEDS, "python evaluate.py --seeds 40 --out x.json", today="2026-12-24"
    )


# ---- decided in advance -------------------------------------------------------------------------------

def test_the_plan_decided_before_any_result_is_pinned():
    assert evaluate.DECIDED_ON == "2026-12-23"
    assert evaluate.SEEDS == 1000
    assert (evaluate.PAYMENT_CASES, evaluate.CHECKOUT_CASES) == (70, 40)
    assert evaluate.CONFIDENCE == 0.95
    assert evaluate.MAIN_BASELINE == {"payment": "retry_once", "checkout": "reminder_once"}
    assert "waiting for approval" in evaluate.PRIMARY_MEASURE and "NOT recovered" in evaluate.PRIMARY_MEASURE
    assert evaluate.AGENT_ROW == "not measured (needs live Gemini)"


def test_every_baseline_is_in_the_report_and_the_main_one_is_a_real_baseline(report):
    assert set(report["results"]["payment"]) == set(baseline_rules.PAYMENT_STRATEGIES)
    assert set(report["results"]["checkout"]) == set(baseline_rules.CHECKOUT_STRATEGIES)
    for kind, main in evaluate.MAIN_BASELINE.items():
        assert main in report["results"][kind]
        assert report["results"][kind][main]["is_main_baseline"] is True
        assert [s for s, r in report["results"][kind].items() if r["is_main_baseline"]] == [main]


def test_the_list_of_what_the_simulation_cannot_show_includes_the_two_added_points():
    text = " ".join(evaluate.LIMITATIONS).lower()
    for must in (
        "discount size does not change the chance",       # a 1% and a 15% discount look the same
        "1% and a 15%",
        "trying more actions always looks good",           # annoying the customer costs nothing here
        "annoying the customer has no cost",
        "only retry odds depend on the failure cause",
        "invented",
        "delay",
        "approval",
        "agent cannot be run",
    ):
        assert must in text, must


# ---- the batches and the luck are the seeded ones -------------------------------------------------------

def test_each_seed_uses_the_seeded_batch_and_the_seeded_luck_of_the_baselines(raw):
    for seed in (0, 7, 39):
        rows = generate_dataset.generate_batch(70, seed=seed)
        for strategy in baseline_rules.PAYMENT_STRATEGIES:
            direct = baselines.resolved_count("payment", strategy, rows, seed)
            assert raw["payment"][strategy][seed]["recovered"] == direct
            assert raw["payment"][strategy][seed]["cases"] == 70
        rows = checkout_trigger.generate_checkout_batch(40, seed=seed)
        for strategy in baseline_rules.CHECKOUT_STRATEGIES:
            direct = baselines.resolved_count("checkout", strategy, rows, seed)
            assert raw["checkout"][strategy][seed]["recovered"] == direct
            assert raw["checkout"][strategy][seed]["cases"] == 40


def test_waiting_for_approval_is_never_counted_as_recovered(raw):
    for kind in ("payment", "checkout"):
        for per_seed in raw[kind].values():
            for record in per_seed:
                assert record["recovered"] + record["waiting"] <= record["cases"]
                assert sum(g["recovered"] for g in record["groups"].values()) == record["recovered"]
                assert sum(g["waiting"] for g in record["groups"].values()) == record["waiting"]
                assert sum(g["cases"] for g in record["groups"].values()) == record["cases"]
    # and the waiting cases really exist for the strategies that go through approval
    assert sum(r["waiting"] for r in raw["payment"]["retry_once"]) > 0
    assert sum(r["waiting"] for r in raw["checkout"]["try_every_action"]) > 0
    assert sum(r["waiting"] for r in raw["checkout"]["reminder_once"]) == 0       # a reminder never needs approval


def test_counts_of_actions_rupees_and_discounts_match_the_cases_one_by_one(raw):
    seed = 3
    rows = checkout_trigger.generate_checkout_batch(40, seed=seed)
    cases = baselines.run_batch("checkout", "ladder", rows, seed)
    want_discounts = sum(c.discounts_offered for c in cases)
    want_rupees = sum(c.session.cart_value * 0.10 for c in cases if c.discounts_offered)
    want_recovered_rupees = sum(c.session.cart_value for c in cases if c.status == "resolved")
    record = raw["checkout"]["ladder"][seed]
    assert record["discounts"] == want_discounts
    assert record["discount_rupees"] == pytest.approx(want_rupees)
    assert record["rupees_recovered"] == pytest.approx(want_recovered_rupees)
    assert record["messages"] == sum(c.reminders_sent for c in cases)
    assert record["ads"] == sum(c.ads_sent for c in cases)
    assert record["actions"] == record["messages"] + record["ads"] + record["discounts"]

    rows = generate_dataset.generate_batch(70, seed=seed)
    cases = baselines.run_batch("payment", "try_every_action", rows, seed)
    record = raw["payment"]["try_every_action"][seed]
    resolved_amounts = sum(c.transaction.amount for c in cases if c.status == "resolved")
    assert record["rupees_recovered"] == pytest.approx(resolved_amounts)
    assert record["messages"] == sum(c.messages_sent for c in cases)
    assert record["retries"] == sum(c.attempts_made for c in cases)
    assert record["alt_offers"] == sum(c.alt_method_offers for c in cases)
    assert record["actions"] == record["messages"] + record["retries"] + record["alt_offers"]


# ---- by hand, from the odds -------------------------------------------------------------------------------

RETRY_ODDS = {"insufficient_funds": 0.35, "network_timeout": 0.70, "card_declined": 0.10, "bank_server_error": 0.60}
RETRY_LIMIT = {"insufficient_funds": 1, "card_declined": 1, "network_timeout": 3, "bank_server_error": 3}
MESSAGE_ODDS, ALT_ODDS, UNKNOWN_ODDS = 0.30, 0.45, 0.30
STAGE_BASE = {"browsing_cart": 0.15, "shipping_details": 0.35, "payment_details": 0.55, "otp_verification": 0.65}


def _payment_expected(strategy: str, row: dict) -> tuple[float, float]:
    """(chance recovered, chance left waiting for approval) for one payment row."""
    cause = row["gateway_response"]
    odds = RETRY_ODDS.get(cause, UNKNOWN_ODDS)
    limit = RETRY_LIMIT.get(cause, 1)
    big = row["amount"] > 5000
    if strategy == "retry_once":
        return (0.0, 1.0) if big else (odds, 0.0)
    if strategy == "retry_to_limit":
        return (0.0, 1.0) if big else (1 - (1 - odds) ** limit, 0.0)
    if strategy == "try_every_action":
        if big:
            return MESSAGE_ODDS, 1 - MESSAGE_ODDS          # the message went; the retry waits
        return 1 - (1 - MESSAGE_ODDS) * (1 - odds) ** limit * (1 - ALT_ODDS), 0.0
    raise AssertionError(strategy)


def _checkout_expected(strategy: str, row: dict) -> tuple[float, float]:
    base = STAGE_BASE.get(row["drop_off_stage"], 0.15)
    reminder, discount, ad = min(base * 0.6, 0.9), min(base * 1.3, 0.9), min(base * 0.3, 0.9)
    needs_approval = row["cart_value"] * 10 / 100 > 300             # a 10% discount of more than 300 rupees
    if strategy == "reminder_once":
        return reminder, 0.0
    if strategy == "ladder":                                         # reminder, discount, ad
        if needs_approval:
            return reminder, 1 - reminder
        return 1 - (1 - reminder) * (1 - discount) * (1 - ad), 0.0
    if strategy == "try_every_action":                               # reminder, ad, discount last
        if needs_approval:
            return 1 - (1 - reminder) * (1 - ad), (1 - reminder) * (1 - ad)
        return 1 - (1 - reminder) * (1 - ad) * (1 - discount), 0.0
    raise AssertionError(strategy)


def _z(observed: float, chances: list[float]) -> float:
    expected = sum(chances)
    sd = math.sqrt(sum(p * (1 - p) for p in chances))
    if sd == 0:                       # nothing is left to luck, so the count must be exact
        return 0.0 if observed == pytest.approx(expected) else math.inf
    return (observed - expected) / sd


@pytest.mark.parametrize("strategy", ["retry_once", "retry_to_limit", "try_every_action"])
def test_payment_recovery_and_waiting_match_the_odds_worked_out_by_hand(raw, strategy):
    chances, waits = [], []
    for seed in TEST_SEEDS:
        for row in generate_dataset.generate_batch(70, seed=seed):
            recovered, waiting = _payment_expected(strategy, row)
            chances.append(recovered)
            waits.append(waiting)
    observed = sum(r["recovered"] for r in raw["payment"][strategy])
    observed_waiting = sum(r["waiting"] for r in raw["payment"][strategy])
    assert abs(_z(observed, chances)) < 4, (observed, sum(chances))
    assert abs(_z(observed_waiting, waits)) < 4, (observed_waiting, sum(waits))


@pytest.mark.parametrize("strategy", ["reminder_once", "ladder", "try_every_action"])
def test_checkout_recovery_matches_the_odds_worked_out_by_hand(raw, strategy):
    chances = []
    for seed in TEST_SEEDS:
        for row in checkout_trigger.generate_checkout_batch(40, seed=seed):
            chances.append(_checkout_expected(strategy, row)[0])
    observed = sum(r["recovered"] for r in raw["checkout"][strategy])
    assert abs(_z(observed, chances)) < 4, (observed, sum(chances))
    waits = [
        _checkout_expected(strategy, row)[1]
        for seed in TEST_SEEDS for row in checkout_trigger.generate_checkout_batch(40, seed=seed)
    ]
    observed_waiting = sum(r["waiting"] for r in raw["checkout"][strategy])
    assert abs(_z(observed_waiting, waits)) < 4, (observed_waiting, sum(waits))


def test_waiting_cases_are_exactly_the_ones_the_hand_rules_say_must_wait(raw):
    # for retry_once a payment waits if and only if its amount is above 5000: no luck involved
    for seed in TEST_SEEDS:
        rows = generate_dataset.generate_batch(70, seed=seed)
        assert raw["payment"]["retry_once"][seed]["waiting"] == sum(r["amount"] > 5000 for r in rows)
    # for ladder a case waits only if the reminder failed AND the discount needs approval
    for seed in TEST_SEEDS:
        rows = checkout_trigger.generate_checkout_batch(40, seed=seed)
        big = sum(r["cart_value"] * 10 / 100 > 300 for r in rows)
        assert raw["checkout"]["ladder"][seed]["waiting"] <= big
        assert raw["checkout"]["try_every_action"][seed]["waiting"] <= big


def test_the_split_by_cause_matches_the_odds_for_one_cause(raw, report):
    chances = []
    for seed in TEST_SEEDS:
        for row in generate_dataset.generate_batch(70, seed=seed):
            if classify_cause(row["gateway_response"]) == "network_timeout":
                chances.append(_payment_expected("retry_once", row)[0])
    observed = sum(r["groups"]["network_timeout"]["recovered"] for r in raw["payment"]["retry_once"])
    assert abs(_z(observed, chances)) < 4
    group = report["results"]["payment"]["retry_once"]["by_group"]["network_timeout"]
    assert group["cases"] == len(chances)


def test_the_split_by_stage_covers_every_stage(report):
    groups = report["results"]["checkout"]["reminder_once"]["by_group"]
    assert set(groups) == {"browsing_cart", "shipping_details", "payment_details", "otp_verification"}
    causes = report["results"]["payment"]["retry_once"]["by_group"]
    assert set(causes) <= {"network_timeout", "bank_server_error", "insufficient_funds", "card_declined", "unknown"}
    assert {"network_timeout", "card_declined", "insufficient_funds"} <= set(causes)


# ---- what the report contains ---------------------------------------------------------------------------------

def test_every_strategy_row_has_every_requested_figure(report):
    for kind in ("payment", "checkout"):
        for strategy, row in report["results"][kind].items():
            for key in ("recovery_rate", "batch_spread", "waiting_rate", "rupees_recovered_per_batch",
                        "per_batch", "actions_per_recovered_case", "by_group", "is_main_baseline",
                        "paired_diff_vs_main"):
                assert key in row, (kind, strategy, key)
            rate = row["recovery_rate"]
            assert rate["low"] <= rate["mean"] <= rate["high"]
            assert 0 <= rate["low"] and rate["high"] <= 100
            spread = row["batch_spread"]
            assert spread["p2_5"] <= spread["p97_5"] and spread["sd"] >= 0
            # single batches vary much more than the interval for their average (that is the point of showing both)
            assert (spread["p97_5"] - spread["p2_5"]) > (rate["high"] - rate["low"])
            for key in ("messages", "ads", "discounts", "discount_rupees", "actions"):
                assert key in row["per_batch"]
            for group in row["by_group"].values():
                assert group["cases"] > 0
                assert group["recovery_rate"]["low"] <= group["recovery_rate"]["mean"] <= group["recovery_rate"]["high"]
                assert "waiting_rate" in group
    assert "retries" in report["results"]["payment"]["retry_once"]["per_batch"]


def test_the_paired_difference_is_against_the_main_baseline_in_points(raw, report):
    for kind, main in evaluate.MAIN_BASELINE.items():
        main_rates = [r["recovered"] / r["cases"] for r in raw[kind][main]]
        assert report["results"][kind][main]["paired_diff_vs_main"] is None
        for strategy, row in report["results"][kind].items():
            if strategy == main:
                continue
            rates = [r["recovered"] / r["cases"] for r in raw[kind][strategy]]
            want = 100 * sum(a - b for a, b in zip(rates, main_rates, strict=True)) / len(rates)
            diff = row["paired_diff_vs_main"]
            assert diff["mean"] == pytest.approx(want)
            assert diff["low"] <= diff["mean"] <= diff["high"]


def test_actions_per_recovered_case_is_total_actions_over_total_recovered(raw, report):
    for kind in ("payment", "checkout"):
        for strategy, per_seed in raw[kind].items():
            actions = sum(r["actions"] for r in per_seed)
            recovered = sum(r["recovered"] for r in per_seed)
            assert report["results"][kind][strategy]["actions_per_recovered_case"] == pytest.approx(actions / recovered)


def test_the_agent_row_says_it_was_not_measured(report):
    assert report["agent"] == {
        "payment": "not measured (needs live Gemini)",
        "checkout": "not measured (needs live Gemini)",
    }


def test_the_meta_block_records_date_commit_seeds_and_the_exact_command(report):
    meta = report["meta"]
    assert meta["date"] == "2026-12-24"
    assert meta["decided_on"] == "2026-12-23"
    assert meta["seeds"] == {"first": 0, "last": 39, "count": 40}
    assert meta["cases_per_batch"] == {"payment": 70, "checkout": 40}
    assert meta["command"] == "python evaluate.py --seeds 40 --out x.json"
    assert meta["confidence_level"] == 0.95
    assert meta["data"] == "simulated (no live model)"
    assert meta["baseline_rules_date"] == baseline_rules.RULES_DATE
    assert meta["baseline_rules_fingerprint"] == baseline_rules.rules_fingerprint()
    assert "commit" in meta and "uncommitted_changes" in meta
    assert report["limitations"] == evaluate.LIMITATIONS


def test_the_report_is_plain_json_with_no_nan(report):
    text = json.dumps(report, allow_nan=False)
    assert json.loads(text) == report


def test_the_table_shows_the_figures_the_note_and_the_agent_row(report):
    table = evaluate.render_table(report)
    for strategy in (*baseline_rules.PAYMENT_STRATEGIES, *baseline_rules.CHECKOUT_STRATEGIES):
        assert strategy in table
    assert "not measured (needs live Gemini)" in table
    assert "narrow interval" in table and "not real-world certainty" in table
    assert "waiting for approval" in table.lower()
    assert "network_timeout" in table and "otp_verification" in table
    assert "cannot show" in table.lower()
    assert "1% and a 15%" in table


# ---- safe to run ------------------------------------------------------------------------------------------------

def test_evaluation_never_builds_a_gemini_client_and_never_touches_the_audit_log(tmp_path, capsys):
    from google import genai

    log = tmp_path / "audit.jsonl"
    with patch.object(genai, "Client", side_effect=AssertionError("a Gemini client was built")), \
            patch.object(audit_log, "LOG_PATH", str(log)):
        evaluate.collect(range(2))
    assert capsys.readouterr().out == ""
    assert not log.exists()


def test_the_same_seeds_give_the_same_numbers_twice():
    first = evaluate.collect(range(3))
    second = evaluate.collect(range(3))

    def strip(data: Any) -> Any:           # nothing random is expected, so nothing is stripped
        return data

    assert strip(first) == strip(second)


def test_main_writes_the_json_and_prints_the_table(tmp_path):
    out = tmp_path / "result.json"
    buffer = io.StringIO()
    with patch.object(evaluate, "git_state", return_value=("abc1234", [])), redirect_stdout(buffer):
        code = evaluate.main(["--seeds", "30", "--out", str(out)])
    assert code == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["meta"]["seeds"] == {"first": 0, "last": 29, "count": 30}
    assert saved["meta"]["commit"] == "abc1234"
    assert saved["meta"]["uncommitted_changes"] == []
    assert saved["meta"]["command"] == f"python evaluate.py --seeds 30 --out {out}"
    assert "retry_once" in buffer.getvalue() and "not measured (needs live Gemini)" in buffer.getvalue()


def test_too_few_seeds_for_an_interval_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(["--seeds", "5", "--out", str(tmp_path / "x.json")])


def test_the_default_run_is_the_decided_one(tmp_path):
    with patch.object(evaluate, "collect", side_effect=RuntimeError("stop")) as fake:
        with pytest.raises(RuntimeError):
            evaluate.main([])
    assert list(fake.call_args.args[0]) == list(range(1000))
    assert evaluate.DEFAULT_OUT == "evaluation_simulated.json"


ACTION_DRAWS = 20000


def _hits(run_one: Any) -> int:
    with sim.seeded(0):
        return sum(run_one(i) for i in range(ACTION_DRAWS))


@pytest.mark.parametrize("cause, want", [
    ("insufficient_funds", 0.35), ("network_timeout", 0.70), ("card_declined", 0.10),
    ("bank_server_error", 0.60), ("PSP_DECLINE_CODE_51", 0.30),
])
def test_each_retry_chance_is_what_the_hand_table_says(cause, want):
    def one(i: int) -> bool:
        case = make_payment_case(gateway_response=cause, transaction_id=f"T{i}")
        return tools.execute_tool("retry_payment", {"delay_minutes": 5}, case)["status"] == "succeeded"

    assert abs(_z(_hits(one), [want] * ACTION_DRAWS)) < 4.5


@pytest.mark.parametrize("name, want", [("send_recovery_message", 0.30), ("offer_alt_method", 0.45)])
def test_the_message_and_alt_method_chances_are_what_the_hand_table_says(name, want):
    def one(i: int) -> bool:
        case = make_payment_case(transaction_id=f"T{i}")
        args = {"channel": "sms", "template_id": "PAY_TRY_AGAIN", "message": "m"} if name == "send_recovery_message" \
            else {"methods": ["upi"]}
        return tools.execute_tool(name, args, case)["status"] == "payment_completed"

    assert abs(_z(_hits(one), [want] * ACTION_DRAWS)) < 4.5


@pytest.mark.parametrize("stage, base", list(STAGE_BASE.items()))
@pytest.mark.parametrize("name, multiplier", [
    ("send_cart_reminder", 0.6), ("offer_discount_code", 1.3), ("send_retarget_ad", 0.3)])
def test_each_checkout_chance_is_stage_intent_times_the_action_multiplier(stage, base, name, multiplier):
    want = min(base * multiplier, 0.9)
    all_args: dict[str, dict[str, Any]] = {
        "send_cart_reminder": {"channel": "sms", "template_id": "CART_REMINDER", "message": "m"},
        "offer_discount_code": {"percent_off": 10, "code": "BH-XX"},
        "send_retarget_ad": {"platform": "meta"},
    }
    args = all_args[name]

    def one(i: int) -> bool:
        case = make_checkout_case(drop_off_stage=stage, session_id=f"S{i}")
        return checkout_trigger.execute_checkout_action(name, args, case)["status"] == "checkout_completed"

    assert abs(_z(_hits(one), [want] * ACTION_DRAWS)) < 4.5
