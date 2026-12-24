"""The full-run report: the agent's live runs next to every scripted baseline on the same cases and seed.

Fake data only: no key, no network, no real runs folder."""
import json

import baseline_rules
import baselines
import full_report as fr
import live_plan as lp
from checkout_trigger import CheckoutCase, CheckoutSession
from models import RecoveryCase, Transaction

PAYMENT_ROWS = [
    {"transaction_id": f"P{n}", "customer_id": f"C{n}", "amount": 1000.0 + n,
     "gateway_response": ["network timeout", "bank server error", "insufficient funds", "card declined"][n % 4]}
    for n in range(8)
]
CHECKOUT_ROWS = [
    {"session_id": f"S{n}", "customer_id": f"C{n}", "cart_value": 800.0 + 100 * n, "drop_off_stage": "payment",
     "device_type": "mobile", "minutes_since_dropoff": 30, "session_signal": "left at payment"}
    for n in range(6)
]


def metrics(recovered=False, waiting=False, escalated=False, contacts=0, percents=(), rupees=0.0, recovered_rupees=0.0):
    return {"recovered": recovered, "waiting": waiting, "escalated": escalated, "contacts": contacts,
            "discount_percents": list(percents), "discount_rupees": rupees, "rupees_recovered": recovered_rupees}


def agent_row(kind, item, m, actions=(), close_reason="", status="complete", stage="full-new-1"):
    agent = kind
    return {"unit": f"{stage}|new|{agent}|{item}", "stage": stage, "agent": agent, "prompt": "new", "item": item,
            "status": status, "metrics": m, "actions": list(actions), "close_reason": close_reason,
            "final_status": "resolved" if m["recovered"] else "unresolved"}


def reply_row(unit, turn, seconds, tokens):
    return {"key": f"{unit}|t{turn}", "seconds": seconds, "usage": {"total": tokens}}


def write(tmp_path, runs=(), replies=()):
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    (tmp_path / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replies), encoding="utf-8")


def all_runs(kind, rows, key, recovered_ids):
    return [agent_row(kind, r[key], metrics(recovered=r[key] in recovered_ids, contacts=1)) for r in rows]


# ---- the numbers of one case ----

def test_case_metrics_count_contacts_as_messages_and_alt_offers_for_payment_but_never_retries():
    case = RecoveryCase(Transaction("P1", "C1", 1000.0, gateway_response="network timeout"))
    case.messages_sent, case.alt_method_offers, case.attempts_made, case.status = 2, 1, 3, "resolved"
    m = fr.case_metrics("payment", case)
    assert m["contacts"] == 3 and m["recovered"] is True and m["waiting"] is False and m["escalated"] is False
    assert m["rupees_recovered"] == 1000.0 and m["discount_percents"] == []


def test_case_metrics_count_reminders_ads_and_discounts_for_checkout_and_list_each_discount_percent():
    case = CheckoutCase(CheckoutSession("S1", "C1", 1000.0, "payment", "mobile", 30, "left"))
    case.reminders_sent, case.ads_sent, case.discounts_offered, case.status = 1, 1, 1, "escalated"
    case.history = [{"action": "offer_discount_code", "result": {"status": "sent", "percent_off": 5}},
                    {"action": "offer_discount_code", "result": {"status": "pending_approval"}}]
    m = fr.case_metrics("checkout", case)
    assert m["contacts"] == 3 and m["escalated"] is True and m["recovered"] is False
    assert m["discount_percents"] == [5] and m["discount_rupees"] == 50.0


def test_a_case_waiting_for_approval_is_not_recovered():
    case = RecoveryCase(Transaction("P1", "C1", 9000.0, gateway_response="network timeout"))
    case.status = "pending_approval"
    m = fr.case_metrics("payment", case)
    assert m["waiting"] is True and m["recovered"] is False


# ---- the report ----

def build(tmp_path, runs, replies=()):
    write(tmp_path, runs, replies)
    return fr.full_report(tmp_path, PAYMENT_ROWS, CHECKOUT_ROWS, stage="full-new-1", seed=101)


def test_only_complete_units_are_used_and_the_baselines_run_on_exactly_the_same_cases(tmp_path):
    runs = all_runs("payment", PAYMENT_ROWS[:5], "transaction_id", {"P0"})
    runs.append(agent_row("payment", "P5", metrics(recovered=True), status="unknown_result"))
    report = build(tmp_path, runs)
    pay = report.kinds["payment"]
    assert (pay.total, pay.complete) == (8, 5)
    assert pay.agent.cases == 5 and pay.agent.recovered == 1
    assert all(row.cases == 5 for row in pay.baselines) and len(pay.baselines) == 4
    expected = baselines.run_batch("payment", "retry_once", PAYMENT_ROWS[:5], 101)
    assert next(r for r in pay.baselines if r.name == "retry_once").recovered == sum(
        c.status == "resolved" for c in expected)
    assert report.kinds["checkout"].complete == 0


def test_the_baselines_are_the_four_per_kind_and_use_the_given_seed(tmp_path):
    report = build(tmp_path, all_runs("checkout", CHECKOUT_ROWS, "session_id", set()))
    names = [r.name for r in report.kinds["checkout"].baselines]
    assert names == list(baseline_rules.CHECKOUT_STRATEGIES)
    row = next(r for r in report.kinds["checkout"].baselines if r.name == "ladder")
    cases = baselines.run_batch("checkout", "ladder", CHECKOUT_ROWS, 101)
    assert row.recovered == sum(c.status == "resolved" for c in cases)
    other = fr.full_report(tmp_path, PAYMENT_ROWS, CHECKOUT_ROWS, stage="full-new-1", seed=7)
    assert other.seed == 7 and report.seed == 101


def test_recovery_rate_has_a_wilson_interval_and_each_baseline_has_a_paired_difference(tmp_path):
    report = build(tmp_path, all_runs("payment", PAYMENT_ROWS, "transaction_id", {"P0", "P1", "P2", "P3"}))
    pay = report.kinds["payment"]
    assert pay.agent.recovered == 4 and pay.agent.cases == 8
    low, high = pay.agent.interval
    assert 0.0 < low < 0.5 < high < 1.0
    for row in pay.baselines:
        diff, lo, hi = row.paired_difference
        assert lo <= diff <= hi
        assert abs(diff - (4 / 8 - row.recovered / 8)) < 1e-9


def test_contacts_per_recovered_case_share_escalated_and_share_waiting(tmp_path):
    runs = [agent_row("payment", "P0", metrics(recovered=True, contacts=2)),
            agent_row("payment", "P1", metrics(recovered=True, contacts=1)),
            agent_row("payment", "P2", metrics(escalated=True, contacts=3)),
            agent_row("payment", "P3", metrics(waiting=True, contacts=0))]
    pay = build(tmp_path, runs).kinds["payment"].agent
    assert pay.contacts == 6 and pay.contacts_per_recovered == 3.0
    assert pay.escalated == 1 and pay.waiting == 1 and pay.cases == 4


def test_contacts_per_recovered_is_none_when_nothing_was_recovered(tmp_path):
    pay = build(tmp_path, [agent_row("payment", "P0", metrics(contacts=2))]).kinds["payment"].agent
    assert pay.contacts_per_recovered is None


def test_discount_figures_are_percent_per_offer_rupees_per_case_and_share_of_cases_offered(tmp_path):
    runs = [agent_row("checkout", "S0", metrics(percents=[5, 10], rupees=120.0)),
            agent_row("checkout", "S1", metrics(percents=[]))]
    agent = build(tmp_path, runs).kinds["checkout"].agent
    assert agent.average_discount_percent == 7.5
    assert agent.discount_rupees_per_case == 60.0
    assert agent.share_offered_discount == 0.5


def test_no_discounts_offered_gives_none_not_zero_percent(tmp_path):
    agent = build(tmp_path, [agent_row("checkout", "S0", metrics())]).kinds["checkout"].agent
    assert agent.average_discount_percent is None and agent.share_offered_discount == 0.0


def test_tokens_and_time_per_case_and_per_call_come_from_the_saved_replies(tmp_path):
    runs = [agent_row("payment", "P0", metrics()), agent_row("payment", "P1", metrics())]
    replies = [reply_row("full-new-1|new|payment|P0", 1, 2.0, 1000),
               reply_row("full-new-1|new|payment|P0", 2, 4.0, 1200),
               reply_row("full-new-1|new|payment|P1", 1, 6.0, 900),
               reply_row("full-new-1|new|payment|P9", 1, 99.0, 99999)]          # not a complete unit: ignored
    timing = build(tmp_path, runs, replies).kinds["payment"].timing
    assert timing.calls == 3 and timing.tokens_per_case == (1000 + 1200 + 900) / 2
    assert timing.case_seconds_median == 6.0 and timing.call_seconds_median == 4.0
    assert timing.call_seconds_p95 > 5.0 and timing.case_seconds_p95 >= 6.0


def test_a_reply_saved_twice_is_counted_once_by_its_key(tmp_path):
    runs = [agent_row("payment", "P0", metrics())]
    same = reply_row("full-new-1|new|payment|P0", 1, 2.0, 1000)
    replies = [same, dict(same)]
    assert build(tmp_path, runs, replies).kinds["payment"].timing.calls == 1


def test_turns_that_ended_with_no_action_are_counted_and_so_are_those_after_a_failed_action(tmp_path):
    ended = "model_ended_turn_without_further_action"
    failed = [{"turn": 1, "action": "retry_payment", "outcome": "executed", "result_status": "failed"}]
    runs = [agent_row("payment", "P0", metrics(), actions=failed, close_reason=ended),
            agent_row("payment", "P1", metrics(), actions=[{"turn": 1, "action": "retry_payment",
                                                            "outcome": "executed", "result_status": "success"}],
                      close_reason=ended),
            agent_row("payment", "P2", metrics())]
    agent = build(tmp_path, runs).kinds["payment"].agent
    assert agent.no_action == 2 and agent.no_action_after_fail == 1


def test_nothing_complete_gives_an_honest_empty_report_not_an_error(tmp_path):
    report = build(tmp_path, [])
    text = fr.format_full_report(report)
    assert "0 of 8" in text and "0 of 6" in text
    assert report.kinds["payment"].agent is None


def test_every_number_is_marked_live_or_simulated_and_the_limits_are_stated(tmp_path):
    text = fr.format_full_report(build(tmp_path, all_runs("payment", PAYMENT_ROWS, "transaction_id", {"P0"}),
                                       [reply_row("full-new-1|new|payment|P0", 1, 2.0, 1000)]))
    assert "[live]" in text and "[simulated]" in text
    assert "agent: live model replies" in text and "baselines: scripted rules" in text
    assert "retry_once" in text and "try_every_action" in text
    assert "discount size does not change" in text.lower() or "does not affect success" in text.lower()
    assert "waiting for approval counts as not recovered" in text.lower()
    assert "one run per case" in text.lower()


def test_the_report_never_prints_a_message_text_or_an_id_list(tmp_path):
    runs = all_runs("payment", PAYMENT_ROWS, "transaction_id", {"P0"})
    text = fr.format_full_report(build(tmp_path, runs))
    assert "network timeout" not in text and "P3" not in text


def test_the_stage_is_built_and_the_other_full_stages_are_kept_but_not_built():
    stages = {s.name: s for s in lp.build_stages()}
    assert stages["full-new-1"].built is True and len(stages["full-new-1"].units) == 110
    for name in ("full-old-1", "full-new-2", "full-new-3"):
        assert stages[name].built is False and len(stages[name].units) == 110
