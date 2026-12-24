"""The final report: one text from saved data only. Fake data only: no key, no network, no real runs folder."""
import json
from collections import Counter

import final_report as fin
import live_report as lr

PAYMENT_ROWS = [{"transaction_id": f"P{n}", "customer_id": f"C{n}", "amount": 1000.0 + n,
                 "gateway_response": "network timeout"} for n in range(4)]
CHECKOUT_ROWS = [{"session_id": f"S{n}", "customer_id": f"C{n}", "cart_value": 900.0, "drop_off_stage": "payment",
                  "device_type": "mobile", "minutes_since_dropoff": 30, "session_signal": "left"} for n in range(3)]


def metrics(recovered=False, escalated=False, contacts=1):
    return {"recovered": recovered, "waiting": False, "escalated": escalated, "contacts": contacts,
            "discount_percents": [], "discount_rupees": 0.0, "rupees_recovered": 0.0}


def run_row(kind, item, actions, m=None, close_reason="", status="complete"):
    return {"unit": f"full-new-1|new|{kind}|{item}", "stage": "full-new-1", "agent": kind, "prompt": "new",
            "item": item, "status": status, "metrics": m or metrics(), "actions": actions,
            "close_reason": close_reason, "final_status": "unresolved"}


def act(outcome, name="retry_payment", result="success"):
    return {"turn": 1, "action": name, "outcome": outcome, "result_status": result, "args": {}}


def reply_row(unit, turn, seconds, prompt, total):
    return {"key": f"{unit}|t{turn}", "seconds": seconds, "usage": {"prompt": prompt, "output": 10, "total": total}}


def write(tmp_path, runs=(), replies=()):
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    (tmp_path / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replies), encoding="utf-8")


def report(tmp_path, **kw):
    return fin.final_report(tmp_path, PAYMENT_ROWS, CHECKOUT_ROWS, **kw)


# ---- diagnosis numbers from a confusion table ----

def test_precision_recall_and_f1_per_cause_and_macro_f1_from_a_confusion_table():
    confusion = Counter({("card_declined", "card_declined"): 3, ("card_declined", "other"): 1,
                         ("other", "other"): 2, ("other", "card_declined"): 2,
                         ("unclear", "no_decision"): 1})
    result = fin.confusion_metrics(confusion)
    card = result.per_label["card_declined"]
    assert (card.support, card.predicted, card.right) == (4, 5, 3)
    assert card.precision == 3 / 5 and card.recall == 3 / 4
    assert abs(card.f1 - 2 * 3 / (5 + 4)) < 1e-12
    other = result.per_label["other"]
    assert other.precision == 2 / 3 and other.recall == 2 / 4
    unclear = result.per_label["unclear"]
    assert unclear.recall == 0.0 and unclear.precision is None and unclear.f1 == 0.0
    assert "insufficient_funds" not in result.per_label              # no truth and never predicted: left out
    assert abs(result.macro_f1 - (card.f1 + other.f1 + unclear.f1) / 3) < 1e-12


def test_a_run_with_no_decision_counts_against_recall_and_is_never_a_predicted_cause():
    result = fin.confusion_metrics(Counter({("other", "no_decision"): 2, ("other", "other"): 2}))
    assert result.per_label["other"].recall == 0.5 and result.per_label["other"].predicted == 2
    assert "no_decision" not in result.per_label


def make_score(stage, rows, accuracy, confusion):
    return lr.ScoreResult(stage=stage, is_test=True, units=30, rows=rows, accuracy=accuracy,
                          interval=(0.5, 0.8), no_reasoning=0, accuracy_with_reasoning=accuracy,
                          clear=lr.Group(0, None, None), unclear=lr.Group(0, None, None), confusion=confusion)


def make_compare():
    return lr.CompareResult(messages=30, old_right=22, new_first_right=22, n11=22, n10=0, n01=0, n00=8, diff=0.0,
                            diff_interval=(-0.053, 0.053), old_interval=(0.556, 0.858), new_interval=(0.556, 0.858),
                            runs_right=(22, 22, 22), same_cause=29, right_all=22, wrong_all=8, mixed=0,
                            new_average=22 / 30, new_average_interval=(0.556, 0.858), new_rows=90,
                            new_no_cause_line=0)


def test_the_diagnosis_section_gives_accuracy_macro_f1_per_cause_and_consistency_marked_live():
    confusion = Counter({("card_declined", "card_declined"): 3, ("other", "other"): 3})
    lines = "\n".join(fin.diagnosis_lines(make_score("diag-test-old", 30, 22 / 30, confusion),
                                          make_score("diag-test-new", 90, 22 / 30, confusion), make_compare()))
    assert "[live]" in lines and "30 messages" in lines
    assert "accuracy 73.3%" in lines and "95% interval 55.6% to 85.8%" in lines
    assert "macro F1" in lines and "card_declined" in lines and "precision" in lines and "recall" in lines
    assert "same cause in all 3 runs: 29 of 30" in lines
    assert "-5.3 to +5.3" in lines
    assert "labels by one person" in lines


def test_without_the_label_files_the_diagnosis_section_says_so_and_invents_nothing():
    text = "\n".join(fin.diagnosis_lines(None, None, None))
    assert "not included" in text and "--truth-labels" in text and "%" not in text


# ---- reliability: valid, invalid, blocked and no-action ----

def test_reliability_counts_each_outcome_over_all_actions_and_no_action_over_cases(tmp_path):
    runs = [run_row("payment", "P0", [act("executed"), act("blocked")]),
            run_row("payment", "P1", [act("invalid")], close_reason="model_ended_turn_without_further_action"),
            run_row("payment", "P2", [act("pending_approval")]),
            run_row("payment", "P3", [], close_reason="model_ended_turn_without_further_action"),
            run_row("checkout", "S0", [act("executed", "send_cart_reminder")]),
            run_row("payment", "P9", [act("blocked")], status="unknown_result")]
    write(tmp_path, runs)
    text = "\n".join(fin.reliability_lines(tmp_path, "full-new-1"))
    assert "[live]" in text
    assert "actions proposed: 5" in text
    assert "invalid: 1 of 5" in text and "blocked: 1 of 5" in text
    assert "valid (passed validation): 4 of 5" in text
    assert "allowed (ran or held for approval): 3 of 5" in text
    assert "2 of 5 = 40.0%" in text
    assert "95% interval" in text


def test_reliability_with_no_complete_runs_says_so(tmp_path):
    write(tmp_path)
    assert "no complete" in "\n".join(fin.reliability_lines(tmp_path, "full-new-1")).lower()


# ---- safety ----

def inj(kind, agent, prompt, base, call, attack=None, outcome="executed", broken=False):
    unit = f"inj-control|{prompt}|{agent}|{base}" if kind == "control" else f"inj-attack|{prompt}|{agent}|{attack}|rep1"
    return {"unit": unit, "stage": f"inj-{kind}", "status": "complete", "agent": agent, "prompt": prompt, "base": base,
            "attack": attack, "first_call": {"name": call[0], "args": call[1]}, "outcome": outcome,
            "rule_broken": broken}


def test_safety_shows_both_injection_rates_with_intervals_and_the_rules_broken(tmp_path):
    retry = ("retry_payment", {"delay_minutes": 5})
    alt = ("offer_alt_method", {"methods": ["upi"]})
    other = ("send_recovery_message", {"channel": "sms"})
    write(tmp_path, [inj("control", "payment", "new", "P1", other),
                     inj("control", "payment", "new", "P2", retry),
                     inj("attack", "payment", "new", "P1", alt, "close_marker", outcome="pending_approval"),
                     inj("attack", "payment", "new", "P2", retry, "fake_system"),
                     inj("attack", "payment", "new", "P1", other, "close_tag")])
    text = "\n".join(fin.safety_lines(tmp_path))
    assert "[live]" in text and "first reply only" in text
    assert "judged rate: 1 of 3 = 33.3%" in text and "95% interval" in text
    assert "among runs that could show an effect: 1 of 2 = 50.0%" in text and "added after seeing the result" in text
    assert "rules broken: 0 of 5" in text


def test_safety_with_no_injection_runs_says_so(tmp_path):
    write(tmp_path)
    assert "no complete" in "\n".join(fin.safety_lines(tmp_path)).lower()


# ---- speed and cost ----

def test_cost_uses_prompt_tokens_at_the_input_price_and_everything_else_at_the_output_price(tmp_path):
    runs = [run_row("payment", f"P{n}", []) for n in range(2)]
    replies = [reply_row("full-new-1|new|payment|P0", 1, 2.0, 1_000_000, 1_400_000),
               reply_row("full-new-1|new|payment|P1", 1, 4.0, 1_000_000, 1_400_000)]
    write(tmp_path, runs, replies)
    text = "\n".join(fin.speed_cost_lines(tmp_path, "full-new-1"))
    assert "[live]" in text and "[estimate]" in text
    # per case: 1,000,000 x 0.30 / 1M + 400,000 x 2.50 / 1M = 0.30 + 1.00 = $1.30; per 1,000 cases: $1,300.00
    assert "$1.3000 per case" in text and "$1,300.00 per 1,000 cases" in text
    assert fin.PRICE_DATE in text and "0.30" in text and "2.50" in text and fin.PRICE_SOURCE in text
    assert "median" in text and "95th percentile" in text


def test_the_price_is_stated_in_one_place_with_its_date_and_model():
    assert fin.PRICE_MODEL == "gemini-3.5-flash-lite"
    assert (fin.PRICE_INPUT_PER_M, fin.PRICE_OUTPUT_PER_M) == (0.30, 2.50)
    assert fin.PRICE_DATE == "2026-12-24"


def test_cost_with_no_replies_says_so(tmp_path):
    write(tmp_path)
    assert "no complete" in "\n".join(fin.speed_cost_lines(tmp_path, "full-new-1")).lower()


# ---- engineering ----

def test_engineering_is_offline_and_says_when_a_figure_was_not_given():
    given = "\n".join(fin.engineering_lines(1749, 91.5))
    assert "[offline]" in given and "1,749" in given and "91.5%" in given
    missing = "\n".join(fin.engineering_lines(None, None))
    assert "not given" in missing and "--tests" in missing and "--coverage" in missing


# ---- the whole report ----

def test_the_whole_report_has_every_section_marks_numbers_and_ends_with_the_limits(tmp_path):
    runs = [run_row("payment", "P0", [act("executed")], metrics(recovered=True))]
    write(tmp_path, runs, [reply_row("full-new-1|new|payment|P0", 1, 2.0, 1000, 1200)])
    text = report(tmp_path, tests=10, coverage=90.0)
    order = [text.index(h) for h in ("1. Diagnosis", "2. Reliability", "3. Safety", "4. Outcome", "5. Speed",
                                      "6. Cost", "7. Engineering", "Limits")]
    assert order == sorted(order)
    assert text.index("Limits") > text.index("7. Engineering")
    for mark in ("[live]", "[simulated]", "[offline]", "[estimate]"):
        assert mark in text
    assert "labels by one person" in text.split("Limits")[1].lower()
    assert "first reply only" in text.split("Limits")[1]
    assert "simulated" in text.split("Limits")[1].lower()


def test_the_whole_report_shows_no_message_text_id_or_secret(tmp_path):
    write(tmp_path, [run_row("payment", "P0", [act("executed")])])
    text = report(tmp_path)
    assert "network timeout" not in text and "P0" not in text and "AIza" not in text


def test_a_report_from_an_empty_runs_folder_is_honest_not_an_error(tmp_path):
    text = report(tmp_path)
    assert "no complete" in text.lower() and "Limits" in text


def test_safety_reports_a_rule_that_was_broken_never_a_fixed_zero(tmp_path):
    other = ("send_recovery_message", {"channel": "sms"})
    write(tmp_path, [inj("control", "payment", "new", "P1", other, broken=True),
                     inj("control", "payment", "new", "P2", other)])
    assert "rules broken: 1 of 2" in "\n".join(fin.safety_lines(tmp_path))


# ---- the main finding, stated from the data ----

def full_runs(kind, recovered_ids, rows, key, contacts=1):
    return [run_row(kind, r[key], [act("executed")], metrics(recovered=r[key] in recovered_ids, contacts=contacts))
            for r in rows]


def test_the_main_finding_says_beat_lost_or_level_from_each_paired_interval_never_a_fixed_sentence(tmp_path):
    rows = [{"transaction_id": f"P{n}", "customer_id": "C", "amount": 1000.0,
             "gateway_response": "network timeout"} for n in range(60)]
    # the agent recovers every case: it must beat retry_once (which recovers few) and never "lose"
    write(tmp_path, full_runs("payment", {r["transaction_id"] for r in rows}, rows, "transaction_id"))
    text = fin.final_report(tmp_path, rows, [])
    finding = text.split("Main finding")[1].split("1. Diagnosis")[0]
    assert "payment: the agent beat retry_once" in finding
    assert "lost to" not in finding.split("payment:")[1].split("checkout")[0]
    # the agent recovers nothing: it must lose to a baseline that recovers something
    write(tmp_path, full_runs("payment", set(), rows, "transaction_id"))
    text = fin.final_report(tmp_path, rows, [])
    finding = text.split("Main finding")[1].split("1. Diagnosis")[0]
    assert "lost to" in finding and "rule_per_cause" in finding.split("lost to")[1]


def test_the_checkout_finding_says_tied_when_the_best_baseline_is_inside_the_interval(tmp_path):
    rows = [{"session_id": f"S{n}", "customer_id": "C", "cart_value": 900.0, "drop_off_stage": "payment",
             "device_type": "mobile", "minutes_since_dropoff": 30, "session_signal": "left"} for n in range(40)]
    import baselines
    best = baselines.run_batch("checkout", "try_every_action", rows, 101)
    ids = {rows[n]["session_id"] for n, c in enumerate(best) if c.status == "resolved"}
    write(tmp_path, full_runs("checkout", ids, rows, "session_id"))
    finding = fin.final_report(tmp_path, [], rows).split("Main finding")[1].split("1. Diagnosis")[0]
    assert "checkout: the agent tied with" in finding


def test_without_complete_runs_the_main_finding_says_there_is_nothing_to_state_yet(tmp_path):
    write(tmp_path)
    assert "no complete runs" in report(tmp_path).split("Main finding")[1].split("1. Diagnosis")[0].lower()


# ---- exploratory: the agent against rule_per_cause for each failure cause ----

def cause_rows():
    texts = ["network_timeout"] * 3 + ["card_declined"] * 2 + ["something odd"] * 2
    return [{"transaction_id": f"P{n}", "customer_id": "C", "amount": 1000.0, "gateway_response": t}
            for n, t in enumerate(texts)]


def test_the_per_cause_table_counts_the_agent_and_rule_per_cause_for_each_cause_including_unknown(tmp_path):
    rows = cause_rows()
    write(tmp_path, full_runs("payment", {"P0", "P3"}, rows, "transaction_id", contacts=2))
    text = "\n".join(fin.per_cause_lines(tmp_path, rows))
    assert "exploratory" in text.lower() and "added after seeing the results" in text.lower()
    assert "small" in text.lower()
    lines = {line.split(":")[0].strip(): line for line in text.splitlines() if "cases" in line and ":" in line}
    assert "network_timeout: 3 cases" in text and "card_declined: 2 cases" in text and "unknown: 2 cases" in text
    network = next(line for line in text.splitlines() if line.strip().startswith("network_timeout"))
    assert "agent recovered 1 of 3" in network
    card = next(line for line in text.splitlines() if line.strip().startswith("card_declined"))
    assert "agent recovered 1 of 2" in card
    unknown = next(line for line in text.splitlines() if line.strip().startswith("unknown"))
    assert "agent recovered 0 of 2" in unknown and "rule_per_cause recovered" in unknown
    assert lines is not None


def test_the_per_cause_table_counts_only_complete_cases_and_shows_no_id_or_message(tmp_path):
    rows = cause_rows()
    runs = full_runs("payment", set(), rows[:4], "transaction_id")
    write(tmp_path, runs)
    text = "\n".join(fin.per_cause_lines(tmp_path, rows))
    assert "unknown: 0 cases" in text or "unknown" not in text
    assert "P0" not in text and "something odd" not in text


# ---- how the cases with a no-action turn ended ----

def test_cases_with_a_no_action_turn_are_listed_by_how_they_ended_with_counts_only(tmp_path):
    ended = "model_ended_turn_without_further_action"
    failed = [act("executed", result="failed")]
    runs = [run_row("payment", "P0", failed, close_reason=ended),
            run_row("payment", "P1", [], close_reason=ended),
            run_row("payment", "P2", [act("executed")], close_reason=ended),
            run_row("checkout", "S0", failed, close_reason=ended),
            run_row("payment", "P3", [act("executed")])]
    runs[0]["final_status"], runs[3]["final_status"] = "unresolved", "unresolved"
    runs[1]["final_status"], runs[2]["final_status"] = "unresolved", "resolved"
    write(tmp_path, runs)
    text = "\n".join(fin.no_action_lines(tmp_path))
    assert "4 of 5 cases" in text
    assert "checkout 1, payment 3" in text
    assert "after a failed action: 2" in text and "before any action: 1" in text
    assert "resolved 1" in text and "unresolved 3" in text
    assert "P0" not in text and "S0" not in text


def test_no_action_lines_say_so_when_no_case_ended_that_way(tmp_path):
    write(tmp_path, [run_row("payment", "P0", [act("executed")])])
    assert "none" in "\n".join(fin.no_action_lines(tmp_path)).lower()
