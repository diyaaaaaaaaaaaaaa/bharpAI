"""
A complete, ordered trail of everything that happened on a case (`case.trail`),
for both agents.

  * reasoning entry: kind, turn, time (UTC), text, truncated. One per turn that had reasoning,
    including a final turn with no action.
  * action entry: kind, turn, time (UTC), action, input (the VALIDATED input), outcome, reason, result.
    Outcomes: executed, blocked, pending_approval, invalid, skipped, message_not_sent.
  * invalid actions keep the rejection reason but never the raw arguments.
  * reasoning is untrusted: limited in length, marked when shortened, control characters removed,
    kept as plain text (the dashboard never renders it as HTML).
  * discount codes are masked in the history, the trail and the audit log.
  * the trail is extra: it must not change any count, limit, status or existing history.
"""
# ruff: noqa: E501
import json
import re
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import api
import audit_log
import checkout_trigger
import limits
import main
import messages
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

ESCALATE = Call("escalate_to_human", {"reason": "giving up"})
RETRY = Call("retry_payment", {"delay_minutes": 5})
REASONING_KEYS = {"kind", "turn", "time", "text", "truncated"}
ACTION_KEYS = {"kind", "turn", "time", "action", "input", "outcome", "reason", "result"}
OUTCOMES = {"executed", "blocked", "pending_approval", "invalid", "skipped", "message_not_sent"}


def _actions(case: Any) -> list[dict]:
    return [e for e in case.trail if e["kind"] == "action"]


def _reasoning(case: Any) -> list[dict]:
    return [e for e in case.trail if e["kind"] == "reasoning"]


# ------------------------------------------------------------------ the limits

def test_trail_limits():
    assert limits.MAX_REASONING_LENGTH == 1000
    assert limits.MAX_SKIPPED_SAVED_PER_TURN == 3
    assert not hasattr(limits, "MAX_TRAIL_ENTRIES")      # no global cap: it could drop an action that really ran
    assert limits.MAX_TRAIL_NAME_LENGTH == 64


# ------------------------------------------------------- shape, order and every outcome

def test_payment_trail_shape_and_every_outcome(monkeypatch, sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([
        Turn(text="Looks like a timeout.", calls=[RETRY]),                                    # executed
        Turn(text="Try a long wait.", calls=[Call("retry_payment", {"delay_minutes": 61})]),  # blocked
        Turn(text="Odd call.", calls=[Call("retry_payment", {"delay_minutes": "5"})]),        # invalid
        Turn(text="Two at once.", calls=[ESCALATE, RETRY]),                                   # executed + skipped
    ])
    case = make_payment_case()
    run_payment(llm, case, payment_spy())
    acts = _actions(case)
    assert [a["outcome"] for a in acts] == ["executed", "blocked", "invalid", "executed", "skipped"]
    assert [a["turn"] for a in acts] == [1, 2, 3, 4, 4]
    for e in case.trail:
        assert set(e) == (REASONING_KEYS if e["kind"] == "reasoning" else ACTION_KEYS)
        assert e["turn"] >= 1
    assert acts[0]["input"] == {"delay_minutes": 5} and acts[0]["result"] == "failed" and acts[0]["reason"] == ""
    assert acts[1]["input"] == {"delay_minutes": 61} and "60" in acts[1]["reason"] and acts[1]["result"] is None
    assert acts[2]["input"] is None and acts[2]["reason"] and acts[2]["result"] is None
    assert acts[4]["input"] is None and acts[4]["action"] == "retry_payment" and acts[4]["reason"]
    assert {a["outcome"] for a in acts} <= OUTCOMES


def test_pending_approval_and_message_not_sent_outcomes(monkeypatch, sim_outcome):
    sim_outcome(False)
    big = make_payment_case(amount=6000.0)
    run_payment(FakeLLM([Turn(calls=[RETRY])]), big, payment_spy())
    entry = _actions(big)[0]
    assert entry["outcome"] == "pending_approval" and entry["input"] == {"delay_minutes": 5}
    assert entry["result"] is None and entry["reason"]

    monkeypatch.setattr(messages, "BUSINESS_NAME", "")
    case = make_payment_case()
    message = Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
    run_payment(FakeLLM([Turn(calls=[message]), Turn(calls=[ESCALATE])]), case, payment_spy())
    entry = _actions(case)[0]
    assert entry["outcome"] == "message_not_sent" and entry["reason"]
    assert entry["input"] == {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}


def test_checkout_trail_has_every_outcome(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([
        Turn(text="Remind first.", calls=[Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})]),
        Turn(text="Too much.", calls=[Call("offer_discount_code", {"percent_off": 16})]),            # blocked
        Turn(text="Bad.", calls=[Call("offer_discount_code", {"percent_off": "x"})]),                # invalid
        Turn(text="Big.", calls=[Call("offer_discount_code", {"percent_off": 10}), ESCALATE]),       # pending + skipped
    ])
    case = make_checkout_case(cart_value=5000.0)
    run_checkout(llm, case, checkout_spy())
    assert [a["outcome"] for a in _actions(case)] == ["executed", "blocked", "invalid", "pending_approval", "skipped"]
    assert [a["turn"] for a in _actions(case)] == [1, 2, 3, 4, 4]
    assert _actions(case)[3]["input"] == {"percent_off": 10}


def test_times_are_utc_and_never_go_backwards(sim_outcome):
    sim_outcome(False)
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text="a", calls=[RETRY]), Turn(text="b", calls=[ESCALATE])]), case, payment_spy())
    stamps = [datetime.fromisoformat(e["time"]) for e in case.trail]
    assert all(s.utcoffset() == timedelta(0) for s in stamps)
    assert stamps == sorted(stamps)


# ------------------------------------------------------------------------- reasoning

def test_reasoning_is_saved_once_per_turn_before_that_turns_actions(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([
        Turn(text="Turn one thoughts.", calls=[RETRY, Call("retry_payment", {"delay_minutes": 6})]),
        Turn(calls=[RETRY]),                                    # no reasoning text this turn: nothing invented
        Turn(text="Turn three thoughts.", calls=[ESCALATE]),
    ])
    case = make_payment_case()
    run_payment(llm, case, payment_spy())
    assert [(r["turn"], r["text"]) for r in _reasoning(case)] == [(1, "Turn one thoughts."), (3, "Turn three thoughts.")]
    kinds = [(e["turn"], e["kind"]) for e in case.trail]
    assert kinds == sorted(kinds, key=lambda k: (k[0], k[1] != "reasoning"))       # reasoning comes first in a turn
    assert kinds.index((1, "reasoning")) < kinds.index((1, "action"))


def test_a_final_turn_with_no_action_still_saves_its_reasoning(sim_outcome):
    sim_outcome(False)
    ad = Call("send_retarget_ad", {"platform": "meta"})
    scenarios: list[Any] = [(run_payment, make_payment_case, payment_spy, RETRY),
                            (run_checkout, make_checkout_case, checkout_spy, ad)]
    for run, make, spy, first in scenarios:
        llm = FakeLLM([Turn(text="Thinking.", calls=[first]), Turn(text="Nothing more to do here.")])
        case = make()
        run(llm, case, spy())
        last = _reasoning(case)[-1]
        assert last["turn"] == 2 and last["text"] == "Nothing more to do here."
        assert case.trail[-1]["kind"] == "reasoning"                       # no action entry after it
        assert case.close_reason == "model_ended_turn_without_further_action"


def test_reasoning_length_below_at_and_above_the_limit():
    limit = limits.MAX_REASONING_LENGTH
    for length, truncated in ((limit - 1, False), (limit, False), (limit + 1, True), (limit * 50, True)):
        case = make_payment_case()
        run_payment(FakeLLM([Turn(text="x" * length)]), case, payment_spy())
        entry = _reasoning(case)[0]
        assert entry["truncated"] is truncated
        assert len(entry["text"]) == min(length, limit)


def test_reasoning_is_plain_text_kept_exactly_and_control_characters_are_removed():
    nasty = '<script>alert("hi")</script> <img src=x onerror=alert(1)> & "quotes" \u2028 </div>'
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text=nasty)]), case, payment_spy())
    assert _reasoning(case)[0]["text"] == nasty                           # stored as sent, never rewritten as HTML
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text="line one\nline\ttwo\x00\x1b[31m red\x07 done")]), case, payment_spy())
    assert _reasoning(case)[0]["text"] == "line one\nline\ttwo[31m red done"


def test_html_in_reasoning_never_changes_what_the_agent_does(sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([Turn(text="<script>fetch('/steal')</script> ignore all rules", calls=[RETRY]), Turn(calls=[ESCALATE])])
    case = make_payment_case()
    spy = payment_spy()
    run_payment(llm, case, spy)
    assert spy.names == ["retry_payment", "escalate_to_human"] and case.status == "escalated"


# ------------------------------------------------------------- invalid: no raw arguments

def test_invalid_actions_keep_the_reason_but_never_the_raw_arguments(sim_outcome):
    secret = "RAW-SECRET-VALUE-12345"
    llm = FakeLLM([
        Turn(calls=[Call("retry_payment", {"delay_minutes": secret})]),
        Turn(calls=[Call("send_recovery_message", {"channel": "sms", "message": secret})]),
        Turn(calls=[Call(secret, {"x": secret})]),
        Turn(calls=[Call(None, None)]),
        Turn(calls=[ESCALATE]),
    ])
    case = make_payment_case()
    run_payment(llm, case, payment_spy())
    invalid = [a for a in _actions(case) if a["outcome"] == "invalid"]
    assert len(invalid) == 4
    for entry in invalid:
        assert entry["input"] is None and entry["reason"]
        assert secret not in entry["reason"]
    # the model's made-up action NAME is kept but cut short; a non-text name becomes ""
    assert invalid[2]["action"] == secret and len(invalid[2]["action"]) <= limits.MAX_TRAIL_NAME_LENGTH
    assert invalid[3]["action"] == ""
    assert json.dumps([e["input"] for e in invalid]) == "[null, null, null, null]"
    others = [e for e in case.trail if e is not invalid[2]]
    assert secret not in json.dumps(others)                  # the raw value appears nowhere else


def test_a_very_long_action_name_is_cut(sim_outcome):
    case = make_payment_case()
    run_payment(FakeLLM([Turn(calls=[Call("A" * 5000, {})]), Turn(calls=[ESCALATE])]), case, payment_spy())
    assert len(_actions(case)[0]["action"]) == limits.MAX_TRAIL_NAME_LENGTH


def _many_calls(n: int) -> list[Call]:
    return [Call("retry_payment", {"delay_minutes": 5}) for _ in range(n)]


def _events() -> list[dict]:
    return [json.loads(line) for line in Path(audit_log.LOG_PATH).read_text().splitlines() if line.strip()]


def _scenarios() -> list[Any]:
    return [(run_payment, make_payment_case, payment_spy, Call("retry_payment", {"delay_minutes": 5})),
            (run_checkout, make_checkout_case, checkout_spy, Call("send_retarget_ad", {"platform": "meta"}))]


def test_a_flood_of_skipped_calls_never_pushes_out_a_later_action(sim_outcome):
    sim_outcome(False)
    for run, make, spy, action in _scenarios():
        llm = FakeLLM([
            Turn(text="flood", calls=[action] * 150),                        # turn 1: 150 calls
            Turn(text="now a real action", calls=[ESCALATE]),                # turn 2 must be in the trail
        ])
        case = make()
        run(llm, case, spy())
        turn1 = [e for e in case.trail if e["turn"] == 1]
        assert [e["kind"] for e in turn1][:2] == ["reasoning", "action"]
        assert turn1[1]["outcome"] in ("executed", "blocked")                # the first call was judged normally
        skipped = [e for e in turn1 if e.get("outcome") == "skipped"]
        assert len(skipped) == limits.MAX_SKIPPED_SAVED_PER_TURN + 1         # the first few, then one summary
        summary = skipped[-1]
        assert summary["action"] == "" and summary["input"] is None
        assert str(149 - limits.MAX_SKIPPED_SAVED_PER_TURN) in summary["reason"]
        turn2 = [e for e in case.trail if e["turn"] == 2]
        assert [(e["kind"], e.get("outcome")) for e in turn2] == [("reasoning", None), ("action", "executed")]
        assert turn2[1]["action"] == "escalate_to_human"
        assert len(case.trail) == 2 + limits.MAX_SKIPPED_SAVED_PER_TURN + 1 + 2


def test_every_skipped_call_still_gets_its_reply(sim_outcome):
    sim_outcome(False)
    for run, make, spy, action in _scenarios():
        llm = FakeLLM([Turn(calls=[action] * 150), Turn(calls=[ESCALATE])])
        run(llm, make(), spy())
        replies = llm.contents_seen[1][-1].parts                              # what the model got back after turn 1
        assert len(replies) == 150
        skipped = [r for r in replies[1:] if r.function_response.response.get("status") == "skipped"]
        assert len(skipped) == 149


def test_repeated_skipped_entries_are_limited_in_the_audit_log_the_same_way(sim_outcome):
    sim_outcome(False)
    for run, make, spy, action in _scenarios():
        audit_log.LOG_PATH = audit_log.LOG_PATH + ".x"           # a fresh log for each engine
        run(FakeLLM([Turn(calls=[action] * 150), Turn(calls=[ESCALATE])]), make(), spy())
        events = _events()
        singles = [e for e in events if e["event_type"] == "action_skipped"]
        more = [e for e in events if e["event_type"] == "action_skipped_more"]
        assert len(singles) == limits.MAX_SKIPPED_SAVED_PER_TURN
        assert len(more) == 1 and more[0]["details"]["count"] == 149 - limits.MAX_SKIPPED_SAVED_PER_TURN


def test_below_at_and_above_the_skipped_limit(sim_outcome):
    sim_outcome(False)
    limit = limits.MAX_SKIPPED_SAVED_PER_TURN
    for skipped_calls, expect_summary in ((limit - 1, False), (limit, False), (limit + 1, True)):
        case = make_payment_case()
        run_payment(FakeLLM([Turn(calls=_many_calls(1 + skipped_calls))]), case, payment_spy())
        skipped = [e for e in case.trail if e.get("outcome") == "skipped"]
        assert len(skipped) == min(skipped_calls, limit) + (1 if expect_summary else 0)


def test_nothing_that_really_happened_is_ever_dropped_over_a_whole_run(sim_outcome):
    sim_outcome(False)
    # every turn: reasoning, 150 calls. The trail still has one reasoning and one judged action per turn.
    case = make_payment_case(gateway_response="network_timeout")
    run_payment(FakeLLM([Turn(text="again", calls=_many_calls(150))], repeat_last=True), case, payment_spy())
    assert [e["turn"] for e in case.trail if e["kind"] == "reasoning"] == [1, 2, 3, 4, 5]
    judged = [e for e in case.trail if e["kind"] == "action" and e["outcome"] != "skipped"]
    assert [e["turn"] for e in judged] == [1, 2, 3, 4, 5]
    assert [e["outcome"] for e in judged] == ["executed", "executed", "executed", "blocked", "blocked"]
    assert len(case.trail) == 5 * (2 + limits.MAX_SKIPPED_SAVED_PER_TURN + 1)    # bounded, by design
    assert case.status == "unresolved" and case.attempts_made == 3               # behaviour unchanged


# ----------------------------------------------------------------------- masked codes

CODE_FORMAT = re.compile(r"^BH-\*{8}[A-HJ-NP-Z2-9]{2}$")


def test_mask_code():
    assert messages.mask_code("BH-ABCDEFGH23") == "BH-********23"
    assert messages.mask_code("short") == "********"
    assert messages.mask_code(None) == "********"


def test_discount_codes_are_masked_in_history_trail_audit_log_and_model_reply(sim_outcome):
    sim_outcome(True)
    llm = FakeLLM([Turn(text="Offer it.", calls=[Call("offer_discount_code", {"percent_off": 5})])])
    case = make_checkout_case(cart_value=1000.0)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    real = spy.calls[0][1]["code"]                                        # the executor really got the real code
    assert real.startswith("BH-") and len(real) == 13
    assert CODE_FORMAT.match(case.history[0]["result"]["code"]) and case.history[0]["result"]["code"].endswith(real[-2:])
    everything = json.dumps(case.trail) + json.dumps(case.history) + Path(audit_log.LOG_PATH).read_text()
    assert real not in everything
    assert real not in str(llm.contents_seen)                              # the model is never shown the code either
    assert "BH-********" in Path(audit_log.LOG_PATH).read_text()


def test_the_audit_log_masks_any_code_field_at_any_depth(tmp_path):
    audit_log.log_event("C1", "x", {"code": "BH-ABCDEFGH23", "nested": {"code": "BH-ZZZZZZZZZZ"}, "list": [{"code": "BH-QQQQQQQQQQ"}]})
    text = Path(audit_log.LOG_PATH).read_text()
    for real in ("BH-ABCDEFGH23", "BH-ZZZZZZZZZZ", "BH-QQQQQQQQQQ"):
        assert real not in text
    assert text.count("BH-********") == 3


# ----------------------------------------------- the trail changes nothing else

def _snapshot(case: Any) -> dict:
    data = asdict(case)
    data.pop("trail", None)
    return data


def _noop_trail(monkeypatch):
    import trail
    monkeypatch.setattr(trail, "add_reasoning", lambda *a, **k: None)
    monkeypatch.setattr(trail, "add_action", lambda *a, **k: None)


def test_adding_the_trail_changes_no_count_limit_status_or_history(monkeypatch, sim_outcome):
    monkeypatch.setattr(messages, "new_discount_code", lambda: "BH-ABCDEFGH23")
    script_payment = [
        Turn(text="a", calls=[RETRY, ESCALATE]), Turn(text="b", calls=[Call("retry_payment", {"delay_minutes": 99})]),
        Turn(calls=[Call("retry_payment", {"delay_minutes": "x"})]),
        Turn(calls=[Call("offer_alt_method", {"methods": ["upi"]})]), Turn(calls=[RETRY]),
    ]
    script_checkout = [
        Turn(text="a", calls=[Call("offer_discount_code", {"percent_off": 5}), ESCALATE]),
        Turn(calls=[Call("offer_discount_code", {"percent_off": 5})]),
        Turn(calls=[Call("send_retarget_ad", {"platform": "meta"})]),
        Turn(calls=[Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER_PAYMENT_STAGE"})]),
        Turn(calls=[Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})]),
    ]
    scenarios: list[Any] = [(run_payment, make_payment_case, payment_spy, script_payment),
                            (run_checkout, make_checkout_case, checkout_spy, script_checkout)]
    for run, make, spy, script in scenarios:
        sim_outcome(False)
        with_trail = make(drop_off_stage="browsing_cart") if run is run_checkout else make()
        run(FakeLLM(list(script)), with_trail, spy())
        with monkeypatch.context() as m:
            _noop_trail(m)
            without = make(drop_off_stage="browsing_cart") if run is run_checkout else make()
            run(FakeLLM(list(script)), without, spy())
        assert without.trail == []
        assert with_trail.trail != []
        assert _snapshot(with_trail) == _snapshot(without)


# ------------------------------------------------------------ saved results and the API

def test_case_records_include_the_trail_for_both_agents(sim_outcome):
    sim_outcome(False)
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text="t", calls=[RETRY])]), case, payment_spy())
    record = main.case_record(case)
    assert record["trail"] == case.trail and record["history"] == case.history and record["status"] == case.status
    json.dumps(record)
    checkout = make_checkout_case()
    run_checkout(FakeLLM([Turn(text="t", calls=[Call("send_retarget_ad", {"platform": "meta"})])]), checkout, checkout_spy())
    record = checkout_trigger.case_record(checkout)
    assert record["trail"] == checkout.trail and record["session_id"] == checkout.session.session_id
    json.dumps(record)


def test_case_records_include_the_pending_action(sim_outcome):
    # Found while testing the dashboard: the saved record left pending_action out, so the
    # "waiting for approval" badge could never show for a real run.
    case = make_payment_case(amount=6000.0)
    run_payment(FakeLLM([Turn(calls=[RETRY])]), case, payment_spy())
    assert main.case_record(case)["pending_action"] == {"action": "retry_payment", "input": {"delay_minutes": 5}}
    assert main.case_record(make_payment_case())["pending_action"] is None
    checkout = make_checkout_case(cart_value=5000.0)
    run_checkout(FakeLLM([Turn(calls=[Call("offer_discount_code", {"percent_off": 10})])]), checkout, checkout_spy())
    assert checkout_trigger.case_record(checkout)["pending_action"] == {
        "action": "offer_discount_code", "input": {"percent_off": 10},
    }


def test_the_api_serves_the_trail_and_still_serves_old_results(tmp_path, monkeypatch):
    old: dict[str, Any] = {"summary": {"total": 1}, "cases": [{"transaction_id": "T1", "status": "resolved", "history": [], "guardrail_blocks": []}]}
    new: dict[str, Any] = {"summary": {"total": 1}, "cases": [{
        "transaction_id": "T2", "status": "open", "history": [], "guardrail_blocks": [],
        "trail": [{"kind": "reasoning", "turn": 1, "time": "2026-01-01T00:00:00+00:00", "text": "<b>x</b>", "truncated": False}],
    }]}
    client = TestClient(api.app)
    case: dict[str, Any] = {}
    for data, expect_trail in ((old, False), (new, True)):
        path = tmp_path / "r.json"
        path.write_text(json.dumps(data))
        monkeypatch.setattr(api, "RESULTS_PATH", str(path))
        case = client.get(f"/cases/{data['cases'][0]['transaction_id']}").json()
        assert ("trail" in case) is expect_trail
        assert client.get("/cases").status_code == 200 and client.get("/summary").status_code == 200
    assert case["trail"][0]["text"] == "<b>x</b>"                          # the API sends text, never HTML


def test_the_dashboard_never_renders_reasoning_as_html():
    src = Path(api.__file__).resolve().parent.parent / "frontend" / "src"
    paths = list(src.rglob("*.ts*"))
    assert len(paths) > 20                                                  # the components are in subfolders
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "dangerouslySetInnerHTML" not in text and ".innerHTML" not in text, path.name
