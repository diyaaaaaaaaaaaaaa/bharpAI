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
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import api
import audit_log
import limits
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


# ------------------------------------------------------------------------- reasoning


def test_reasoning_is_plain_text_kept_exactly_and_control_characters_are_removed():
    nasty = '<script>alert("hi")</script> <img src=x onerror=alert(1)> & "quotes" \u2028 </div>'
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text=nasty)]), case, payment_spy())
    assert _reasoning(case)[0]["text"] == nasty                           # stored as sent, never rewritten as HTML
    case = make_payment_case()
    run_payment(FakeLLM([Turn(text="line one\nline\ttwo\x00\x1b[31m red\x07 done")]), case, payment_spy())
    assert _reasoning(case)[0]["text"] == "line one\nline\ttwo[31m red done"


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


# ----------------------------------------------------------------------- masked codes

CODE_FORMAT = re.compile(r"^BH-\*{8}[A-HJ-NP-Z2-9]{2}$")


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


# ------------------------------------------------------------ saved results and the API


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
