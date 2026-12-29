"""
build_dashboard.py turns the saved full run into the two dashboard files. Small made-up runs, no key, no network.
A field the saved run lacks is left out, never filled in.
"""
import json

import pytest
from fastapi.testclient import TestClient

import api
import build_dashboard as bd

PAY = [{"transaction_id": "T1", "customer_id": "C1", "amount": 9000.5, "gateway_response": "network_timeout"},
       {"transaction_id": "T2", "customer_id": "C2", "amount": 100.0, "gateway_response": "odd <b>text</b>"}]
OUT = [{"session_id": "S1", "customer_id": "C3", "cart_value": 4000.0, "drop_off_stage": "payment_details",
        "device_type": "mobile", "minutes_since_dropoff": 5, "session_signal": "left"}]


def step(turn, action, outcome, result=None, reason="", **args):
    return {"turn": turn, "action": action, "outcome": outcome, "reason": reason, "result_status": result, "args": args}


def run_row(agent, item, status, actions, reasoning, turns, close_reason="", contacts=0, rupees=0.0):
    return {"unit": f"full-new-1|new|{agent}|{item}", "stage": "full-new-1", "agent": agent, "item": item,
            "status": "complete", "actions": actions, "reasoning": " ".join(reasoning), "final_status": status,
            "close_reason": close_reason, "turns": turns,
            "metrics": {"recovered": status == "resolved", "waiting": status == "pending_approval",
                        "escalated": status == "escalated", "contacts": contacts, "discount_percents": [],
                        "discount_rupees": 0.0, "rupees_recovered": rupees}}


def reply(agent, item, turn, text, model="model-x"):
    parts = [{"text": text}] if text else []
    return {"key": f"full-new-1|new|{agent}|{item}|t{turn}", "at": f"2026-12-24T14:0{turn}:00+00:00", "model": model,
            "seconds": 1.0, "usage": {"total": 10}, "response": {"candidates": [{"content": {"parts": parts}}]}}


@pytest.fixture
def saved():
    runs = [
        run_row("payment", "T1", "pending_approval", [step(1, "retry_payment", "pending_approval", delay_minutes=5)],
                ["why one"], 1),
        run_row("payment", "T2", "unresolved", [
            step(1, "retry_payment", "executed", "failed", delay_minutes=5),
            step(2, "retry_payment", "blocked", reason="limit reached", delay_minutes=9)],
            ["first", "second"], 3, close_reason="model_ended_turn_without_further_action"),
        run_row("checkout", "S1", "pending_approval", [
            step(1, "send_cart_reminder", "executed", "sent_no_response", channel="email"),
            step(2, "offer_discount_code", "pending_approval", percent_off=10)], ["a", "b"], 2, contacts=1),
    ]
    replies = [reply("payment", "T1", 1, "why one"), reply("payment", "T2", 1, "first"),
               reply("payment", "T2", 2, "second"), reply("payment", "T2", 3, None),
               reply("checkout", "S1", 1, "a"), reply("checkout", "S1", 2, "b")]
    return runs, replies


def write(folder, runs, replies):
    for name, rows in (("runs.jsonl", runs), ("replies.jsonl", replies)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_each_case_has_its_steps_in_order_with_the_reasoning_of_that_turn(saved, tmp_path):
    payment, checkout = bd.build(write(tmp_path, *saved), PAY, OUT)
    case = payment["cases"][1]
    assert [(e["kind"], e["turn"], e.get("text") or e.get("outcome")) for e in case["trail"]] == [
        ("reasoning", 1, "first"), ("action", 1, "executed"), ("reasoning", 2, "second"), ("action", 2, "blocked")]
    assert case["attempts_made"] == 1 and case["retry_limit"] == 1                 # a blocked retry is not an attempt
    assert case["guardrail_blocks"] == [
        {"action": "retry_payment", "input": {"delay_minutes": 9}, "reason": "limit reached"}]
    assert case["close_reason"] == "model_ended_turn_without_further_action"
    assert [e["kind"] for e in checkout["cases"][0]["trail"]] == ["reasoning", "action"] * 2


def test_a_held_action_is_kept_as_not_run_with_its_amount(saved, tmp_path):
    payment, checkout = bd.build(write(tmp_path, *saved), PAY, OUT)
    case = payment["cases"][0]
    assert case["status"] == "pending_approval" and case["attempts_made"] == 0
    assert case["pending_action"] == {"action": "retry_payment", "input": {"delay_minutes": 5}}
    assert case["approval_flags"] == [{**case["pending_action"], "amount": 9000.5}]
    assert checkout["cases"][0]["approval_flags"][0]["discount_value"] == 400.0    # not the cart value
    assert checkout["cases"][0]["discounts_offered"] == 0


def test_fields_the_saved_run_lacks_are_left_out_not_made_up(saved, tmp_path):
    payment, _ = bd.build(write(tmp_path, *saved), PAY, OUT)
    for case in payment["cases"]:
        assert not {"customer_name", "payment_method", "created_at", "history"} & set(case)
        assert all("time" not in e for e in case["trail"] if e["kind"] == "action")
    assert "baseline_avg_resolved" not in payment["summary"]


def test_the_summary_names_the_run_and_every_strategy(saved, tmp_path):
    payment, checkout = bd.build(write(tmp_path, *saved), PAY, OUT)
    assert payment["summary"]["run"] == {"stage": "full-new-1", "date": "2026-12-24", "model": "model-x", "seed": 101,
                                         "simulated_outcomes": True, "synthetic_cases": True}
    assert [s["name"] for s in payment["summary"]["strategies"]] == [
        "agent", "retry_once", "retry_to_limit", "rule_per_cause", "try_every_action"]
    assert len(checkout["summary"]["strategies"]) == 5
    assert payment["summary"]["total"] == 2 and payment["summary"]["pending_approval"] == 1


def broken(saved, change):
    runs, replies = saved
    change(runs, replies)
    return runs, replies


@pytest.mark.parametrize("change,message", [
    (lambda runs, replies: runs.pop(0), "T1"),
    (lambda runs, replies: replies.pop(1), "T2"),
    (lambda runs, replies: replies[2].update(reply("payment", "T2", 2, "changed")), "T2"),
    (lambda runs, replies: replies[0].update(model="model-y"), "model"),
    (lambda runs, replies: runs[0].update(status="call_failed"), "T1"),
], ids=["missing case", "missing reply", "reasoning differs", "two models", "incomplete case"])
def test_an_incomplete_or_inconsistent_run_is_refused(saved, tmp_path, change, message):
    with pytest.raises(bd.CannotBuild, match=message):
        bd.build(write(tmp_path, *broken(saved, change)), PAY, OUT)


def test_nothing_is_written_when_the_run_is_missing(tmp_path):
    with pytest.raises(bd.CannotBuild):
        bd.main(["--runs-dir", str(tmp_path / "none"), "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_the_api_serves_payments_and_checkouts_separately(saved, tmp_path, monkeypatch):
    payment, checkout = bd.build(write(tmp_path, *saved), PAY, OUT)
    for name, data in (("RESULTS_PATH", payment), ("CHECKOUT_RESULTS_PATH", checkout)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(api, name, str(path))
    client = TestClient(api.app)
    assert client.get("/summary").json()["total"] == 2 and len(client.get("/cases").json()) == 2
    assert client.get("/checkout/summary").json()["total"] == 1
    assert [c["session_id"] for c in client.get("/checkout/cases").json()] == ["S1"]
    assert client.get("/checkout/cases?status=resolved").json() == []
    monkeypatch.setattr(api, "CHECKOUT_RESULTS_PATH", str(tmp_path / "gone.json"))
    assert client.get("/checkout/summary").status_code == 404
