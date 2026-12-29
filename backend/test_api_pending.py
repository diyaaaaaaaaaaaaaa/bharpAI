"""
The API and dashboard must keep working with results saved BEFORE approval-first
behaviour (no pending fields), and must show pending_approval cases when present.
"""
import json
import os

import pytest
from fastapi.testclient import TestClient

import api

client = TestClient(api.app)
# A results.json saved before actions were held for approval, kept unchanged as a sample of the old format.
REAL_RESULTS = os.path.join(os.path.dirname(api.__file__), "test_data", "old_results.json")


@pytest.fixture(autouse=True)
def serve_the_old_file(monkeypatch):
    monkeypatch.setattr(api, "RESULTS_PATH", REAL_RESULTS)


def test_old_results_file_has_no_pending_fields():
    # Guard for the next tests: the saved file really is the old format.
    with open(REAL_RESULTS) as f:
        data = json.load(f)
    assert "pending_approval" not in data["summary"]
    assert all(c["status"] != "pending_approval" for c in data["cases"])
    assert all("pending_action" not in c for c in data["cases"])


def test_old_results_still_serve_with_zero_pending():
    summary = client.get("/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["total"] == 70 and body["resolved"] == 42
    assert body["pending_approval"] == 0
    assert client.get("/cases").status_code == 200
    assert len(client.get("/cases").json()) == 70
    assert client.get("/cases?status=pending_approval").json() == []
    assert client.get("/guardrails").status_code == 200


@pytest.fixture
def results_with_a_pending_case(tmp_path, monkeypatch):
    with open(REAL_RESULTS) as f:
        data = json.load(f)
    waiting = dict(data["cases"][0])
    waiting["status"] = "pending_approval"
    waiting["pending_action"] = {"action": "retry_payment", "input": {"delay_minutes": 5}}
    data["cases"][0] = waiting
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(api, "RESULTS_PATH", str(path))
    return waiting


def test_pending_cases_are_counted_and_filterable(results_with_a_pending_case):
    assert client.get("/summary").json()["pending_approval"] == 1
    pending = client.get("/cases?status=pending_approval").json()
    assert [c["transaction_id"] for c in pending] == [results_with_a_pending_case["transaction_id"]]
    assert pending[0]["pending_action"]["action"] == "retry_payment"


def test_saved_pending_count_is_not_overwritten(tmp_path, monkeypatch):
    with open(REAL_RESULTS) as f:
        data = json.load(f)
    data["summary"]["pending_approval"] = 3
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(api, "RESULTS_PATH", str(path))
    assert client.get("/summary").json()["pending_approval"] == 3
