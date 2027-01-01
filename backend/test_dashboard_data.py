"""
What a saved case tells the dashboard.

  * Each saved payment case carries `retry_limit`, taken from limits.py for that case's cause, so
    the dashboard never hard-codes it. Old results without it show only the attempts.
  * A case that ends in status "error" gets a trail entry with a short, SAFE error type. The raw
    exception text can hold private data, so it is never saved in the trail, the record or the audit log.
"""
import json
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors

import audit_log
import checkout_trigger
import limits
import main
from fake_llm import make_checkout_case, make_payment_case

SECRET = "card 4111111111111111 for priya@example.com"


# ----------------------------------------------------------------------- retry limit

@pytest.mark.parametrize(
    "cause,expected",
    [("network_timeout", 3), ("ERR_502_GW_TIMEOUT_RETRY_LATER", 1)],
)
def test_the_saved_case_has_the_retry_limit_for_its_cause(cause, expected):
    record = main.case_record(make_payment_case(gateway_response=cause))
    assert record["retry_limit"] == expected
    assert record["retry_limit"] == limits.retry_limit_for(cause)


# ---------------------------------------------------------------------- error trail

def _failing(exc: BaseException, progress: bool = False):
    def run(client: Any, case: Any) -> Any:
        if progress:                                     # the run got two turns in before it failed
            import trail
            trail.add_reasoning(case, 1, "thinking")
            trail.add_reasoning(case, 2, "more thinking")
        raise exc
    return run


EXCEPTIONS = [
    pytest.param(RuntimeError(SECRET), "unexpected_error", id="runtime"),
    pytest.param(ValueError(SECRET), "unexpected_error", id="value"),
    pytest.param(KeyError(SECRET), "unexpected_error", id="key"),
    pytest.param(TimeoutError(SECRET), "timeout", id="timeout"),
    pytest.param(ConnectionError(SECRET), "network_error", id="connection"),
    pytest.param(genai_errors.APIError(429, {"error": {"message": SECRET}}), "model_api_error_429", id="api-429"),
    pytest.param(genai_errors.APIError(503, {"error": {"message": SECRET}}), "model_api_error_503", id="api-503"),
    pytest.param(genai_errors.APIError(99999, {"error": {"message": SECRET}}), "model_api_error", id="api-odd-code"),
]


def _assert_safe(case: Any, record: dict, expected_type: str, last_turn: int) -> None:
    assert case.status == "error"
    entry = case.trail[-1]
    assert entry["kind"] == "error" and entry["error_type"] == expected_type
    assert set(entry) == {"kind", "turn", "time", "error_type"} and entry["turn"] == last_turn
    everything = json.dumps(case.trail) + json.dumps(record) + Path(audit_log.LOG_PATH).read_text()
    for private in ("4111", "priya", "example.com", SECRET):
        assert private not in everything


@pytest.mark.parametrize("exc,expected", EXCEPTIONS[3:4])
def test_a_payment_case_that_errors_gets_a_safe_error_entry(exc, expected, monkeypatch):
    monkeypatch.setattr(main, "run_case", _failing(exc))
    case = make_payment_case()
    main.run_one_case(None, case)
    _assert_safe(case, main.case_record(case), expected, last_turn=0)


@pytest.mark.parametrize("exc,expected", EXCEPTIONS[:1])
def test_a_checkout_case_that_errors_gets_a_safe_error_entry(exc, expected, monkeypatch):
    monkeypatch.setattr(checkout_trigger, "run_checkout_case", _failing(exc))
    case = make_checkout_case()
    client: Any = None
    result = checkout_trigger.run_one_checkout(client, case)
    assert result is case
    _assert_safe(case, checkout_trigger.case_record(case), expected, last_turn=0)
