"""
Checks that the test harness itself works: the fake LLM drives both loops, nothing
reaches Gemini, and nothing is written outside the temp folder.
"""
import os

import audit_log
from fake_llm import Call, FakeLLM, Turn, make_payment_case, run_payment


def test_loop_closes_case_when_model_ends_its_turn():
    case = run_payment(FakeLLM([Turn(text="Nothing to do.")]), make_payment_case())
    assert case.status == "unresolved"


def test_audit_log_goes_to_a_temp_folder_not_the_repo():
    run_payment(FakeLLM([Turn(calls=[Call("escalate_to_human", {"reason": "x"})])]), make_payment_case())
    assert os.path.exists(audit_log.LOG_PATH)
    assert "audit_log.jsonl" in audit_log.LOG_PATH
    assert os.path.dirname(audit_log.LOG_PATH) != os.path.dirname(os.path.abspath(audit_log.__file__))


def test_outside_network_is_blocked_but_loopback_is_allowed():
    import socket

    import pytest

    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("example.com", 80), timeout=2)
    with pytest.raises(RuntimeError, match="blocked"):
        socket.socket().connect(("8.8.8.8", 53))
    # Loopback is allowed through to the real socket (nothing listens on port 9, so it is refused).
    with pytest.raises(OSError) as err:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    assert "blocked" not in str(err.value)
