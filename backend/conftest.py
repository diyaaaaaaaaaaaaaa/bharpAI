"""
Shared pytest setup. These tests must never read backend/.env, use a real API key,
or touch the network. This file enforces all three, so a mistake fails loudly.
"""
import os
import socket

import pytest

# checkout_trigger.py calls load_dotenv() when it is imported (during test collection).
# This switch makes python-dotenv skip it, so backend/.env is never read.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"


@pytest.fixture(autouse=True)
def _no_api_key_no_network(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def _blocked(*args, **kwargs):
        raise RuntimeError("Network access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture(autouse=True)
def _audit_log_in_tmp(monkeypatch, tmp_path):
    """Tests must never write to backend/audit_log.jsonl."""
    import audit_log

    monkeypatch.setattr(audit_log, "LOG_PATH", str(tmp_path / "audit_log.jsonl"))


@pytest.fixture
def sim_outcome(monkeypatch):
    """
    The simulated executors roll random.random() against an odds table.
    sim_outcome(True) makes every roll succeed; sim_outcome(False) makes every roll fail.
    """
    import random

    def _set(success: bool) -> None:
        monkeypatch.setattr(random, "random", lambda: 0.0 if success else 0.999)

    return _set
