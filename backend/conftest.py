"""
Shared pytest setup. These tests must never read backend/.env, use a real API key,
or touch the network. This file enforces all three, so a mistake fails loudly.
"""
import os
import socket
from collections.abc import Mapping

import pytest

pytest_plugins = ["case_fixtures"]          # the PostgreSQL fixtures: schema, database and store

# checkout_trigger.py calls load_dotenv() when it is imported (during test collection).
# This switch makes python-dotenv skip it, so backend/.env is never read.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _host_of(address):
    return address[0] if isinstance(address, tuple) else address


@pytest.fixture(autouse=True)
def _no_api_key_no_network(monkeypatch):
    """No API key, and no outside network. Loopback is allowed: asyncio and the FastAPI
    TestClient use local sockets to talk to themselves, which is not real network traffic."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    real_connect = socket.socket.connect
    real_create_connection = socket.create_connection

    def _guarded_connect(self, address):
        if self.family != getattr(socket, "AF_UNIX", None) and _host_of(address) not in _LOOPBACK:
            raise RuntimeError("Network access is blocked in tests")
        return real_connect(self, address)

    def _guarded_create_connection(address, *args, **kwargs):
        if _host_of(address) not in _LOOPBACK:
            raise RuntimeError("Network access is blocked in tests")
        return real_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket, "create_connection", _guarded_create_connection)


@pytest.fixture(autouse=True)
def _audit_log_in_tmp(monkeypatch, tmp_path):
    """Tests must never write to backend/audit_log.jsonl."""
    import audit_log

    monkeypatch.setattr(audit_log, "LOG_PATH", str(tmp_path / "audit_log.jsonl"))


def require_tag(problem: str | None, environ: Mapping[str, str]) -> None:
    """No problem: carry on. Otherwise skip with the reason, except in CI, where a skip would hide a lost check."""
    if problem is None:
        return
    if environ.get("CI", "").lower() not in ("", "0", "false"):          # GitHub Actions sets CI=true
        pytest.fail(f"must not be skipped in CI: {problem}", pytrace=False)
    pytest.skip(problem)


@pytest.fixture
def tested_version_tag() -> None:
    """For a test that reads the tested version (the tag phase2-results) from git."""
    import live_plan

    require_tag(live_plan.tag_problem(), os.environ)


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
