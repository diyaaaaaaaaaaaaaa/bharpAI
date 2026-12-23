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
