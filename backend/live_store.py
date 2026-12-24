"""
Saved replies, replay, run summaries, and the API key (which must never appear anywhere).

Every text that is saved or printed goes through a Scrubber first. The key is loaded here from
backend/.env (or the environment as a fallback) and handed only to the client factory.
"""
import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from google.genai import types

REDACTED = "[REDACTED]"
_KEY_SHAPED = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_KEY_PARAMETER = re.compile(r"([?&]key=)[^&\s'\"]+")
KEY_NAME = "GEMINI_API_KEY"


class MissingKey(Exception):
    """No usable API key. The message names the setting, never a value."""


class Scrubber:
    def __init__(self, secret: str | None):
        self.secret = secret or None

    def text(self, value: str) -> str:
        if self.secret:
            value = value.replace(self.secret, REDACTED)
        value = _KEY_PARAMETER.sub(r"\1" + REDACTED, value)
        return _KEY_SHAPED.sub(REDACTED, value)

    def obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {self.text(k) if isinstance(k, str) else k: self.obj(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.obj(v) for v in value]
        return value


def load_api_key(env_path: Path | str | None, environ: Mapping[str, str] | None = None) -> str:
    """The key from the .env file if it has one, else from the environment. Never printed, never saved."""
    environ = os.environ if environ is None else environ
    if env_path is not None and Path(env_path).exists():
        value = (dotenv_values(env_path).get(KEY_NAME) or "").strip()
        if value:
            return value
    value = (environ.get(KEY_NAME) or "").strip()
    if value:
        return value
    raise MissingKey(f"{KEY_NAME} was not found in the .env file or the environment")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_line(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue                      # a half-written last line
    return rows


class ReplyStore:
    """One line per saved reply, written and flushed to disk before the caller gets the reply back."""

    def __init__(self, path: Path | str, scrubber: Scrubber):
        self.path = Path(path)
        self.scrubber = scrubber

    def save(self, key: str, response: Any, meta: dict[str, Any]) -> None:
        usage = getattr(response, "usage_metadata", None)
        record = {
            "key": key,
            "at": _now(),
            "model": meta.get("model"),
            "prompt": meta.get("prompt"),
            "request_sha256": meta.get("request_sha256"),
            "seconds": meta.get("seconds"),
            "usage": {
                "prompt": getattr(usage, "prompt_token_count", None),
                "output": getattr(usage, "candidates_token_count", None),
                "total": getattr(usage, "total_token_count", None),
            },
            "response": response.model_dump(mode="json", exclude_none=True),
        }
        _append_line(self.path, self.scrubber.obj(record))

    def load(self, key: str) -> Any | None:
        found = None
        for row in _read_lines(self.path):
            if row.get("key") == key:
                found = row
        if found is None:
            return None
        return types.GenerateContentResponse.model_validate(found["response"])

    def keys(self) -> set[str]:
        return {row["key"] for row in _read_lines(self.path) if "key" in row}


class RunLog:
    """One summary line per finished run of one unit (a message, an attack, a case)."""

    def __init__(self, path: Path | str, scrubber: Scrubber):
        self.path = Path(path)
        self.scrubber = scrubber

    def append(self, record: dict[str, Any]) -> None:
        _append_line(self.path, self.scrubber.obj({**record, "at": _now()}))

    def read(self) -> list[dict[str, Any]]:
        return _read_lines(self.path)
