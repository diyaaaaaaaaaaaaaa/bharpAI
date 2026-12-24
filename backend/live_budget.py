"""
Every limit of the live test tool, and the ledger that counts calls. No network here.

Own limits sit below Google's (owner's free tier: 15 a minute, 500 a day, 250,000 tokens a minute):
  450 calls a day, 10 a minute, 2,500 in total, 150,000 tokens a minute, 6.5 seconds between calls,
  and nothing sent in the last 2 minutes before Pacific midnight (Google resets the daily quota then).

Every request counts, including failed calls, retries and timeouts. A call is written to the ledger
BEFORE it is sent, so a crash right after sending still counts it.
"""
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from llm_client import StopCalling

PINNED_MODEL = "gemini-3.5-flash-lite"
MAX_PER_DAY = 450
MAX_PER_MINUTE = 10
MAX_TOTAL = 2500
TOKENS_PER_MINUTE_GUARD = 150_000
MIN_SPACING_SECONDS = 6.5
QUIET_SECONDS_BEFORE_MIDNIGHT = 120
PACIFIC_ZONE = "America/Los_Angeles"      # needs the tzdata package on Windows (a development dependency)


class BudgetStop(StopCalling):
    """A limit was reached. `reason` is one of: daily_cap, total_cap, stage_cap, quiet_window, google_daily_limit."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


class LockHeld(Exception):
    """Another live run is in progress."""


def _pacific() -> ZoneInfo:
    return ZoneInfo(PACIFIC_ZONE)


def pacific_day(moment: datetime) -> date:
    return moment.astimezone(_pacific()).date()


def seconds_until_pacific_midnight(moment: datetime) -> float:
    local = moment.astimezone(_pacific())
    next_midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), tzinfo=_pacific())
    return (next_midnight.astimezone(timezone.utc) - moment.astimezone(timezone.utc)).total_seconds()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Ledger:
    """Append-only JSON lines. `sent` is written before a request goes out, `result` after it comes back."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.ignored_lines = 0

    def _read(self) -> list[dict[str, Any]]:
        self.ignored_lines = 0
        if not self.path.exists():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                self.ignored_lines += 1          # a half-written line: that call was never sent
        return events

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _sent(self) -> list[dict[str, Any]]:
        return [e for e in self._read() if e.get("event") == "sent"]

    def sent_count(self) -> int:
        return len(self._sent())

    def count_on(self, day: date) -> int:
        return sum(1 for e in self._sent() if e.get("day") == day.isoformat())

    def sent_times(self) -> list[datetime]:
        return [datetime.fromisoformat(e["at"]) for e in self._sent()]

    def tokens_since(self, moment: datetime) -> list[tuple[datetime, int]]:
        """(when it was sent, tokens it used) for calls sent at or after `moment` that reported tokens."""
        events = self._read()
        results = {e["id"]: e for e in events if e.get("event") == "result"}
        out = []
        for e in events:
            if e.get("event") == "sent" and datetime.fromisoformat(e["at"]) >= moment:
                tokens = (results.get(e["id"]) or {}).get("tokens")
                if tokens:
                    out.append((datetime.fromisoformat(e["at"]), int(tokens)))
        return out

    def unknown_results(self) -> list[int]:
        events = self._read()
        done = {e["id"] for e in events if e.get("event") == "result"}
        return [e["id"] for e in events if e.get("event") == "sent" and e["id"] not in done]

    def next_id(self) -> int:
        ids = [e["id"] for e in self._read() if "id" in e]
        return (max(ids) + 1) if ids else 1

    def append_sent(self, meta: dict[str, Any], now: datetime) -> int:
        call_id = self.next_id()
        self._append({**meta, "event": "sent", "id": call_id, "at": now.isoformat(),
                      "day": pacific_day(now).isoformat()})
        return call_id

    def append_result(self, call_id: int, fields: dict[str, Any]) -> None:
        self._append({**fields, "event": "result", "id": call_id})

    def mark_daily_limit(self, day: date) -> None:
        self._append({"event": "daily_limit", "day": day.isoformat()})

    def daily_limit_hit_on(self, day: date) -> bool:
        return any(e.get("event") == "daily_limit" and e.get("day") == day.isoformat() for e in self._read())


@dataclass(frozen=True)
class Snapshot:
    day: date
    used_today: int
    left_today: int
    used_total: int
    left_total: int


class Budget:
    def __init__(
        self,
        ledger: Ledger,
        *,
        clock: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], None] = time.sleep,
        spacing: float = MIN_SPACING_SECONDS,
        per_minute: int = MAX_PER_MINUTE,
        stage_cap: int | None = None,
    ):
        self.ledger = ledger
        self.clock = clock
        self.sleep = sleep
        self.spacing = spacing
        self.per_minute = per_minute
        self.stage_cap = stage_cap
        self.sent_this_run = 0

    def snapshot(self) -> Snapshot:
        now = self.clock()
        day = pacific_day(now)
        used_today = self.ledger.count_on(day)
        used_total = self.ledger.sent_count()
        return Snapshot(day, used_today, max(0, MAX_PER_DAY - used_today), used_total, max(0, MAX_TOTAL - used_total))

    def _hard_limits(self) -> None:
        now = self.clock()
        if self.ledger.daily_limit_hit_on(pacific_day(now)):
            raise BudgetStop("google_daily_limit", "Google already reported the daily limit for this Pacific day")
        if self.ledger.sent_count() >= MAX_TOTAL:
            raise BudgetStop("total_cap", f"the {MAX_TOTAL} call total is used up")
        if self.ledger.count_on(pacific_day(now)) >= MAX_PER_DAY:
            raise BudgetStop("daily_cap", f"{MAX_PER_DAY} calls already used on this Pacific day")
        if self.stage_cap is not None and self.sent_this_run >= self.stage_cap:
            raise BudgetStop("stage_cap", f"this run is capped at {self.stage_cap} calls")
        if seconds_until_pacific_midnight(now) < QUIET_SECONDS_BEFORE_MIDNIGHT:
            raise BudgetStop("quiet_window", "less than 2 minutes to Pacific midnight: nothing is sent now")

    def _wait_needed(self) -> float:
        """Seconds to wait before the next call may go (0 if it may go now)."""
        now = self.clock()
        window_start = now - timedelta(seconds=60)
        times = sorted(t for t in self.ledger.sent_times() if t > window_start)
        wait = 0.0
        if times and self.spacing:
            wait = max(wait, (times[-1] + timedelta(seconds=self.spacing) - now).total_seconds())
        if len(times) >= self.per_minute:
            wait = max(wait, (times[-self.per_minute] + timedelta(seconds=60) - now).total_seconds())
        recent = [(t, n) for t, n in self.ledger.tokens_since(window_start) if t > window_start]
        total = sum(n for _, n in recent)
        if total >= TOKENS_PER_MINUTE_GUARD:
            for sent_at, tokens in sorted(recent):
                total -= tokens
                if total < TOKENS_PER_MINUTE_GUARD:
                    wait = max(wait, (sent_at + timedelta(seconds=60) - now).total_seconds())
                    break
        return wait

    def reserve(self, meta: dict[str, Any]) -> int:
        """Wait if needed, check every limit, write the call to the ledger, and only then return its id."""
        self._hard_limits()
        while True:
            wait = self._wait_needed()
            if wait <= 0:
                break
            self.sleep(wait + 0.001)
            self._hard_limits()
        call_id = self.ledger.append_sent(meta, self.clock())
        self.sent_this_run += 1
        return call_id

    def record(self, call_id: int, status: str, *, tokens: int | None = None, seconds: float | None = None,
               error_class: str | None = None, error: str | None = None) -> None:
        self.ledger.append_result(call_id, {"status": status, "tokens": tokens, "seconds": seconds,
                                            "error_class": error_class, "error": error})


class RunLock:
    """One live run at a time: a second one would break the per-minute limit."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LockHeld(f"another live run is already in progress (lock file: {self.path})") from None
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(os.getpid()))

    def release(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
