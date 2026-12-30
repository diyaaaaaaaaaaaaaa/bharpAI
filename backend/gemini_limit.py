"""
Keeps all workers together inside the free Gemini limit. Every request, also a repeated one, gets a place in the table
gemini_calls BEFORE it is sent. One worker at a time can take a place, so two can never take the same one.

The numbers are those of the live tests (live_budget.py): 450 a day and 6.5 seconds apart, below Google's 500 a day and
15 a minute. A day ends at midnight in California, as Google's does. The live test tools keep a count of their own, in a
file, so a live test and a worker on the same day do not see each other's calls.
"""
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import sqlalchemy as sa

from case_store import CaseStore
from case_tables import gemini_calls
from engine import NotSaved
from live_budget import MAX_PER_DAY, MIN_SPACING_SECONDS
from llm_client import StopCalling

MAX_WAIT_SECONDS = 15           # a short wait happens in place. It must stay well below llm_client.CALL_TIMEOUT_SECONDS
_LOCK = 7_314_201               # any fixed number: it only names the lock
_ZONE = "America/Los_Angeles"


class GeminiLimit(StopCalling):
    """No request was sent. There is a place again at `until`."""

    def __init__(self, until: datetime) -> None:
        super().__init__("the Gemini limit is reached for now")
        self.until = until


class LimitedGemini:
    """Stands in for the Gemini client: the same call, but it takes a place first."""

    def __init__(self, client: Any, store: CaseStore, sleep: Callable[[float], None] = time.sleep) -> None:
        self._client, self._store, self._sleep = client, store, sleep
        self.models = self

    def generate_content(self, **request: Any) -> Any:
        self._sleep(self._take_a_place())
        return self._client.models.generate_content(**request)

    def _take_a_place(self) -> float:
        """How many seconds to wait before sending."""
        try:
            with self._store.database.begin() as db:
                db.execute(sa.select(sa.func.pg_advisory_xact_lock(_LOCK)))
                now = db.execute(sa.select(self._store.now())).scalar_one()
                last = db.scalar(sa.select(sa.func.max(gemini_calls.c.send_at)))
                at = max(now, last + timedelta(seconds=MIN_SPACING_SECONDS)) if last else now
                there = sa.func.timezone(_ZONE, sa.literal(at, sa.DateTime(timezone=True)))
                midnight = sa.func.date_trunc("day", there)
                today, tomorrow = db.execute(sa.select(
                    sa.func.timezone(_ZONE, midnight), sa.func.timezone(_ZONE, midnight + timedelta(days=1)))).one()
                sent = db.scalar(sa.select(sa.func.count()).where(gemini_calls.c.send_at >= today)) or 0
                wait = (at - now).total_seconds()
                until = tomorrow if sent >= MAX_PER_DAY else at if wait > MAX_WAIT_SECONDS else None
                if until is None:
                    db.execute(sa.insert(gemini_calls).values(send_at=at))
        except Exception as problem:
            raise NotSaved(f"the Gemini calls could not be counted ({type(problem).__name__})") from None
        if until is not None:
            raise GeminiLimit(until)
        return wait
