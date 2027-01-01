"""
The admin API: see the saved cases that wait for a person, and decide about them. For this computer only.

    python admin_api.py             it listens on 127.0.0.1:8003. Use it with admin.py, in another window

  GET  /admin/cases                 the cases that wait for a person, with the held action
  GET  /admin/cases/3               the story of one case
  POST /admin/cases/3/approve       {"held_step": 2, "note": "optional"}: that exact action, once. The worker runs it
  POST /admin/cases/3/reject        {"held_step": 2, "note": "optional"}
  POST /admin/cases/3/close         {"found": "paid", "not_paid" or "outside", "note": "optional"}
  GET  /admin/limit                 the approval limit, how many payments are held, and every change so far
  POST /admin/limit                 {"seen": 5000, "new": 3000}, in rupees: only if `seen` is still the saved limit

Every address needs the admin key, in the header X-Admin-Key, also one that does not exist. Without a good key in
BHARPAI_ADMIN_KEY the program does not start. The key is never logged. An address with a question mark is refused, so
nobody gets used to sending a key there.

It is a program of its own. webhooks.py, which may be public for a short test, has none of this and never reads the key.
Nothing here runs an action, or calls Razorpay or Gemini (see decisions.py).
"""
import hashlib
import hmac
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Annotated, Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

import approval_limit
import case_story
import decisions
from audit_log import log_event
from case_store import CaseStore, DatabaseNotSetUp, connect
from engine import NotSaved
from this_computer import HOST, is_from_this_computer

PORT = 8003
KEY_NAME, HEADER = "BHARPAI_ADMIN_KEY", "X-Admin-Key"
KEY_START = "bharpai_admin_"                    # so that secret_check.py finds a real key wherever it is
NEW_KEY = "python admin.py new-key"
_KEY = re.compile(KEY_START + r"[A-Za-z0-9_-]{40,200}")

FREE_TRIES = 3                                  # wrong keys before the waiting starts
LONGEST_WAIT = 300                              # seconds
MAX_BODY_BYTES = 10_000


class KeyRefused(Exception):
    """The admin part must not start. The message never repeats the key."""


def read_admin_key(environ: Mapping[str, str] | None = None) -> str:
    key = (os.environ if environ is None else environ).get(KEY_NAME, "").strip()
    if not key:
        raise KeyRefused(f"{KEY_NAME} is not set. Make one with: {NEW_KEY}")
    if "made-up" in key.lower():
        raise KeyRefused(f"{KEY_NAME} is still the made-up example. Make a real one with: {NEW_KEY}")
    if not _KEY.fullmatch(key) or len(set(key.removeprefix(KEY_START))) < 16:
        raise KeyRefused(f"{KEY_NAME} is too short or too simple. Make one with: {NEW_KEY}")
    return key


class Gate:
    """
    Compares keys, and slows down who guesses. After FREE_TRIES wrong keys in a row, nobody gets in for 1 second, then
    2, 4, 8 ... up to LONGEST_WAIT, not even with the right key. Else a guess could still be tested while it waits.
    The count is kept in memory, so it starts again with the program. The key itself is far too long to guess.
    """

    def __init__(self, key: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._wanted, self._clock = self._digest(key), clock
        self._lock, self._wrong, self._closed_until = threading.Lock(), 0, 0.0

    @staticmethod
    def _digest(key: str) -> bytes:
        return hashlib.sha256(key.encode("utf-8", "replace")).digest()     # one length, so it tells nothing

    def problem(self, given: str | None) -> tuple[int, str, int] | None:
        """None: come in. Otherwise (the status code, what to say, the seconds to wait)."""
        with self._lock:
            left = self._closed_until - self._clock()
            if left > 0:
                return 429, "too many wrong keys, so wait a moment", int(left) + 1
            if not given:
                return 401, f"the admin key is missing (header {HEADER})", 0
            if hmac.compare_digest(self._digest(given), self._wanted):
                self._wrong = 0
                return None
            self._wrong += 1
            wait = min(2 ** min(self._wrong - FREE_TRIES, 20), LONGEST_WAIT) if self._wrong >= FREE_TRIES else 0
            self._closed_until = self._clock() + wait
            wrong = self._wrong
        log_event("admin", "wrong_admin_key", {"in_a_row": wrong, "wait_seconds": wait})
        return 401, "the admin key is wrong", wait


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: StrictStr = ""


class HeldBody(_Body):
    held_step: StrictInt


class CloseBody(_Body):
    found: StrictStr


class LimitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seen: StrictInt
    new: StrictInt


CaseId = Annotated[int, Path(ge=1, le=2 ** 63 - 1)]


def _said(status: int, said: str, **headers: str) -> JSONResponse:
    return JSONResponse({"said": said}, status, headers={"Cache-Control": "no-store", **headers})


def admin_app(key: str, store: CaseStore, clock: Callable[[], float] = time.monotonic) -> FastAPI:
    app, gate = FastAPI(docs_url=None, redoc_url=None, openapi_url=None), Gate(key, clock)

    @app.middleware("http")
    async def nobody_else(request: Request, go_on: Callable) -> Response:
        if not is_from_this_computer(request, PORT):
            return _said(403, "this only works on the computer it runs on")
        if request.url.query:
            return _said(400, "send nothing after a question mark in the address, and the key only in the header")
        problem = gate.problem(request.headers.get(HEADER))
        if problem is not None:
            status, said, wait = problem
            return _said(status, said, **({"Retry-After": str(wait)} if wait else {}))
        length = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers or not length.isdecimal() or int(length[:20]) > MAX_BODY_BYTES:
            return _said(413, "the request is too large")
        answer = await go_on(request)
        answer.headers["Cache-Control"] = "no-store"
        return answer

    @app.exception_handler(decisions.NoSuchCase)
    def no_case(_request: Request, _problem: Exception) -> JSONResponse:
        return _said(404, "There is no such case.")

    @app.exception_handler(decisions.NotPossible)
    def not_possible(_request: Request, problem: Exception) -> JSONResponse:
        return _said(409, str(problem))

    @app.exception_handler(NotSaved)
    def not_saved(_request: Request, _problem: Exception) -> JSONResponse:
        return _said(503, "The database did not save it, or did not say so. Read the case or the limit "
                          "before you try again.")

    @app.exception_handler(RequestValidationError)
    def not_understood(_request: Request, _problem: Exception) -> JSONResponse:
        return _said(422, "The request is not complete, or has something in it that does not belong there.")

    @app.get("/admin/cases")
    def waiting() -> dict[str, Any]:
        held = decisions.held_actions(store)
        return {"cases": [row | {"held": held.get(row["id"])} for row in store.waiting()]}

    @app.get("/admin/cases/{case_id}")
    def one(case_id: CaseId) -> dict[str, Any]:
        story = case_story.story(store, str(case_id))
        if story is None:
            raise decisions.NoSuchCase
        return {"id": case_id, "held": decisions.held_actions(store).get(case_id), "story": story}

    @app.post("/admin/cases/{case_id}/approve")
    def approve(case_id: CaseId, body: HeldBody) -> dict[str, str]:
        return {"said": decisions.approve(store, case_id, body.held_step, body.note)}

    @app.post("/admin/cases/{case_id}/reject")
    def reject(case_id: CaseId, body: HeldBody) -> dict[str, str]:
        return {"said": decisions.reject(store, case_id, body.held_step, body.note)}

    @app.post("/admin/cases/{case_id}/close")
    def close(case_id: CaseId, body: CloseBody) -> dict[str, str]:
        return {"said": decisions.close(store, case_id, body.found, body.note)}

    @app.get("/admin/limit")
    def limit() -> dict[str, Any]:
        return approval_limit.overview(store)

    @app.post("/admin/limit")
    def change_limit(body: LimitBody) -> dict[str, Any]:
        return approval_limit.change(store, body.seen, body.new)

    return app


def main() -> int:
    load_dotenv()
    try:
        key = read_admin_key()
        store = CaseStore(connect())
        store.check()
    except (KeyRefused, DatabaseNotSetUp) as problem:
        print(problem)
        return 1
    print(f"[ADMIN] ready on http://{HOST}:{PORT}, for this computer only. Use admin.py in another window. "
          "Stop it with Ctrl+C.")
    # proxy_headers=False: nobody can claim to be this computer with a header.
    uvicorn.run(admin_app(key, store), host=HOST, port=PORT, proxy_headers=False, access_log=False, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
