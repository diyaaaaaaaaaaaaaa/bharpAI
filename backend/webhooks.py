"""
Receives Razorpay webhooks, in TEST MODE only. It checks and saves an event, and answers. The worker does the rest.

    uvicorn webhooks:app --port 8001        (this computer only)

It may only be put online for a short test run with Razorpay's test mode, and nothing else with it. Before that, and
after it was closed again, check the public address with check_public_address.py.

It is a program of its own, so that the dashboard API (api.py) stays read-only and never sees the secret.

The order for every request: is a secret set -> is there a signature -> is the body small enough -> is the signature
right for the raw body. Only then is the body read. A body is never logged, saved or repeated in an answer. With
SAVE_EVENT_SHAPES=yes, which is off, the shape of a failed payment is saved without any of its values (event_shape.py).

Test mode: Razorpay's events do not say whether they are live or test. What tells them apart is the secret: each
webhook has its own, and RAZORPAY_TEST_WEBHOOK_SECRET must be the one of the test-mode webhook. A live event is signed
with another secret, so its signature is wrong here. Never use the same secret for both.

Answers: Razorpay sends an event again after every answer that is not 2xx, and turns the webhook off after 24 hours of
those. So a repeated event, and news we do not use, get a 200.
"""
import hashlib
import hmac
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import case_store
import engine
import event_shape
from razorpay_events import BadEvent, EventIdReused, read_event, save_event

MAX_BODY_BYTES = 64 * 1024          # a real event has a few thousand bytes
SECRET_NAME = "RAZORPAY_TEST_WEBHOOK_SECRET"
EXAMPLE_SECRET = "made-up-test-webhook-secret"      # from .env.example. Everybody can read it, so it is never accepted

load_dotenv()
app = FastAPI(title="BharpAI webhooks", docs_url=None, redoc_url=None, openapi_url=None)
_database = None


def _get_database():
    global _database
    if _database is None:
        _database = case_store.connect()
    return _database


def _secret() -> bytes | None:
    secret = os.environ.get(SECRET_NAME, "").strip()
    return secret.encode() if secret and secret != EXAMPLE_SECRET else None


def signature_is_right(body: bytes, signature: str, secret: bytes) -> bool:
    """HMAC-SHA256 of the raw body, as hex. compare_digest takes the same time wherever the first difference is."""
    wanted = hmac.new(secret, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(wanted.encode(), signature.encode("utf-8", "replace"))


async def _small_body(request: Request) -> bytes | None:
    """The raw body, or None if it is too large. It stops reading there: the stated length may be missing or wrong."""
    stated = request.headers.get("content-length", "")
    if stated.isdecimal() and int(stated[:20]) > MAX_BODY_BYTES:
        return None
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY_BYTES:
            return None
    return bytes(body)


def _answer(status: int, said: str) -> JSONResponse:
    print(f"[WEBHOOK] {status}: {said}")
    return JSONResponse({"status": said}, status_code=status)


@app.post("/webhooks/razorpay")
async def razorpay(request: Request) -> JSONResponse:
    secret = _secret()
    if secret is None:
        return _answer(503, "refused: the webhook secret is not set (see .env.example)")
    signature = request.headers.get("x-razorpay-signature")
    if not signature:
        return _answer(401, "refused: no signature")
    body = await _small_body(request)
    if body is None:
        return _answer(413, "refused: the body is too large")
    if not signature_is_right(body, signature, secret):
        return _answer(401, "refused: wrong signature")
    try:
        row = read_event(body, request.headers.get("x-razorpay-event-id"))
        if row is None:
            return _answer(200, "not used")
        new = await run_in_threadpool(lambda: save_event(_get_database(), row))
    except BadEvent as problem:
        return _answer(400, f"refused: {problem}")
    except EventIdReused:
        return _answer(409, "refused: this event id was used for something else")
    except (engine.NotSaved, case_store.DatabaseNotSetUp):
        return _answer(503, "not saved, please send it again")
    await run_in_threadpool(event_shape.save_if_asked, body, row)
    return _answer(200, "saved" if new else "already saved")
