"""
Calling Gemini: model fallback chain, per-call timeout, retry with backoff, waiting.

Moved out of agent.py unchanged (commit 9a), so both trigger sources (payment and checkout) and
the shared loop use one copy. This file knows nothing about payments, checkouts, tools or policy:
the caller passes the contents and the config (system prompt and tools) for each call.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from google import genai
from google.genai import types

# Using the "-latest" alias instead of a pinned version on purpose:
# Google has renamed/retired the underlying Flash model twice already
# during this build. The alias always points at their current
# recommended Flash model, so we stop chasing exact version strings.
#
# UPDATE (confirmed live, Sept 2026): gemini-2.5-flash-lite is now
# retired for new users -- the API's own 404 error names its
# replacement (gemini-3.5-flash-lite), so that's what's pinned below.
# Also confirmed live: both "-latest" aliases currently resolve to the
# SAME underlying model (gemini-3.8-flash) for quota purposes, so this
# 3-entry chain is really only 2 independent free-tier quota pools
# right now, not 3 -- keeping a pinned, non-"-latest" model as the
# middle entry is what actually buys a second pool.
#
# We also fall back across a small chain of models if the primary one
# is overloaded (503) or rate-limited (429). Lite models generally get
# a much higher free-tier daily quota than the newest flagship model,
# so we lead with one instead of wasting a retry cycle on every single
# case discovering that gemini-flash-latest is already quota-capped.
#
# IMPORTANT: the free tier's daily quota is small (20 requests/day per
# model, confirmed from a live 429 response) and resets once every 24h,
# not on a short timer. If you run a large batch (payment + checkout,
# same day) you WILL exhaust this. Re-running the same batch twice in
# one day is enough on its own. See README for the practical workaround.
MODEL_FALLBACK_CHAIN = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]

MAX_RETRIES_PER_MODEL = 2    # how many times to retry each model before falling back
CALL_TIMEOUT_SECONDS = 45    # hard ceiling per API call -- see generate_with_timeout

_executor = ThreadPoolExecutor(max_workers=4)

_RETRY_DELAY_PATTERN = re.compile(r"retry(?:Delay)?[^0-9]{0,15}?(\d+(?:\.\d+)?)s")


def _suggested_retry_seconds(error: Exception) -> float | None:
    """
    429 responses often tell you exactly how long to wait (see
    'Please retry in 32.8s' / 'retryDelay': '32s' in a real quota
    error). If we can find that number, honor it instead of guessing
    with a fixed schedule -- it's the difference between actually
    recovering mid-batch and burning two more attempts against a quota
    that isn't back yet.
    """
    match = _RETRY_DELAY_PATTERN.search(str(error))
    return float(match.group(1)) if match else None


def generate_with_timeout(client: genai.Client, model: str, contents, config: types.GenerateContentConfig):
    """
    Runs the API call in a background thread and gives up after
    CALL_TIMEOUT_SECONDS no matter what the SDK is doing internally.
    This is what stops a single hung request from blocking your whole
    batch for an hour, like it did once during this build -- the SDK's
    own internal retry logic can silently stack with ours otherwise.

    `config` (system prompt and tools) is always passed in by the
    caller: each trigger source has its own, and this machinery is
    shared by all of them.
    """
    future = _executor.submit(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=config,
    )
    return future.result(timeout=CALL_TIMEOUT_SECONDS)


def call_with_retry(client: genai.Client, contents, config: types.GenerateContentConfig):
    """
    Free-tier models get overloaded (503 'high demand') and rate-limited
    (429) fairly often. This retries each model in MODEL_FALLBACK_CHAIN
    a couple of times with backoff, then moves to the next model before
    giving up entirely -- so a temporary spike on Google's side doesn't
    crash your whole batch run over one unlucky transaction.

    Shared by every trigger source: the fallback/timeout/backoff logic
    here is the fragile infrastructure that took real debugging to get
    right (see the "what broke" story), and a trigger source shouldn't
    have to re-derive it just because it needs a different tool schema
    and prompt.
    """
    last_error: Exception | None = None
    for model in MODEL_FALLBACK_CHAIN:
        for attempt in range(MAX_RETRIES_PER_MODEL):
            try:
                return generate_with_timeout(client, model, contents, config)
            except FutureTimeoutError:
                last_error = TimeoutError(f"{model} did not respond within {CALL_TIMEOUT_SECONDS}s")
                print(f"[API] {model} timed out after {CALL_TIMEOUT_SECONDS}s; moving on...")
                break  # don't bother retrying the same model, go straight to fallback
            except Exception as e:
                last_error = e
                suggested = _suggested_retry_seconds(e)
                # Cap at 40s even if the API suggests longer -- for a
                # per-day quota error this delay is just Google's
                # generic backoff hint, not a promise the daily quota
                # is actually refilled by then. We still want to move
                # on to the next model/case in reasonable time either way.
                wait = min(suggested, 40) if suggested is not None else 8 * (2 ** attempt)
                source = "API-suggested" if suggested is not None else "default"
                print(f"[API] {model} failed ({e}); retrying in {wait:.0f}s ({source})...")
                time.sleep(wait)
        print(f"[API] giving up on {model} for now, trying next model in fallback chain...")
    # Every model in the chain failed -- raise so the caller can decide
    # what to do (see main.py, which now marks the case as errored
    # instead of crashing the whole batch).
    # last_error is always set by here: the chain and per-model retry count are never empty.
    raise last_error  # type: ignore[misc]
