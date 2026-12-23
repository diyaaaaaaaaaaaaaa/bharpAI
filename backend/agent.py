"""
The core agent loop (PRD section 5), running on Google's Gemini API
via the google-genai SDK.

Read this file top to bottom once it runs -- everything else in the
project just feeds into this loop: observe -> reason -> act ->
update -> repeat, until a stopping condition fires.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any

from google import genai
from google.genai import types

import trail
from audit_log import log_event
from limits import MAX_SKIPPED_SAVED_PER_TURN
from messages import MessageNotSent, mask_codes, prepare_payment_action
from models import RecoveryCase
from policy_engine import check_action_allowed, check_requires_approval
from prompts import SYSTEM_PROMPT
from schemas import PAYMENT_ACTIONS, InvalidArguments, describe_raw, validate_action
from tools import TOOLS, execute_tool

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

MAX_LOOP_ITERATIONS = 5      # hard safety cap so a bug can never loop forever
MAX_RETRIES_PER_MODEL = 2    # how many times to retry each model before falling back
CALL_TIMEOUT_SECONDS = 45    # hard ceiling per API call -- see _generate_with_timeout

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

# Convert our provider-agnostic TOOLS list (tools.py) into the objects
# the Gemini SDK expects. If you ever swap providers, this is the only
# block that needs to change -- tools.py and policy_engine.py don't
# know or care which LLM is calling them.
_FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name=t["name"],
        description=t["description"],
        parameters_json_schema=t["parameters"],
    )
    for t in TOOLS
]
_GEMINI_TOOL = types.Tool(function_declarations=_FUNCTION_DECLARATIONS)

_GENERATE_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[_GEMINI_TOOL],
    # We run the tool-call loop ourselves (below) so every proposed
    # action passes through the PolicyEngine before it's allowed to run.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def _generate_with_timeout(
    client: genai.Client, model: str, contents, config: types.GenerateContentConfig | None = None
):
    """
    Runs the API call in a background thread and gives up after
    CALL_TIMEOUT_SECONDS no matter what the SDK is doing internally.
    This is what stops a single hung request from blocking your whole
    batch for an hour, like it did once during this build -- the SDK's
    own internal retry logic can silently stack with ours otherwise.

    `config` defaults to the payment-recovery config (_GENERATE_CONFIG)
    so existing callers (run_case, below) don't need to change. A
    second trigger source with its own tools/prompt (see
    checkout_trigger.py) passes its own config through instead --
    that's the one parameter that needed to become swappable for this
    machinery to be reusable across trigger sources.
    """
    future = _executor.submit(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=config if config is not None else _GENERATE_CONFIG,
    )
    return future.result(timeout=CALL_TIMEOUT_SECONDS)


def _call_with_retry(client: genai.Client, contents, config: types.GenerateContentConfig | None = None):
    """
    Free-tier models get overloaded (503 'high demand') and rate-limited
    (429) fairly often. This retries each model in MODEL_FALLBACK_CHAIN
    a couple of times with backoff, then moves to the next model before
    giving up entirely -- so a temporary spike on Google's side doesn't
    crash your whole batch run over one unlucky transaction.

    Deliberately reused as-is (imported directly, underscore and all)
    by checkout_trigger.py: the fallback/timeout/backoff logic here is
    the fragile infrastructure that took real debugging to get right
    (see the "what broke" story), and a second trigger source
    shouldn't have to re-derive it from scratch just because it needs
    a different tool schema and prompt. If a third trigger source ever
    needs this too, promote it to a shared llm_client.py rather than
    importing agent internals a second time.
    """
    last_error: Exception | None = None
    for model in MODEL_FALLBACK_CHAIN:
        for attempt in range(MAX_RETRIES_PER_MODEL):
            try:
                return _generate_with_timeout(client, model, contents, config)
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


def run_case(client: genai.Client, case: RecoveryCase):
    # A case that is already closed (or waiting for a human) is never touched again.
    if case.status != "open":
        return case

    txn = case.transaction
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=(
                    f"Failed transaction:\n"
                    f"transaction_id: {txn.transaction_id}\n"
                    f"amount: {txn.amount}\n"
                    f"gateway_response: {txn.gateway_response}\n"
                    f"attempts_so_far: {case.attempts_made}\n\n"
                    f"Diagnose the cause and take the best recovery action."
                ))
            ],
        )
    ]

    for turn in range(1, MAX_LOOP_ITERATIONS + 1):
        response = _call_with_retry(client, contents)

        if response.text:
            log_event(txn.transaction_id, "reasoning", {"text": response.text})
            trail.add_reasoning(case, turn, response.text)

        function_calls = response.function_calls or []
        if not function_calls:
            # Model responded without calling a tool -- nothing left to do.
            case.close_reason = "model_ended_turn_without_further_action"
            break

        # Gemini needs to see its own function_call turn reflected back
        # alongside your function_response turn on the next call.
        contents.append(response.candidates[0].content)

        response_parts = []
        skipped_calls = 0
        for index, call in enumerate(function_calls):
            if index > 0:
                # One action per turn: only the first call is judged and run. Every
                # other call still gets a reply (Gemini requires one per call, in order).
                result = _skip_reply()
                skipped_calls += 1
                if skipped_calls <= MAX_SKIPPED_SAVED_PER_TURN:
                    trail.add_action(case, turn, call.name, None, "skipped", result["reason"])
                    log_event(
                        txn.transaction_id,
                        "action_skipped",
                        {"action": call.name, "input": dict(call.args), "reason": result["reason"]},
                    )
                response_parts.append(types.Part.from_function_response(name=_reply_name(call), response=result))
                continue

            try:
                clean_args = validate_action(PAYMENT_ACTIONS, call.name, call.args)
            except InvalidArguments as problem:
                # Bad arguments never reach policy, approval or the executor, and are not
                # counted as an attempt, a block or an approval request. The bad turn still
                # uses up one of the turns, so a model that keeps doing this ends safely.
                result = {"error": "invalid_arguments", "reason": str(problem)}
                trail.add_action(case, turn, call.name, None, "invalid", str(problem))
                log_event(
                    txn.transaction_id,
                    "action_invalid",
                    {"action": str(call.name), "input": describe_raw(call.args), "reason": str(problem)},
                )
            else:
                allowed, reason = check_action_allowed(case, call.name, clean_args)

                if not allowed:
                    result = {"error": "action_blocked", "reason": reason}
                    trail.add_action(case, turn, call.name, clean_args, "blocked", reason)
                    log_event(
                        txn.transaction_id,
                        "action_blocked",
                        {"action": call.name, "input": dict(clean_args), "reason": reason},
                    )
                    # Record the block on the case itself, not just in the
                    # log file -- this is what lets main.py surface a real
                    # "guardrail activations" count and lets the dashboard
                    # show a guardrail panel per case instead of nothing.
                    case.guardrail_blocks.append(
                        {
                            "action": call.name,
                            "input": dict(clean_args),
                            "reason": reason,
                        }
                    )
                elif check_requires_approval(case, call.name):
                    # Approval is checked BEFORE anything runs. A waiting action never
                    # reaches the executor: the case stops here and a human decides.
                    _hold_for_approval(case, call.name, dict(clean_args))
                    result = {"status": "pending_approval"}
                    trail.add_action(
                        case, turn, call.name, clean_args, "pending_approval", "Needs human approval before it can run."
                    )
                else:
                    try:
                        run_args = prepare_payment_action(case, call.name, clean_args)
                    except MessageNotSent as problem:
                        # Our own data was missing or unsafe. Not a model mistake, not a policy
                        # block, not a contact: nothing is counted and nothing is recorded as sent.
                        result = {"error": "message_not_sent", "reason": str(problem)}
                        trail.add_action(case, turn, call.name, clean_args, "message_not_sent", str(problem))
                        log_event(
                            txn.transaction_id,
                            "message_not_sent",
                            {
                                "action": call.name,
                                "template_id": clean_args.get("template_id"),
                                "channel": clean_args.get("channel"),
                                "reason": str(problem),
                            },
                        )
                    else:
                        result = execute_tool(call.name, run_args, case)
                        result = mask_codes(result)      # the real code is never saved, logged or shown to the model
                        trail.add_action(case, turn, call.name, clean_args, "executed", "", result.get("status"))
                        log_event(
                            txn.transaction_id,
                            "action_executed",
                            {"action": call.name, "input": dict(run_args), "result": result},
                        )
                        _update_case_state(case, call.name, result)

            response_parts.append(
                types.Part.from_function_response(name=_reply_name(call), response=result)
            )

        if skipped_calls > MAX_SKIPPED_SAVED_PER_TURN:
            # A flood of extra calls: every one still got its reply above, but only the first few
            # are saved one by one. One summary keeps the trail and the log small.
            more = skipped_calls - MAX_SKIPPED_SAVED_PER_TURN
            trail.add_skipped_summary(case, turn, more)
            log_event(txn.transaction_id, "action_skipped_more", {"count": more})

        contents.append(types.Content(role="user", parts=response_parts))

        if case.status != "open":
            break

    if case.status == "open":
        # Safety cap hit without a clean resolution -- always close
        # honestly instead of leaving it in limbo.
        case.status = "unresolved"
        log_event(
            txn.transaction_id,
            "case_closed",
            {"status": "unresolved", "reason": case.close_reason or "max_iterations_reached"},
        )

    return case


def _reply_name(call: Any) -> str:
    # The reply must carry the call's name. A junk name (not text) gets an empty name, so
    # building the reply can never crash and end the case.
    return call.name if isinstance(call.name, str) else ""


def _skip_reply() -> dict:
    return {
        "status": "skipped",
        "reason": (
            "Only one action runs per turn, and only your first call was judged. "
            "Choose again if you still need this."
        ),
    }


def _hold_for_approval(case: RecoveryCase, action_name: str, action_input: dict) -> None:
    """
    Park an action that needs human approval. Nothing is executed and no counter moves.
    `pending_action` holds the exact action and arguments, so what a human approves is
    exactly what would run.
    """
    amount = case.transaction.amount
    log_event(
        case.transaction.transaction_id,
        "requires_approval",
        {"action": action_name, "input": action_input, "amount": amount},
    )
    case.approval_flags.append({"action": action_name, "input": action_input, "amount": amount})
    case.pending_action = {"action": action_name, "input": action_input}
    case.status = "pending_approval"
    case.history.append(
        {"action": action_name, "result": {"status": "pending_approval"}, "requires_approval": True}
    )


def _update_case_state(case: RecoveryCase, action_name: str, result: dict):
    if action_name == "retry_payment":
        case.attempts_made += 1
        if result.get("status") == "succeeded":
            case.status = "resolved"
    elif action_name == "send_recovery_message":
        case.messages_sent += 1
        if result.get("status") == "payment_completed":
            case.status = "resolved"
    elif action_name == "offer_alt_method":
        case.alt_method_offers += 1
        if result.get("status") == "payment_completed":
            case.status = "resolved"
    elif action_name == "escalate_to_human":
        case.status = "escalated"
    elif action_name == "mark_unresolved":
        case.status = "unresolved"

    case.history.append({"action": action_name, "result": result})
