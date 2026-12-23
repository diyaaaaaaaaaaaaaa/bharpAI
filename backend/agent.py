"""
The core agent loop (PRD section 5), running on Google's Gemini API
via the google-genai SDK.

Read this file top to bottom once it runs -- everything else in the
project just feeds into this loop: observe -> reason -> act ->
update -> repeat, until a stopping condition fires.
"""
from typing import Any

from google import genai
from google.genai import types

import trail
import untrusted
from audit_log import log_event
from limits import MAX_SKIPPED_SAVED_PER_TURN
from llm_client import call_with_retry
from messages import MessageNotSent, mask_codes, prepare_payment_action
from models import RecoveryCase
from policy_engine import check_action_allowed, check_requires_approval
from prompts import SYSTEM_PROMPT
from schemas import PAYMENT_ACTIONS, InvalidArguments, describe_raw, validate_action
from tools import TOOLS, execute_tool

MAX_LOOP_ITERATIONS = 5      # hard safety cap so a bug can never loop forever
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


def _call_with_retry(client: genai.Client, contents, config: types.GenerateContentConfig | None = None):
    """
    The model call for this agent: llm_client.call_with_retry with the payment-recovery config as the
    default. (checkout_trigger.py imports this name and passes its own config.) Kept as a thin wrapper
    so the name the loops and the tests use does not change.
    """
    return call_with_retry(client, contents, config if config is not None else _GENERATE_CONFIG)


def run_case(client: genai.Client, case: RecoveryCase):
    # A case that is already closed (or waiting for a human) is never touched again.
    if case.status != "open":
        return case

    txn = case.transaction
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=untrusted.payment_user_message(case))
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
