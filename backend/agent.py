"""
The OLD payment agent, where Gemini chose every action, kept for comparison only (run_old_agent). The payment agent in
use is payment_agent.py. PAYMENT_TRIGGER is still the base of both: the new agent takes its policy, approval rule,
executor and case updates from here, and replaces who proposes the action.

The payment-recovery trigger: its tools, prompt, policy, approval rule, executor and
first message. The loop itself (observe -> reason -> act -> update -> repeat, and the
order every action goes through) lives in engine.py and is shared with checkout_trigger.py.
"""
from google import genai
from google.genai import types

import untrusted
from engine import MAX_LOOP_ITERATIONS as MAX_LOOP_ITERATIONS  # noqa: F401  (tests import it from here)
from engine import Trigger, run
from messages import prepare_payment_action
from models import RecoveryCase
from policy_engine import check_action_allowed, check_requires_approval
from prompts import SYSTEM_PROMPT
from schemas import PAYMENT_ACTIONS
from tools import TOOLS, execute_tool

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


def _hold_details(case: RecoveryCase, args: dict) -> dict:
    # Saved with an approval request: the amount that made it need approval.
    return {"amount": case.transaction.amount}


# Every step the engine runs for a payment case. Built when this module is imported, so a
# missing policy or approval rule stops the program at startup.
PAYMENT_TRIGGER = Trigger(
    name="payment_recovery",
    log_extra={},
    case_id=lambda case: case.transaction.transaction_id,
    config=_GENERATE_CONFIG,
    first_message=untrusted.payment_user_message,
    actions=PAYMENT_ACTIONS,
    policy=lambda case, name, args: check_action_allowed(case, name, args),
    approval=lambda case, name, args: check_requires_approval(case, name),
    approval_details=_hold_details,
    prepare=prepare_payment_action,
    # Looked up when called (not captured now), so tests can swap the executor for a spy.
    execute=lambda name, args, case: execute_tool(name, args, case),
    update_state=lambda case, name, result: _update_case_state(case, name, result),
)


def run_old_agent(client: genai.Client, case: RecoveryCase):
    """The old agent. For comparison only: the agent in use is payment_agent.run_case."""
    return run(PAYMENT_TRIGGER, client, case)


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
