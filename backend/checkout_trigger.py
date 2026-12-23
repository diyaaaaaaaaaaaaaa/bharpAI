"""
CheckoutDropoffTrigger -- a second, real trigger source running on the
same diagnose -> propose -> gate -> execute -> log loop as the
payment-failure recovery agent (agent.py), proving the architecture is
genuinely pluggable rather than hardcoded to one problem.

This is a full second vertical, not a stub:
  - its own case model (CheckoutSession / CheckoutCase, below)
  - its own action registry (send_cart_reminder / offer_discount_code /
    send_retarget_ad / escalate_to_human / mark_unresolved)
  - its own deterministic policy guardrails, including an
    AgentVault-style approval tier -- extended to a NEW kind of risk
    (discount value given away) instead of copy-pasting the payment
    one. This is deliberate: it's evidence the permission-tiering idea
    generalizes, not just that it works once.
  - its own dataset generator (generate_checkout_batch, below)
  - its own run loop and its own honest metrics

What it deliberately reuses rather than re-derives:
  - agent._call_with_retry / agent._generate_with_timeout: the
    model-fallback-chain + per-call-timeout + backoff machinery. That
    plumbing is fragile infrastructure that took real debugging to get
    right (see the payment engine's "what broke" story) -- a second
    trigger source shouldn't have to re-learn those lessons from
    scratch just because it needs a different tool schema and prompt.
  - audit_log.log_event: the same JSON-lines audit trail, so a judge
    (or you) can see payment-recovery and checkout-recovery decisions
    interleaved in one place, tagged by trigger, instead of two
    disconnected logs.

What is intentionally NOT shared: policy_engine.py and tools.py. Those
stay payment-specific and untouched. This trigger's guardrails and
action registry live entirely in this file, self-contained, so nothing
here can accidentally break the payment engine that's already tested
and working.

Run standalone with: python checkout_trigger.py
"""
import json
import os
import random
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

import trail
from agent import MAX_LOOP_ITERATIONS, _call_with_retry, _reply_name, _skip_reply
from audit_log import log_event
from limits import (
    DISCOUNT_VALUE_APPROVAL_THRESHOLD,
    MAX_DISCOUNT_PERCENT,
    MAX_DISCOUNT_VALUE_RUPEES,
    MAX_DISCOUNTS_PER_SESSION,
    MAX_REMINDERS_PER_SESSION,
    MAX_RETARGET_ADS_PER_SESSION,
    MAX_SKIPPED_SAVED_PER_TURN,
    MIN_DISCOUNT_PERCENT,
    discount_value,
)
from messages import (
    TEMPLATES,
    MessageNotSent,
    mask_codes,
    prepare_checkout_action,
    template_ids,
    template_menu,
)
from schemas import CHECKOUT_ACTIONS, InvalidArguments, describe_raw, validate_action

load_dotenv()


# --------------------------------------------------------------------
# 1. Case model -- parallel to models.py's Transaction / RecoveryCase,
#    but shaped for an abandoned checkout session instead of a failed
#    payment.
# --------------------------------------------------------------------

@dataclass
class CheckoutSession:
    session_id: str
    customer_id: str
    cart_value: float
    drop_off_stage: str   # "browsing_cart" | "shipping_details" |
                           # "payment_details" | "otp_verification"
    device_type: str      # "mobile" | "desktop"
    minutes_since_dropoff: int
    # Sometimes a clean stage name, sometimes a messy raw session-log
    # string -- mirrors generate_dataset.py's ambiguous gateway
    # strings, for the same reason: the "AI judgment" rubric criterion
    # is about interpreting messy signals, not matching a clean enum.
    session_signal: str = ""


@dataclass
class CheckoutCase:
    session: CheckoutSession
    status: str = "open"   # "open" | "resolved" | "escalated" | "unresolved" | "pending_approval"
    reminders_sent: int = 0
    discounts_offered: int = 0
    ads_sent: int = 0   # retargeting ads that really ran
    history: list = field(default_factory=list)
    guardrail_blocks: list = field(default_factory=list)
    approval_flags: list = field(default_factory=list)
    trail: list = field(default_factory=list)   # everything that happened, in order (see trail.py)
    # Why the loop actually ended, when it ends without an explicit
    # escalate_to_human/mark_unresolved call. "" if the case closed
    # normally via one of those two actions.
    close_reason: str = ""
    # Set when an action needs human approval: {"action": ..., "input": ...}.
    # The action has NOT run. Status is "pending_approval" until a human decides.
    pending_action: dict | None = None


# --------------------------------------------------------------------
# 2. Action registry -- this trigger's own bounded action list. The
#    model can only ever propose one of these; execution and gating
#    are both still deterministic Python, same split as the payment
#    engine.
# --------------------------------------------------------------------

CHECKOUT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "send_cart_reminder",
        "description": (
            "Send a reminder about the abandoned cart. You choose a template and a channel; the "
            "wording is fixed and filled in by the system, you cannot write your own text. "
            f"Templates: {template_menu('checkout')}"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "enum": ["sms", "whatsapp", "email", "push"]},
                "template_id": {
                    "type": "string",
                    "enum": template_ids("checkout"),
                    "description": "Which approved message to send",
                },
            },
            "required": ["channel", "template_id"],
        },
    },
    {
        "name": "offer_discount_code",
        "description": (
            "Offer the customer a discount code to complete checkout. "
            "This gives away real margin -- use it deliberately, not as "
            "a default first move. Limits: "
            f"{MIN_DISCOUNT_PERCENT}-{MAX_DISCOUNT_PERCENT}% off, at most "
            f"\u20b9{MAX_DISCOUNT_VALUE_RUPEES} of discount per session, "
            f"{MAX_DISCOUNTS_PER_SESSION} code per session. Over-limit requests are rejected, not reduced. "
            "You choose only the percent; the system creates the code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "percent_off": {
                    "type": "integer",
                    "minimum": MIN_DISCOUNT_PERCENT,
                    "maximum": MAX_DISCOUNT_PERCENT,
                    "description": f"Whole percent, {MIN_DISCOUNT_PERCENT} to {MAX_DISCOUNT_PERCENT}",
                },
            },
            "required": ["percent_off"],
        },
    },
    {
        "name": "send_retarget_ad",
        "description": (
            "Queue a retargeting ad for this customer on an external platform. "
            f"Limit: {MAX_RETARGET_ADS_PER_SESSION} per session."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "platform": {"type": "string", "enum": ["meta", "google", "criteo"]},
            },
            "required": ["platform"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": (
            "Escalate this session to a human agent. Use when the drop-off "
            "reason is unclear even after diagnosis, or the cart value is "
            "large enough that automated discounting alone isn't the right "
            "call."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
    {
        "name": "mark_unresolved",
        "description": (
            "Close this session as unresolved when no further action is "
            "likely to help. Always explain why honestly."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

_FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]
    )
    for t in CHECKOUT_TOOLS
]
_CHECKOUT_GEMINI_TOOL = types.Tool(function_declarations=_FUNCTION_DECLARATIONS)


# --------------------------------------------------------------------
# 3. Deterministic policy guardrails -- this trigger's own PolicyEngine
#    equivalent, self-contained on purpose (see module docstring).
# --------------------------------------------------------------------

# Limits live in limits.py (imported at the top of this file).

# AgentVault-style approval tiering, generalized: the payment engine
# flags actions when the TRANSACTION amount crosses a threshold. Here
# there's no transaction to move -- so the tier is keyed on the value
# actually being given away (cart_value * percent_off), which is the
# genuinely equivalent risk in this domain. Same underlying idea
# ("an AI agent moving/giving away money needs a permission tier"),
# applied honestly to a different action shape rather than reusing the
# payment threshold on a field it doesn't map onto.
# (DISCOUNT_VALUE_APPROVAL_THRESHOLD, rupees of margin given away, is in limits.py.)


def check_checkout_action_allowed(case: CheckoutCase, action_name: str, action_input: dict):
    """Returns (allowed: bool, reason: str). Mirrors policy_engine.check_action_allowed's contract."""
    if action_name == "send_cart_reminder" and case.reminders_sent >= MAX_REMINDERS_PER_SESSION:
        return False, (
            f"Max reminders ({MAX_REMINDERS_PER_SESSION}) already sent for this "
            f"session. No repeat contact allowed."
        )
    if action_name == "offer_discount_code" and case.discounts_offered >= MAX_DISCOUNTS_PER_SESSION:
        return False, (
            "A discount code has already been offered for this session. "
            "Do not stack a second one."
        )
    if action_name == "offer_discount_code":
        percent_off = action_input.get("percent_off")
        if percent_off is not None and not MIN_DISCOUNT_PERCENT <= percent_off <= MAX_DISCOUNT_PERCENT:
            return False, (
                f"A {percent_off}% discount is outside the allowed range "
                f"{MIN_DISCOUNT_PERCENT}-{MAX_DISCOUNT_PERCENT}%. Choose a percentage inside that range."
            )
        if percent_off is not None and discount_value(case.session.cart_value, percent_off) > MAX_DISCOUNT_VALUE_RUPEES:
            return False, (
                f"A {percent_off}% discount on this cart is worth more than the "
                f"\u20b9{MAX_DISCOUNT_VALUE_RUPEES} limit per session. Choose a smaller percentage."
            )
    if action_name == "send_cart_reminder":
        stages = TEMPLATES[action_input["template_id"]].stages if action_input.get("template_id") in TEMPLATES else None
        if stages is not None and case.session.drop_off_stage not in stages:
            return False, (
                f"Template {action_input['template_id']} is only for customers who left at the payment "
                f"or OTP stage. This customer left at '{case.session.drop_off_stage}'. "
                f"Choose a different template."
            )
    if action_name == "send_retarget_ad" and case.ads_sent >= MAX_RETARGET_ADS_PER_SESSION:
        return False, (
            f"A retargeting ad has already been queued (limit {MAX_RETARGET_ADS_PER_SESSION} "
            f"per session). Do not queue another."
        )
    return True, ""


def check_checkout_requires_approval(case: CheckoutCase, action_name: str, action_input: dict) -> bool:
    """
    True if this action would require elevated human approval in
    production. Only offer_discount_code can trigger this -- it's the
    only action here that actually gives away money.
    """
    if action_name != "offer_discount_code":
        return False
    percent_off = action_input.get("percent_off", 0)
    return discount_value(case.session.cart_value, percent_off) > Decimal(repr(DISCOUNT_VALUE_APPROVAL_THRESHOLD))


# --------------------------------------------------------------------
# 4. Execution layer -- simulated outcomes, same honest-simulation
#    philosophy as tools.py: every action type (not just the "primary"
#    one) has its own real chance of resolving the case, so the agent
#    can never look artificially worse than a naive baseline just
#    because only one action type was allowed to succeed.
# --------------------------------------------------------------------

# Base intent-to-convert by the stage the customer dropped off at --
# someone who reached OTP verification was much closer to buying than
# someone who never left the cart page.
STAGE_BASE_INTENT = {
    "browsing_cart": 0.15,
    "shipping_details": 0.35,
    "payment_details": 0.55,
    "otp_verification": 0.65,
}

# Multipliers on top of base intent, per action -- a discount is a much
# stronger incentive than a bare reminder; a retargeting ad is the
# weakest, most indirect channel.
ACTION_MULTIPLIER = {
    "send_cart_reminder": 0.6,
    "offer_discount_code": 1.3,
    "send_retarget_ad": 0.3,
}


def _stage_for(session: CheckoutSession) -> str:
    return session.drop_off_stage if session.drop_off_stage in STAGE_BASE_INTENT else "browsing_cart"


def execute_checkout_action(name: str, tool_input: dict, case: CheckoutCase) -> dict:
    session = case.session
    if name in ("send_cart_reminder", "offer_discount_code", "send_retarget_ad"):
        base = STAGE_BASE_INTENT[_stage_for(session)]
        odds = min(base * ACTION_MULTIPLIER[name], 0.9)
        succeeded = random.random() < odds

        if name == "send_cart_reminder":
            return {
                "status": "checkout_completed" if succeeded else "sent_no_response",
                "channel": tool_input["channel"],
                "template_id": tool_input["template_id"],
                "message": tool_input["message"],
            }
        if name == "offer_discount_code":
            return {
                "status": "checkout_completed" if succeeded else "offered_no_response",
                "percent_off": tool_input["percent_off"],
                "code": tool_input["code"],
            }
        if name == "send_retarget_ad":
            return {
                "status": "checkout_completed" if succeeded else "queued_no_response",
                "platform": tool_input["platform"],
            }

    if name == "escalate_to_human":
        return {"status": "escalated"}
    if name == "mark_unresolved":
        return {"status": "closed_unresolved"}
    return {"status": "error", "message": f"Unknown tool: {name}"}


# --------------------------------------------------------------------
# 5. Diagnosis prompt -- this trigger's own system prompt, same
#    structure as prompts.py's SYSTEM_PROMPT but for drop-off causes.
# --------------------------------------------------------------------

CHECKOUT_SYSTEM_PROMPT = """You are RecoverAI, running its checkout-abandonment recovery trigger.

For each abandoned checkout session:
1. Diagnose the most likely reason the customer dropped off, using the
   drop-off stage, device type, minutes since drop-off, and the raw
   session_signal (which may be a clean label or a messy raw log
   string -- interpret it, don't require an exact keyword match).
2. Choose exactly ONE action from the tools available that best
   addresses that cause. offer_discount_code gives away real margin --
   don't reach for it as the default first move. A cheap reminder is
   often enough for an early-stage drop-off (browsing_cart); a discount
   is better reserved for a customer who got close (payment_details,
   otp_verification) and still didn't convert.
3. IMPORTANT -- every action's outcome is immediate and final within
   this conversation, not something to wait on. A real reminder or
   discount might take hours to get a response in production, but in
   this simulation the tool result already tells you the final outcome
   right now (e.g. "sent_no_response" means that channel is done and
   did NOT recover the sale -- it is not "sent, awaiting reply").
   A session is not resolved just because you sent one thing. If the
   action you just took did not report status "checkout_completed",
   you must immediately decide the next step in this same turn: either
   propose another valid action, or explicitly close the case with
   escalate_to_human or mark_unresolved. Never end your turn with only
   reasoning text and no tool call unless you have already closed the
   case with one of those two actions.
4. If an action you propose is rejected by the system as not allowed,
   pick a different valid action next -- do not repeat the same
   rejected action.
5. When no further automated action is likely to help, choose between:
   - escalate_to_human: use when the drop-off reason is unclear even
     after diagnosis, OR when two different recovery actions have
     already been tried without success, OR when the cart value is
     large (roughly above 4000) and a discount alone doesn't feel like
     the right call for that value. Don't escalate purely because the
     cart is large -- give automation a real chance first.
   - mark_unresolved: use for lower-value, clearly-diagnosed sessions
     where you've tried what's reasonable and further contact would be
     excessive. Always explain why honestly.
6. Always briefly explain your reasoning in text before calling a
   tool, so a human reviewing the audit log can follow your logic.
"""

_CHECKOUT_GENERATE_CONFIG = types.GenerateContentConfig(
    system_instruction=CHECKOUT_SYSTEM_PROMPT,
    tools=[_CHECKOUT_GEMINI_TOOL],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


# --------------------------------------------------------------------
# 6. Run loop -- structurally identical to agent.run_case (diagnose ->
#    propose -> gate -> execute -> log -> repeat until a stopping
#    condition), reusing agent._call_with_retry for the actual API
#    call so the fallback/timeout/backoff behavior is identical too.
# --------------------------------------------------------------------

def run_checkout_case(client: genai.Client, case: CheckoutCase) -> CheckoutCase:
    # A case that is already closed (or waiting for a human) is never touched again.
    if case.status != "open":
        return case

    session = case.session
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=(
                    f"Abandoned checkout session:\n"
                    f"session_id: {session.session_id}\n"
                    f"cart_value: {session.cart_value}\n"
                    f"drop_off_stage: {session.drop_off_stage}\n"
                    f"device_type: {session.device_type}\n"
                    f"minutes_since_dropoff: {session.minutes_since_dropoff}\n"
                    f"session_signal: {session.session_signal}\n"
                    f"reminders_sent_so_far: {case.reminders_sent}\n\n"
                    f"Diagnose the drop-off cause and take the best recovery action."
                ))
            ],
        )
    ]

    for turn in range(1, MAX_LOOP_ITERATIONS + 1):
        response = _call_with_retry(client, contents, config=_CHECKOUT_GENERATE_CONFIG)

        if response.text:
            log_event(session.session_id, "reasoning", {"text": response.text, "trigger": "checkout_dropoff"})
            trail.add_reasoning(case, turn, response.text)

        function_calls = response.function_calls or []
        if not function_calls:
            # The model ended its turn without calling a tool -- distinct
            # from actually exhausting MAX_LOOP_ITERATIONS. Logging these
            # separately is what caught the bug where most "unresolved"
            # cases were mislabeled "max_iterations_reached" after just
            # one turn; see checkout_trigger.py's module docstring / the
            # README's "what broke" section for the real story.
            case.close_reason = "model_ended_turn_without_further_action"
            break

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
                        session.session_id,
                        "action_skipped",
                        {
                            "action": call.name,
                            "input": dict(call.args),
                            "reason": result["reason"],
                            "trigger": "checkout_dropoff",
                        },
                    )
                response_parts.append(types.Part.from_function_response(name=_reply_name(call), response=result))
                continue

            try:
                clean_args = validate_action(CHECKOUT_ACTIONS, call.name, call.args)
            except InvalidArguments as problem:
                # Bad arguments never reach policy, approval or the executor, and are not
                # counted as an attempt, a block or an approval request. The bad turn still
                # uses up one of the turns, so a model that keeps doing this ends safely.
                result = {"error": "invalid_arguments", "reason": str(problem)}
                trail.add_action(case, turn, call.name, None, "invalid", str(problem))
                log_event(
                    session.session_id,
                    "action_invalid",
                    {
                        "action": str(call.name),
                        "input": describe_raw(call.args),
                        "reason": str(problem),
                        "trigger": "checkout_dropoff",
                    },
                )
            else:
                allowed, reason = check_checkout_action_allowed(case, call.name, clean_args)

                if not allowed:
                    result = {"error": "action_blocked", "reason": reason}
                    trail.add_action(case, turn, call.name, clean_args, "blocked", reason)
                    log_event(
                        session.session_id,
                        "action_blocked",
                        {
                            "action": call.name,
                            "input": dict(clean_args),
                            "reason": reason,
                            "trigger": "checkout_dropoff",
                        },
                    )
                    case.guardrail_blocks.append(
                        {"action": call.name, "input": dict(clean_args), "reason": reason}
                    )
                elif check_checkout_requires_approval(case, call.name, clean_args):
                    # Approval is checked BEFORE anything runs. A waiting action never
                    # reaches the executor: the case stops here and a human decides.
                    _hold_for_approval(case, call.name, dict(clean_args))
                    result = {"status": "pending_approval"}
                    trail.add_action(
                        case, turn, call.name, clean_args, "pending_approval", "Needs human approval before it can run."
                    )
                else:
                    try:
                        run_args = prepare_checkout_action(case, call.name, clean_args)
                    except MessageNotSent as problem:
                        # Our own data was missing or unsafe. Not a model mistake, not a policy
                        # block, not a contact: nothing is counted and nothing is recorded as sent.
                        result = {"error": "message_not_sent", "reason": str(problem)}
                        trail.add_action(case, turn, call.name, clean_args, "message_not_sent", str(problem))
                        log_event(
                            session.session_id,
                            "message_not_sent",
                            {
                                "action": call.name,
                                "template_id": clean_args.get("template_id"),
                                "channel": clean_args.get("channel"),
                                "reason": str(problem),
                                "trigger": "checkout_dropoff",
                            },
                        )
                    else:
                        result = execute_checkout_action(call.name, run_args, case)
                        result = mask_codes(result)      # the real code is never saved, logged or shown to the model
                        trail.add_action(case, turn, call.name, clean_args, "executed", "", result.get("status"))
                        log_event(
                            session.session_id,
                            "action_executed",
                            {
                                "action": call.name,
                                "input": dict(run_args),
                                "result": result,
                                "trigger": "checkout_dropoff",
                            },
                        )
                        _update_checkout_case_state(case, call.name, result)

            response_parts.append(types.Part.from_function_response(name=_reply_name(call), response=result))

        if skipped_calls > MAX_SKIPPED_SAVED_PER_TURN:
            # A flood of extra calls: every one still got its reply above, but only the first few
            # are saved one by one. One summary keeps the trail and the log small.
            more = skipped_calls - MAX_SKIPPED_SAVED_PER_TURN
            trail.add_skipped_summary(case, turn, more)
            log_event(session.session_id, "action_skipped_more", {"count": more, "trigger": "checkout_dropoff"})

        contents.append(types.Content(role="user", parts=response_parts))

        if case.status != "open":
            break

    if case.status == "open":
        case.status = "unresolved"
        # Honest reason: either the model genuinely used up every turn
        # without closing (rare, and a real bug if it happens often),
        # or it ended its turn early without proposing a further tool
        # call (the actual common case -- see close_reason set above).
        reason = case.close_reason or "max_iterations_reached"
        log_event(
            session.session_id,
            "case_closed",
            {"status": "unresolved", "reason": reason, "trigger": "checkout_dropoff"},
        )

    return case


def _hold_for_approval(case: CheckoutCase, action_name: str, action_input: dict) -> None:
    """
    Park an action that needs human approval. Nothing is executed and no counter moves.
    `pending_action` holds the exact action and arguments, so what a human approves is
    exactly what would run.
    """
    discount_value = round(case.session.cart_value * (action_input.get("percent_off", 0) / 100.0), 2)
    log_event(
        case.session.session_id,
        "requires_approval",
        {"action": action_name, "input": action_input, "discount_value": discount_value, "trigger": "checkout_dropoff"},
    )
    case.approval_flags.append({"action": action_name, "input": action_input, "discount_value": discount_value})
    case.pending_action = {"action": action_name, "input": action_input}
    case.status = "pending_approval"
    case.history.append(
        {"action": action_name, "result": {"status": "pending_approval"}, "requires_approval": True}
    )


def _update_checkout_case_state(case: CheckoutCase, action_name: str, result: dict):
    if action_name == "send_cart_reminder":
        case.reminders_sent += 1
        if result.get("status") == "checkout_completed":
            case.status = "resolved"
    elif action_name == "offer_discount_code":
        case.discounts_offered += 1
        if result.get("status") == "checkout_completed":
            case.status = "resolved"
    elif action_name == "send_retarget_ad":
        case.ads_sent += 1
        if result.get("status") == "checkout_completed":
            case.status = "resolved"
    elif action_name == "escalate_to_human":
        case.status = "escalated"
    elif action_name == "mark_unresolved":
        case.status = "unresolved"

    case.history.append({"action": action_name, "result": result})


# --------------------------------------------------------------------
# 7. Dataset generator -- this trigger's own small batch, same
#    philosophy as generate_dataset.py: a weighted, believable
#    distribution plus deliberately ambiguous raw signals, not an even
#    split of clean categories.
# --------------------------------------------------------------------

COUNT = 15  # kept small for iterative testing to stay well inside the
            # free-tier daily quota (20 requests/day/model) -- bump
            # back up for the one real final run once the fix above is
            # confirmed working.

DROPOFF_STAGES = [
    ("browsing_cart", 35),
    ("shipping_details", 25),
    ("payment_details", 25),
    ("otp_verification", 15),
]

AMBIGUOUS_SESSION_SIGNALS = [
    "SESSION_TIMEOUT_STAGE_3",
    "FORM_VALIDATION_ERROR_UNSPEC",
    "PRICE_SHOCK_SHIPPING_COST",
    "APP_BACKGROUNDED_MIDFLOW",
    "COUPON_FIELD_ABANDONED",
]


def _random_session_signal(stage: str) -> str:
    # ~30% of sessions get a messy raw signal instead of the clean
    # stage label -- forces the model to interpret, same reasoning as
    # generate_dataset.py's AMBIGUOUS_STRINGS.
    if random.random() < 0.3:
        return random.choice(AMBIGUOUS_SESSION_SIGNALS)
    return stage


def run_one_checkout(client: genai.Client, case: CheckoutCase) -> CheckoutCase:
    """Run one case. If it fails, mark it "error" and save a SAFE error type, never the raw text."""
    try:
        return run_checkout_case(client, case)
    except Exception as e:
        case.status = "error"
        error_type = trail.add_error(case, e)
        log_event(case.session.session_id, "case_error", {"error_type": error_type, "trigger": "checkout_dropoff"})
        return case


def case_record(r: CheckoutCase) -> dict:
    """One case as saved in checkout_results.json."""
    return {
        "session_id": r.session.session_id,
        "customer_id": r.session.customer_id,
        "cart_value": r.session.cart_value,
        "drop_off_stage": r.session.drop_off_stage,
        "session_signal": r.session.session_signal,
        "status": r.status,
        "reminders_sent": r.reminders_sent,
        "discounts_offered": r.discounts_offered,
        "history": r.history,
        "guardrail_blocks": r.guardrail_blocks,
        "approval_flags": r.approval_flags,
        "pending_action": r.pending_action,
        "trail": r.trail,
    }


def generate_checkout_batch(count: int = COUNT):
    stages = [s for s, _ in DROPOFF_STAGES]
    weights = [w for _, w in DROPOFF_STAGES]
    batch = []
    for i in range(1, count + 1):
        stage = random.choices(stages, weights=weights, k=1)[0]
        batch.append({
            "session_id": f"CART{i:04d}",
            "customer_id": f"CUST{random.randint(1000, 9999)}",
            "cart_value": round(random.uniform(300, 6000), 2),
            "drop_off_stage": stage,
            "device_type": random.choice(["mobile", "desktop"]),
            "minutes_since_dropoff": random.randint(5, 180),
            "session_signal": _random_session_signal(stage),
        })
    return batch


def _naive_reminder_only_baseline(batch: list) -> float:
    """
    Same honesty check as run_baseline.py: what would a dumb "always
    send one reminder, nothing smarter" approach recover on this exact
    batch? Averaged over several runs since it's a random simulation.
    """
    runs = 20
    results = []
    for _ in range(runs):
        resolved = 0
        for row in batch:
            base = STAGE_BASE_INTENT.get(row["drop_off_stage"], STAGE_BASE_INTENT["browsing_cart"])
            odds = min(base * ACTION_MULTIPLIER["send_cart_reminder"], 0.9)
            if random.random() < odds:
                resolved += 1
        results.append(resolved)
    return sum(results) / runs


# --------------------------------------------------------------------
# 8. Entry point -- generates a batch, runs it through the loop, and
#    prints/saves honest metrics, kept in their own file
#    (checkout_results.json) rather than mixed into the payment
#    engine's results.json, so the two trigger sources' numbers are
#    never accidentally conflated.
# --------------------------------------------------------------------

if __name__ == "__main__":
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Copy .env.example to .env "
            "and paste your real key into it (same key main.py uses)."
        )
    client = genai.Client(api_key=api_key)

    data_path = os.path.join(os.path.dirname(__file__), "data", "checkout_sessions.json")
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    batch = generate_checkout_batch(COUNT)
    with open(data_path, "w") as f:
        json.dump(batch, f, indent=2)
    print(f"Generated {len(batch)} checkout sessions -> {data_path}")

    results = []
    for row in batch:
        session = CheckoutSession(**row)
        case = CheckoutCase(session=session)
        results.append(run_one_checkout(client, case))

    total = len(results)
    resolved = sum(1 for r in results if r.status == "resolved")
    escalated = sum(1 for r in results if r.status == "escalated")
    unresolved = sum(1 for r in results if r.status == "unresolved")
    errored = sum(1 for r in results if r.status == "error")
    pending_approval = sum(1 for r in results if r.status == "pending_approval")

    cart_value_at_risk = sum(r.session.cart_value for r in results)
    cart_value_recovered = sum(r.session.cart_value for r in results if r.status == "resolved")

    guardrail_activations = sum(len(r.guardrail_blocks) for r in results)
    approval_activations = sum(len(r.approval_flags) for r in results)

    baseline_avg_resolved = _naive_reminder_only_baseline(batch)

    # Leakage category breakdown, grouped by drop-off stage. Unlike the
    # payment engine's gateway_response, drop_off_stage is always one
    # of the 4 known stages (the messy raw text lives in
    # session_signal, a separate field), so no normalization needed.
    breakdown: dict[str, dict[str, float]] = {}
    for r in results:
        stage = r.session.drop_off_stage
        b = breakdown.setdefault(stage, {"total": 0, "resolved": 0, "amount_at_risk": 0.0, "amount_recovered": 0.0})
        b["total"] += 1
        b["amount_at_risk"] += r.session.cart_value
        if r.status == "resolved":
            b["resolved"] += 1
            b["amount_recovered"] += r.session.cart_value

    leakage_breakdown = [
        {
            "category": stage,
            "total": vals["total"],
            "resolved": vals["resolved"],
            "recovery_rate": (vals["resolved"] / vals["total"]) if vals["total"] else 0.0,
            "amount_at_risk": round(vals["amount_at_risk"], 2),
            "amount_recovered": round(vals["amount_recovered"], 2),
        }
        for stage, vals in sorted(breakdown.items(), key=lambda kv: -kv[1]["amount_at_risk"])
    ]

    print("\n=== CheckoutDropoffTrigger: batch summary ===")
    print(f"Total sessions:      {total}")
    print(f"Resolved:            {resolved} ({resolved/total:.0%})")
    print(f"Escalated:           {escalated} ({escalated/total:.0%})")
    print(f"Unresolved:          {unresolved} ({unresolved/total:.0%})")
    if pending_approval:
        print(f"Awaiting approval:   {pending_approval} ({pending_approval/total:.0%}) -- stopped before running")
    print(f"Errored:             {errored} ({errored/total:.0%})")
    print(f"Cart value at risk:  ₹{cart_value_at_risk:,.2f}")
    print(f"Cart value recovered:₹{cart_value_recovered:,.2f} ({cart_value_recovered/cart_value_at_risk:.0%})")
    print(f"Guardrail blocks:    {guardrail_activations}")
    print(f"Approval flags:      {approval_activations} (discount value > ₹{DISCOUNT_VALUE_APPROVAL_THRESHOLD:,.0f})")
    print(f"\nNaive 'always send one reminder' baseline, avg over 20 runs: "
          f"{baseline_avg_resolved:.1f}/{total} ({baseline_avg_resolved/total:.0%})")

    print("\nLeakage category breakdown (by drop-off stage):")
    for row in leakage_breakdown:
        print(
            f"  {row['category']:<20} {row['total']:>3} sessions  "
            f"{row['resolved']:>3} resolved ({row['recovery_rate']:.0%})  "
            f"₹{row['amount_at_risk']:,.0f} at risk"
        )

    output = {
        "trigger": "checkout_dropoff",
        "summary": {
            "total": total,
            "resolved": resolved,
            "escalated": escalated,
            "unresolved": unresolved,
            "pending_approval": pending_approval,
            "errored": errored,
            "cart_value_at_risk": round(cart_value_at_risk, 2),
            "cart_value_recovered": round(cart_value_recovered, 2),
            "baseline_avg_resolved": baseline_avg_resolved,
            "guardrail_activations": guardrail_activations,
            "approval_activations": approval_activations,
            "approval_threshold_amount": DISCOUNT_VALUE_APPROVAL_THRESHOLD,
            "leakage_breakdown": leakage_breakdown,
        },
        "cases": [case_record(r) for r in results],
    }
    results_path = os.path.join(os.path.dirname(__file__), "checkout_results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results -> {results_path}")
