"""
The rules of every baseline, in one place. Written on RULES_DATE and not changed after results exist:
a test pins the fingerprint below, so a quiet edit fails. A different rule is a NEW baseline.

A baseline is a stand-in for the model. It may use only what the model sees: the first message
(the cleaned case data) and the replies to its own earlier actions. So this file imports no case
object and nothing about how likely an action is to work. Everything else (validation, policy,
approval, caps, one action per turn, the 5-turn limit) is done by the real engine, not here.

How a plan is read (each step is [action, arguments, mode]):
  mode "once"      the step is tried once. Any reply (done, failed, blocked, invalid) moves on.
  mode "to_limit"  the step is repeated up to the retry limit for the failure cause. An error reply
                   (blocked, invalid, not sent) ends the repeats early.
  When the steps are used up, the plan closes the case with its "close" action.
  A reply of "pending approval" is never seen: the engine stops and the case waits for a human.
  A success is never seen either: the case is resolved and the engine stops.
"""
import hashlib
import json
from typing import Any

import untrusted
from limits import UNKNOWN_CAUSE, classify_cause, retry_limit_for

RULES_DATE = "2026-12-23"

_RETRY: list[Any] = ["retry_payment", {"delay_minutes": 5}]
_MSG_AGAIN: list[Any] = ["send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}]
_MSG_OTHER: list[Any] = ["send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_OTHER_METHOD"}]
_ALT_UPI: list[Any] = ["offer_alt_method", {"methods": ["upi"]}]
_ALT_TWO: list[Any] = ["offer_alt_method", {"methods": ["upi", "wallet"]}]

_REMINDER: list[Any] = ["send_cart_reminder", {"channel": "sms", "template_id": "@by_stage"}]
_DISCOUNT: list[Any] = ["offer_discount_code", {"percent_off": 10}]
_AD: list[Any] = ["send_retarget_ad", {"platform": "meta"}]

UNRESOLVED_REASON = "Baseline plan finished without recovery."
ESCALATE_REASON = "Baseline could not tell the cause; handed to a person."


def _plan(steps: list[tuple[list[Any], str]], close: str = "mark_unresolved") -> dict[str, Any]:
    return {"steps": [[s[0], s[1], mode] for s, mode in steps], "close": close}


# payment: plans by failure cause ("*" = the same plan for every cause)
PAYMENT_RULES: dict[str, dict[str, Any]] = {
    # Retry once, then stop.
    "retry_once": {"*": _plan([(_RETRY, "once")])},
    # Retry up to the limit for that cause, then stop.
    "retry_to_limit": {"*": _plan([(_RETRY, "to_limit")])},
    # One rule per cause. An unknown cause: retry once, then hand to a person.
    "rule_per_cause": {
        "network_timeout": _plan([(_RETRY, "to_limit")]),
        "bank_server_error": _plan([(_RETRY, "to_limit")]),
        "insufficient_funds": _plan([(_MSG_AGAIN, "once"), (_ALT_UPI, "once")]),
        "card_declined": _plan([(_ALT_TWO, "once"), (_MSG_OTHER, "once")]),
        UNKNOWN_CAUSE: _plan([(_RETRY, "once")], close="escalate_to_human"),
    },
    # Everything policy allows, actions that need no approval first: the message, then retries
    # up to the limit for the cause, then the alternate method.
    "try_every_action": {"*": _plan([(_MSG_AGAIN, "once"), (_RETRY, "to_limit"), (_ALT_TWO, "once")])},
}

# checkout: plans by the stage where the customer left ("*" = the same plan for every stage)
CHECKOUT_STAGES = ("browsing_cart", "shipping_details", "payment_details", "otp_verification")
CHECKOUT_RULES: dict[str, dict[str, Any]] = {
    # One reminder, then stop.
    "reminder_once": {"*": _plan([(_REMINDER, "once")])},
    # Every checkout action in turn (each is allowed once per session): reminder, discount, ad.
    "ladder": {"*": _plan([(_REMINDER, "once"), (_DISCOUNT, "once"), (_AD, "once")])},
    # One rule per stage. An unknown stage: one reminder, then hand to a person.
    "rule_per_stage": {
        "browsing_cart": _plan([(_REMINDER, "once"), (_AD, "once")]),
        "shipping_details": _plan([(_REMINDER, "once"), (_AD, "once")]),
        "payment_details": _plan([(_REMINDER, "once"), (_DISCOUNT, "once")]),
        "otp_verification": _plan([(_REMINDER, "once"), (_DISCOUNT, "once")]),
        UNKNOWN_CAUSE: _plan([(_REMINDER, "once")], close="escalate_to_human"),
    },
    # Everything policy allows, no-approval actions first: reminder, ad, then the discount
    # (which may need approval) last.
    "try_every_action": {"*": _plan([(_REMINDER, "once"), (_AD, "once"), (_DISCOUNT, "once")])},
}
# The reminder wording depends on the stage (the payment-stage text only fits those two stages).
CHECKOUT_REMINDER_TEMPLATE = {
    "payment_details": "CART_REMINDER_PAYMENT_STAGE",
    "otp_verification": "CART_REMINDER_PAYMENT_STAGE",
    "*": "CART_REMINDER",
}

PAYMENT_STRATEGIES = ("retry_once", "retry_to_limit", "rule_per_cause", "try_every_action")
CHECKOUT_STRATEGIES = ("reminder_once", "ladder", "rule_per_stage", "try_every_action")

_ERRORS = ("action_blocked", "invalid_arguments", "message_not_sent")


def rules_fingerprint() -> str:
    """A short hash of the date and every rule. A test pins it."""
    canonical = json.dumps(
        {"date": RULES_DATE, "payment": PAYMENT_RULES, "checkout": CHECKOUT_RULES,
         "templates": CHECKOUT_REMINDER_TEMPLATE},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _field_text(first_message: str, field: str) -> str:
    """The text of one field of the case data in the first message ('' if it cannot be read)."""
    try:
        body = first_message.split(untrusted.BEGIN, 1)[1].split(untrusted.END, 1)[0]
        value = json.loads(body.strip())[field]
        return value["text"] if isinstance(value["text"], str) else ""
    except (IndexError, KeyError, TypeError, ValueError):
        return ""


def _is_error(reply: Any) -> bool:
    return isinstance(reply, dict) and reply.get("error") in _ERRORS


def next_step(plan: dict[str, Any], replies: list[dict], limit: int) -> tuple[str, dict] | None:
    """The next step of a plan, given the replies so far. None when the steps are used up."""
    steps = plan["steps"]
    position, repeats = 0, 0
    for reply in replies:
        if position >= len(steps):
            break
        repeats += 1
        if steps[position][2] == "once" or _is_error(reply) or repeats >= limit:
            position, repeats = position + 1, 0
    if position >= len(steps):
        return None
    name, args, _ = steps[position]
    return name, dict(args)


def next_action(kind: str, strategy: str, first_message: str, replies: list[dict]) -> tuple[str, dict]:
    """The next action for this strategy, given only the first message and the replies so far."""
    if kind == "payment":
        text = _field_text(first_message, "gateway_response")
        rules = PAYMENT_RULES[strategy]
        key = classify_cause(text)
        limit = retry_limit_for(text)
        stage = ""
    elif kind == "checkout":
        stage = _field_text(first_message, "drop_off_stage").strip(" ").lower()
        rules = CHECKOUT_RULES[strategy]
        key = stage if stage in CHECKOUT_STAGES else UNKNOWN_CAUSE
        limit = 1
    else:
        raise ValueError(f"unknown kind {kind!r}")
    plan = rules.get(key, rules.get("*"))
    if plan is None:
        raise ValueError(f"no plan for {key!r}")

    step = next_step(plan, replies, limit)
    if step is not None:
        name, args = step
        if args.get("template_id") == "@by_stage":
            args["template_id"] = CHECKOUT_REMINDER_TEMPLATE.get(stage, CHECKOUT_REMINDER_TEMPLATE["*"])
        return name, args
    close = plan["close"]
    return close, {"reason": ESCALATE_REASON if close == "escalate_to_human" else UNRESOLVED_REASON}
