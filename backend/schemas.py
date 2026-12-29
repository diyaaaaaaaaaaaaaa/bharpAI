"""
Validation of everything the model proposes.

The model only ever PROPOSES an action. Before policy, approval or the executor see it,
the name and arguments are checked here with Pydantic. Rules:

- Unknown action names, missing or extra arguments, and wrong types are rejected.
- A whole number may arrive as 10.0 (the SDK passes JSON numbers through, so 10 is an
  int and 10.0 is a float). 10.0 is accepted and becomes the int 10. 10.5, "10" and
  true/false are rejected. NaN and infinity are rejected.
- Values are never silently corrected: a value is either valid exactly as sent, or the
  whole call is rejected. (The only change is 10.0 -> 10, which is the same number.)
- This file checks SHAPE and sanity only (types, allowed names, "greater than zero",
  text length). Business limits such as the maximum discount live in limits.py.

Everything downstream (policy, approval, pending_action, the executor, the logs) must use
the validated arguments returned here, never the raw ones from the model.
"""
import json
import math
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from limits import MAX_ERROR_LENGTH as MAX_ERROR
from limits import MAX_REASON_LENGTH as MAX_REASON
from messages import TEMPLATES

PaymentMethod = Literal["upi", "card", "netbanking", "wallet", "emi"]
PaymentChannel = Literal["sms", "whatsapp", "email"]
CheckoutChannel = Literal["sms", "whatsapp", "email", "push"]
AdPlatform = Literal["meta", "google", "criteo"]

# The same values as plain tuples, so tools.py can list them for Gemini from one source.
PAYMENT_METHODS: tuple[str, ...] = get_args(PaymentMethod)

# The only causes a model may name. Anything else is not an answer (see NameCause and cause_label).
CauseLabel = Literal[
    "network_timeout", "bank_server_error", "insufficient_funds", "card_declined", "other", "unclear"
]
CAUSE_LABELS: tuple[str, ...] = get_args(CauseLabel)

_CAUSE_START = re.compile(r"^Cause:\s*([A-Za-z_]+)", re.IGNORECASE)
_ANY_LABEL = re.compile(r"\b(?:" + "|".join(CAUSE_LABELS) + r")\b", re.IGNORECASE)


def cause_label(text: object) -> str | None:
    """The label from a valid first line "Cause: <one of the six labels>", else None.

    Only the first non-empty line counts. The label must be exactly one of the six, and no second label may follow it on
    the same line (that would not be one cause). Case is ignored. Nothing is guessed from later lines."""
    if not isinstance(text, str) or not text.strip():
        return None
    first = text.lstrip().split("\n", 1)[0]
    found = _CAUSE_START.match(first)
    if not found or found.group(1).lower() not in CAUSE_LABELS:
        return None
    if _ANY_LABEL.search(first[found.end():]):
        return None
    return found.group(1).lower()


class InvalidArguments(ValueError):
    """The model's action name or arguments failed validation. str(error) is a short reason."""


def _whole_number(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("must be a whole number, not true/false")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("must be a finite whole number")
        if value.is_integer():
            return int(value)
    raise ValueError("must be a whole number")


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


WholeNumber = Annotated[int, BeforeValidator(_whole_number), Field(gt=0)]


Reason = Annotated[str, Field(min_length=1, max_length=MAX_REASON), AfterValidator(_not_blank)]

# The model picks one of these by ID. The wording lives in messages.py, and the drift test
# (test_tool_schemas.py) checks these lists against the registry.
PaymentTemplateId = Literal["PAY_TRY_AGAIN", "PAY_TRY_OTHER_METHOD"]
CheckoutTemplateId = Literal["CART_REMINDER", "CART_REMINDER_PAYMENT_STAGE"]


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Reason(_Arguments):
    reason: Reason


# ---- payment engine --------------------------------------------------------

class RetryPayment(_Arguments):
    delay_minutes: WholeNumber


def _template_allows_channel(template_id: str, channel: str) -> None:
    if channel not in TEMPLATES[template_id].channels:
        raise ValueError("that template is not available on this channel")


class SendRecoveryMessage(_Arguments):
    channel: PaymentChannel
    template_id: PaymentTemplateId

    @model_validator(mode="after")
    def _channel_fits_template(self) -> "SendRecoveryMessage":
        _template_allows_channel(self.template_id, self.channel)
        return self


class OfferAltMethod(_Arguments):
    methods: Annotated[list[PaymentMethod], Field(min_length=1)]

    @field_validator("methods")
    @classmethod
    def _no_duplicates(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("must not list the same method twice")
        return value


# ---- checkout engine -------------------------------------------------------

class SendCartReminder(_Arguments):
    channel: CheckoutChannel
    template_id: CheckoutTemplateId

    @model_validator(mode="after")
    def _channel_fits_template(self) -> "SendCartReminder":
        _template_allows_channel(self.template_id, self.channel)
        return self


class OfferDiscountCode(_Arguments):
    percent_off: WholeNumber


class SendRetargetAd(_Arguments):
    platform: AdPlatform


class EscalateToHuman(_Reason):
    pass


class MarkUnresolved(_Reason):
    pass


PAYMENT_ACTIONS: dict[str, type[_Arguments]] = {
    "retry_payment": RetryPayment,
    "send_recovery_message": SendRecoveryMessage,
    "offer_alt_method": OfferAltMethod,
    "escalate_to_human": EscalateToHuman,
    "mark_unresolved": MarkUnresolved,
}

class NameCause(_Arguments):
    cause: CauseLabel


# Not an action: the one function of the rules-first agent's version B. It names a cause and does nothing else.
CAUSE_FUNCTION: dict[str, type[_Arguments]] = {"name_cause": NameCause}

CHECKOUT_ACTIONS: dict[str, type[_Arguments]] = {
    "send_cart_reminder": SendCartReminder,
    "offer_discount_code": OfferDiscountCode,
    "send_retarget_ad": SendRetargetAd,
    "escalate_to_human": EscalateToHuman,
    "mark_unresolved": MarkUnresolved,
}


def _short(text: str) -> str:
    return text if len(text) <= MAX_ERROR else text[: MAX_ERROR - 3] + "..."


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors()[:3]:
        where = ".".join(str(p) for p in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg'].removeprefix('Value error, ')}")
    return "; ".join(parts)


def validate_action(registry: Mapping[str, type[_Arguments]], name: Any, args: Any) -> dict[str, Any]:
    """
    Returns the validated arguments as a new plain dict (the input is never changed).
    Raises InvalidArguments with a short reason that is safe to send back to the model.
    The reason never repeats what the model sent, only what is wrong with it.
    """
    if not isinstance(name, str) or name not in registry:
        raise InvalidArguments(_short(f"Unknown action. Allowed actions: {', '.join(registry)}."))
    if not isinstance(args, Mapping):
        raise InvalidArguments(_short(f"Invalid arguments for {name}: arguments must be an object."))
    try:
        return registry[name].model_validate(dict(args)).model_dump()
    except ValidationError as error:
        raise InvalidArguments(_short(f"Invalid arguments for {name}. {_describe(error)}")) from None


def describe_raw(args: Any) -> str:
    """A short, log-safe rendering of what the model sent (for the audit log only)."""
    try:
        text = json.dumps(args, default=repr)
    except (TypeError, ValueError):
        text = repr(args)
    return text if len(text) <= 500 else text[:500] + "..."
