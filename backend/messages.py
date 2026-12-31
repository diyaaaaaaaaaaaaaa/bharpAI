"""
Customer messages and discount codes. The model never writes either.

The model picks a template ID and a channel. The server fills in the wording, using only an
approved list of fields (business name, link, amount). A missing or unsafe field raises
MessageNotSent: that is our own data problem, not a bad choice by the model, so it is logged as
`message_not_sent` and is neither a guardrail block nor a contact.

Wording rules for every template: short and polite; no pressure, urgency, blame or promises;
never says why a payment failed; never asks for a card number, OTP, PIN or password; says plainly
when a payment did not go through, and never says whether money was taken.

Amounts are written "Rs. 1,23,456.00": the rupee sign is not in the GSM-7 character set and
would cut an SMS from 160 characters to 70. SMS text is checked for GSM-7 and length (some
characters count as two) after the fields are filled in.

Before any real message is sent: check India's SMS template registration rules, and check the real
payment status right before sending. Discount codes are not delivered yet: the server only creates them.
"""
import re
import secrets
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit

from limits import DISCOUNT_CODE_LENGTH, MAX_DIGIT_RUN, MAX_FIELD_LENGTH, MAX_LINK_LENGTH, SMS_MAX_SEPTETS

# ---- configuration: placeholders. Set the real business name and domain before going live. ------
BUSINESS_NAME = "Example Store"
LINK_BASE = "https://pay.example.com"
ALLOWED_LINK_HOSTS = frozenset({"pay.example.com"})


class MessageNotSent(Exception):
    """A field was missing or unsafe, so no message was sent. Our data problem, not the model's."""


@dataclass(frozen=True)
class Template:
    id: str
    engine: str                       # "payment" or "checkout"
    channels: tuple[str, ...]
    text: str                         # only {amount}, {business} and {link} may appear
    use: str                          # what the model is told this template is for
    stages: frozenset[str] | None = None   # checkout drop-off stages it is allowed for (None = any)


_PAYMENT_CHANNELS = ("sms", "whatsapp", "email")
_CHECKOUT_CHANNELS = ("sms", "whatsapp", "email", "push")
PAYMENT_STAGES = frozenset({"payment_details", "otp_verification"})

TEMPLATES: dict[str, Template] = {
    t.id: t
    for t in (
        Template(
            "PAY_TRY_AGAIN", "payment", _PAYMENT_CHANNELS,
            "Your payment of {amount} to {business} did not go through. You can try again here: {link}",
            "Tell the customer the payment did not go through and invite them to try again.",
        ),
        Template(
            "PAY_TRY_OTHER_METHOD", "payment", _PAYMENT_CHANNELS,
            "Your payment to {business} did not go through. You can use another payment method here: {link}",
            "Tell the customer the payment did not go through and invite them to use another payment method.",
        ),
        Template(
            "CART_REMINDER", "checkout", _CHECKOUT_CHANNELS,
            "You left items in your cart at {business}. You can continue here: {link}",
            "Remind the customer about items left in their cart. Any drop-off stage.",
        ),
        Template(
            "CART_REMINDER_PAYMENT_STAGE", "checkout", _CHECKOUT_CHANNELS,
            "Your order at {business} was not completed. You can continue here: {link}",
            "Remind the customer their order was not completed. Only for customers who left at the "
            "payment or OTP stage; other stages are rejected.",
            stages=PAYMENT_STAGES,
        ),
    )
}


def template_ids(engine: str) -> list[str]:
    return [t.id for t in TEMPLATES.values() if t.engine == engine]


def template_menu(engine: str) -> str:
    """The list of templates, in words, for the tool description the model sees."""
    return " ".join(f"{t.id}: {t.use}" for t in TEMPLATES.values() if t.engine == engine)


# ---- GSM-7 ----------------------------------------------------------------------------------
_GSM7_BASIC = (
    "@\u00a3$\u00a5\u00e8\u00e9\u00f9\u00ec\u00f2\u00c7\n\u00d8\u00f8\r\u00c5\u00e5"
    "\u0394_\u03a6\u0393\u039b\u03a9\u03a0\u03a8\u03a3\u0398\u039e\u00c6\u00e6\u00df\u00c9"
    " !\"#\u00a4%&'()*+,-./0123456789:;<=>?"
    "\u00a1ABCDEFGHIJKLMNOPQRSTUVWXYZ\u00c4\u00d6\u00d1\u00dc\u00a7"
    "\u00bfabcdefghijklmnopqrstuvwxyz\u00e4\u00f6\u00f1\u00fc\u00e0"
)
_GSM7_EXTENSION = "\f^{}\\[~]|\u20ac"      # each of these takes two septets


def gsm7_length(text: str) -> int | None:
    """Length in GSM-7 septets, or None if the text needs another encoding (UCS-2)."""
    total = 0
    for char in text:
        if char in _GSM7_BASIC:
            total += 1
        elif char in _GSM7_EXTENSION:
            total += 2
        else:
            return None
    return total


# ---- fields -----------------------------------------------------------------------------------
def _unsafe_characters(text: str) -> bool:
    return any(unicodedata.category(c).startswith("C") for c in text)


def _check_business(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MessageNotSent("business name is missing")
    if len(value) > MAX_FIELD_LENGTH:
        raise MessageNotSent("business name is too long")
    if _unsafe_characters(value) or re.search(r"[<>{}]", value):
        raise MessageNotSent("business name contains characters that are not allowed")
    if re.search(r"://|www\.", value, re.IGNORECASE):
        raise MessageNotSent("business name contains a web address")
    if re.search(rf"\d{{{MAX_DIGIT_RUN + 1},}}", value):
        raise MessageNotSent("business name contains a long run of digits")
    return value


def format_rupees(amount: Any) -> str:
    """'Rs. 1,23,456.00' (Indian digit grouping). Refuses anything that is not a clean positive amount."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float, Decimal)):
        raise MessageNotSent("amount is missing")
    try:
        value = Decimal(repr(amount)) if isinstance(amount, float) else Decimal(amount)
    except InvalidOperation:
        raise MessageNotSent("amount is not a number") from None
    if not value.is_finite() or value <= 0:
        raise MessageNotSent("amount is not a positive number")
    if value != value.quantize(Decimal("0.01")):
        raise MessageNotSent("amount has more than two decimal places")
    whole, _, fraction = f"{value.quantize(Decimal('0.01')):f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    grouped = ",".join([*groups, tail]) if groups else tail
    return f"Rs. {grouped}.{fraction}"


_LINK_PATTERN = re.compile(r"^https://[a-z0-9.-]+(/[A-Za-z0-9._~/-]*)?$")


def _check_link(value: Any, hosts: Collection[str]) -> str:
    if not isinstance(value, str) or not value:
        raise MessageNotSent("link is missing")
    if len(value) > MAX_LINK_LENGTH:
        raise MessageNotSent("link is too long")
    if not _LINK_PATTERN.fullmatch(value):
        raise MessageNotSent("link must be a plain https address")
    parts = urlsplit(value)
    if parts.netloc != parts.hostname or parts.hostname not in hosts:
        raise MessageNotSent("link host is not on the allowed list")
    return value


# ---- rendering --------------------------------------------------------------------------------
def render(template_id: str, channel: str, *, business: Any, link: Any, amount: Any = None) -> str:
    """Fill in a template. Raises MessageNotSent if anything is missing or unsafe."""
    template = TEMPLATES.get(template_id)
    if template is None:
        raise MessageNotSent("unknown template")
    return fill(template, channel, business=business, link=link, amount=amount, link_hosts=ALLOWED_LINK_HOSTS)


def fill(template: Template, channel: str, *, business: Any, link: Any, amount: Any = None,
         link_hosts: Collection[str]) -> str:
    if channel not in template.channels:
        raise MessageNotSent("that template is not available on this channel")
    fields = {"business": _check_business(business), "link": _check_link(link, link_hosts)}
    if "{amount}" in template.text:
        fields["amount"] = format_rupees(amount)
    # One pass, so a field can never be read as another placeholder.
    text = re.sub(r"\{(\w+)\}", lambda m: fields[m.group(1)], template.text)
    if channel == "sms":
        septets = gsm7_length(text)
        if septets is None:
            raise MessageNotSent("the text needs a character set SMS cannot send")
        if septets > SMS_MAX_SEPTETS:
            raise MessageNotSent(f"the text is longer than {SMS_MAX_SEPTETS} SMS characters")
    return text


# ---- discount codes -----------------------------------------------------------------------------
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"      # no 0/O or 1/I look-alikes


def new_discount_code() -> str:
    """A random, hard-to-guess code. Uses `secrets`, so it cannot be predicted or seeded."""
    return "BH-" + "".join(secrets.choice(_CODE_ALPHABET) for _ in range(DISCOUNT_CODE_LENGTH))


# ---- IDs that go into links ------------------------------------------------------------------
_PLAIN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _safe_id(value: Any) -> str:
    """An ID may go into a customer link only if it is plain letters, digits, - and _. IDs come from outside."""
    if not isinstance(value, str) or not _PLAIN_ID.fullmatch(value):
        raise MessageNotSent("the case ID is not plain enough to put in a link")
    return value


# ---- turning a validated action into what the executor receives ----------------------------------
def prepare_payment_action(case: Any, name: str, args: dict) -> dict:
    if name == "send_recovery_message":
        text = render(
            args["template_id"], args["channel"],
            business=BUSINESS_NAME, link=f"{LINK_BASE}/pay/{_safe_id(case.transaction.transaction_id)}",
            amount=case.transaction.amount,
        )
        return {**args, "message": text}
    return args


def prepare_checkout_action(case: Any, name: str, args: dict) -> dict:
    if name == "send_cart_reminder":
        text = render(
            args["template_id"], args["channel"],
            business=BUSINESS_NAME, link=f"{LINK_BASE}/cart/{_safe_id(case.session.session_id)}",
        )
        return {**args, "message": text}
    if name == "offer_discount_code":
        return {**args, "code": new_discount_code()}
    return args


# ---- masking ---------------------------------------------------------------------------------
_MASKED = "********"


def mask_code(code: Any) -> str:
    """'BH-ABCDEFGH23' -> 'BH-********23'. The API has no login yet, so the real code is never saved or logged."""
    if isinstance(code, str) and code.startswith("BH-") and len(code) == 3 + DISCOUNT_CODE_LENGTH:
        return "BH-" + _MASKED + code[-2:]
    return _MASKED


def mask_codes(value: Any) -> Any:
    """A copy of `value` with every "code" field (at any depth) masked."""
    if isinstance(value, dict):
        return {k: mask_code(v) if k == "code" else mask_codes(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [mask_codes(v) for v in value]
    return value
