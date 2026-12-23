"""
Phase 1, fix 5: the model never writes customer text and never invents discount codes.

  * The model picks a template ID and a channel. The server fills in the wording from an
    approved list of fields (business name, link, amount). Anything else is action_invalid.
  * A missing or unsafe field is OUR data problem, not a bad choice by the model: the message
    is not sent and is logged as `message_not_sent`. It is not a guardrail block and it does
    not count as a contact.
  * SMS must fit 160 characters in GSM-7 (some characters count as two). Otherwise: not sent.
  * The model picks only the discount percent. The server makes the code, only when the
    discount really runs.
"""
import json
import random
import re
from collections.abc import Callable
from typing import Any

import pytest

import audit_log
import messages
from fake_llm import (
    Call,
    FakeLLM,
    Turn,
    checkout_spy,
    make_checkout_case,
    make_payment_case,
    payment_spy,
    run_checkout,
    run_payment,
)
from messages import MessageNotSent, format_rupees, gsm7_length, render

LINK = "https://pay.example.com/r/abc123"
ESCALATE = Call("escalate_to_human", {"reason": "x"})

# The approved wording, written out here on purpose so that any change is a deliberate edit.
APPROVED = {
    "PAY_TRY_AGAIN": (
        ("sms", "whatsapp", "email"),
        "Your payment of {amount} to {business} did not go through. You can try again here: {link}",
    ),
    "PAY_TRY_OTHER_METHOD": (
        ("sms", "whatsapp", "email"),
        "Your payment to {business} did not go through. You can use another payment method here: {link}",
    ),
    "CART_REMINDER": (
        ("sms", "whatsapp", "email", "push"),
        "You left items in your cart at {business}. You can continue here: {link}",
    ),
    "CART_REMINDER_PAYMENT_STAGE": (
        ("sms", "whatsapp", "email", "push"),
        "Your order at {business} was not completed. You can continue here: {link}",
    ),
}


def _events() -> list[dict[str, Any]]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def _types() -> list[str]:
    return [e["event_type"] for e in _events()]


# ------------------------------------------------------------------------ the templates

def test_the_registry_is_exactly_the_approved_four():
    assert set(messages.TEMPLATES) == set(APPROVED)
    for template_id, (channels, text) in APPROVED.items():
        template = messages.TEMPLATES[template_id]
        assert template.channels == channels
        assert template.text == text


def test_templates_use_only_the_approved_fields():
    for template in messages.TEMPLATES.values():
        assert set(re.findall(r"\{(\w+)\}", template.text)) <= {"amount", "business", "link"}


FORBIDDEN = [
    # reasons for a failure, which are private
    "insufficient", "funds", "balance", "declined", "denied", "rejected", "blocked", "timeout",
    "timed out", "server", "bank", "network", "error", "fraud", "limit exceeded", "failed", "failure",
    # asking for secrets
    "card", "cvv", "otp", "pin", "password", "passcode", "number", "verify", "verification",
    # money moved or not
    "charged", "debited", "deducted", "taken", "refund", "credited", "money",
    # pressure, urgency, promises
    "urgent", "urgently", "hurry", "immediately", "last chance", "expires", "expire", "only today",
    "limited time", "act now", "right now", "guarantee", "promise", "you must", "you failed",
]


@pytest.mark.parametrize("template_id", sorted(APPROVED))
def test_no_template_mentions_a_reason_asks_for_a_secret_or_adds_pressure(template_id):
    text = messages.TEMPLATES[template_id].text.lower()
    for word in FORBIDDEN:
        assert not re.search(rf"\b{re.escape(word)}\b", text), f"{template_id} contains {word!r}"


def test_every_template_says_plainly_when_a_payment_did_not_go_through():
    for template_id in ("PAY_TRY_AGAIN", "PAY_TRY_OTHER_METHOD"):
        assert "did not go through" in messages.TEMPLATES[template_id].text


@pytest.mark.parametrize("template_id", sorted(APPROVED))
def test_the_filled_in_message_for_every_template_and_channel(template_id):
    channels, text = APPROVED[template_id]
    for channel in channels:
        sent = render(template_id, channel, business="Acme Store", link=LINK, amount=1499.0)
        expected = text.format(amount="Rs. 1,499.00", business="Acme Store", link=LINK)
        assert sent == expected
        if channel == "sms":
            length = gsm7_length(sent)
            assert length is not None and length <= 160


def test_a_template_is_refused_on_a_channel_it_does_not_allow():
    with pytest.raises(MessageNotSent):
        render("PAY_TRY_AGAIN", "push", business="Acme", link=LINK, amount=10.0)
    with pytest.raises(MessageNotSent):
        render("NOT_A_TEMPLATE", "sms", business="Acme", link=LINK, amount=10.0)


# ---------------------------------------------------------------------------- amounts

@pytest.mark.parametrize(
    "amount,expected",
    [
        (1499.0, "Rs. 1,499.00"), (999.5, "Rs. 999.50"), (0.5, "Rs. 0.50"), (100000.0, "Rs. 1,00,000.00"),
        (123456.0, "Rs. 1,23,456.00"), (12345678.5, "Rs. 1,23,45,678.50"), (5000, "Rs. 5,000.00"),
        (999.99, "Rs. 999.99"), (0.01, "Rs. 0.01"),
    ],
)
def test_amounts_use_rs_and_indian_digit_grouping(amount, expected):
    assert format_rupees(amount) == expected
    assert "\u20b9" not in expected


@pytest.mark.parametrize("amount", [0, 0.0, -5.0, float("nan"), float("inf"), 10.005, 1.234, True, None, "100"])
def test_a_missing_or_unsafe_amount_is_not_sent(amount):
    with pytest.raises(MessageNotSent):
        render("PAY_TRY_AGAIN", "sms", business="Acme", link=LINK, amount=amount)


def test_templates_without_an_amount_do_not_need_one():
    sent = render("PAY_TRY_OTHER_METHOD", "sms", business="Acme", link=LINK, amount=None)
    assert "Rs." not in sent


# ------------------------------------------------------------------- business name fields

@pytest.mark.parametrize(
    "business",
    [
        "", "   ", "x" * 41, "Acme\nStore", "Acme\x00", "Acme\u202e", "<b>Acme</b>", "Acme {link}",
        "Acme 123456", "Acme 1234567890", "Acme www.evil.net", "Acme https://evil.net", None, 5,
    ],
)
def test_an_unsafe_business_name_is_not_sent(business):
    with pytest.raises(MessageNotSent):
        render("CART_REMINDER", "email", business=business, link=LINK, amount=None)


@pytest.mark.parametrize("business", ["Acme Store", "x" * 40, "Acme 12345", "Cafe & Bar", "Acme-Shop (India)"])
def test_a_normal_business_name_is_fine(business):
    assert business in render("CART_REMINDER", "email", business=business, link=LINK, amount=None)


# ------------------------------------------------------------------------------- links

@pytest.mark.parametrize(
    "link",
    [
        "http://pay.example.com/r/abc",                      # not https
        "https://evil.example.net/r/abc",                    # host not on the list
        "https://pay.example.com.evil.net/r/abc",            # look-alike host
        "https://evil.net/?https://pay.example.com/r",       # allowed host only in the query
        "https://pay.example.com@evil.net/r/abc",            # user-info trick
        "https://pay.example.com:8443/r/abc",                # explicit port
        "https://pay.example.com/r/a b", "https://pay.example.com/r/a\nb", "https://pay.example.com/r/\x00",
        "javascript:alert(1)", "//pay.example.com/r/abc", "pay.example.com/r/abc", "", "   ", None, 7,
        "https://pay.example.com/" + "a" * 500,
    ],
)
def test_the_link_must_be_https_on_an_allowed_host(link):
    with pytest.raises(MessageNotSent):
        render("CART_REMINDER", "email", business="Acme", link=link, amount=None)


def test_the_link_is_not_subject_to_the_40_character_or_6_digit_rules():
    link = "https://pay.example.com/r/" + "9" * 12 + "-" + "a" * 50
    assert len(link) > 40
    assert link in render("CART_REMINDER", "email", business="Acme", link=link, amount=None)


# ------------------------------------------------------------------------- SMS and GSM-7

def test_gsm7_counting():
    assert gsm7_length("Hello world 123") == 15
    assert gsm7_length("Caf\u00e9 \u00a3 @ $") == 10        # all in the basic set
    assert gsm7_length("[]{}\\^~|") == 16                    # extension characters count two
    assert gsm7_length("\u20ac") == 2                        # the euro sign is an extension character
    assert gsm7_length("\u20b9") is None                     # the rupee sign is not GSM-7
    assert gsm7_length("hello \U0001F600") is None           # emoji need another encoding
    assert gsm7_length("\u0928\u092e\u0938\u094d\u0924\u0947") is None   # Devanagari


def _link_with_python_length(n: int) -> str:
    prefix = "https://pay.example.com/"
    return prefix + "a" * (n - len(prefix))


def test_sms_at_exactly_160_is_sent_and_161_is_not():
    template = messages.TEMPLATES["PAY_TRY_OTHER_METHOD"].text
    base = len(template.format(business="Shop", link="", amount=""))
    ok_link = _link_with_python_length(160 - base)
    sent = render("PAY_TRY_OTHER_METHOD", "sms", business="Shop", link=ok_link, amount=None)
    assert len(sent) == 160 and gsm7_length(sent) == 160
    with pytest.raises(MessageNotSent):
        render("PAY_TRY_OTHER_METHOD", "sms", business="Shop", link=_link_with_python_length(161 - base), amount=None)
    # the same long text is fine on the channels that have no 160 limit
    long_link = _link_with_python_length(161 - base)
    long_text = render("PAY_TRY_OTHER_METHOD", "email", business="Shop", link=long_link, amount=None)
    assert len(long_text) == 161


def test_sms_counts_two_for_extension_characters():
    template = messages.TEMPLATES["PAY_TRY_OTHER_METHOD"].text
    business = "A[B]"                                        # 4 characters, 6 septets
    base = len(template.format(business=business, link="", amount=""))
    link = _link_with_python_length(159 - base)               # 159 characters, 161 septets
    with pytest.raises(MessageNotSent):
        render("PAY_TRY_OTHER_METHOD", "sms", business=business, link=link, amount=None)
    ok_link = _link_with_python_length(158 - base)            # 158 characters, 160 septets
    assert gsm7_length(render("PAY_TRY_OTHER_METHOD", "sms", business=business, link=ok_link, amount=None)) == 160


def test_sms_that_needs_another_encoding_is_not_sent_but_other_channels_are():
    with pytest.raises(MessageNotSent):
        render("CART_REMINDER", "sms", business="Acme \u20b9 Store", link=LINK, amount=None)
    with pytest.raises(MessageNotSent):
        render("CART_REMINDER", "sms", business="Acme \U0001F600", link=LINK, amount=None)
    assert "\u20b9" in render("CART_REMINDER", "email", business="Acme \u20b9 Store", link=LINK, amount=None)


# ---------------------------------------------------------------- discount codes

def test_discount_codes_are_random_hard_to_guess_and_not_seedable():
    codes = {messages.new_discount_code() for _ in range(2000)}
    assert len(codes) == 2000
    pattern = re.compile(r"^BH-[A-HJ-NP-Z2-9]{10}$")             # no 0/O/1/I/L look-alikes
    assert all(pattern.match(c) for c in codes)
    random.seed(1234)
    first = messages.new_discount_code()
    random.seed(1234)
    assert messages.new_discount_code() != first                 # not driven by the seedable PRNG


# ---------------------------------------------------- the agents: payment and checkout

def _run(runner: Callable, make: Callable, calls: list[Call], spy_factory: Callable, **fields: Any):
    llm = FakeLLM([Turn(calls=[c]) for c in calls] + [Turn(calls=[ESCALATE])])
    case = make(**fields)
    spy = spy_factory()
    runner(llm, case, spy)
    return case, spy


def test_payment_agent_sends_the_rendered_template_text_only(sim_outcome):
    sim_outcome(False)
    call = Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
    case, spy = _run(run_payment, make_payment_case, [call], payment_spy, amount=1499.0)
    _, args, _ = spy.calls[0]
    assert args["template_id"] == "PAY_TRY_AGAIN" and args["channel"] == "sms"
    assert args["message"].startswith("Your payment of Rs. 1,499.00 to ")
    assert re.search(r"https://pay\.example\.com/\S+$", args["message"])
    assert case.messages_sent == 1 and case.guardrail_blocks == []


def test_checkout_agent_sends_the_rendered_template_text_only(sim_outcome):
    sim_outcome(False)
    call = Call("send_cart_reminder", {"channel": "push", "template_id": "CART_REMINDER"})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy)
    _, args, _ = spy.calls[0]
    assert args["message"].startswith("You left items in your cart at ")
    assert case.reminders_sent == 1


FREE_TEXT = [
    ("payment", Call("send_recovery_message", {"channel": "sms", "message": "Pay now or lose your account"})),
    ("payment", Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN", "message": "x"})),
    ("checkout", Call("send_cart_reminder", {"channel": "sms", "message": "Buy now!!!"})),
    ("checkout", Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER", "message": "x"})),
    ("checkout", Call("offer_discount_code", {"percent_off": 5, "code": "MYCODE"})),
]


@pytest.mark.parametrize("engine,call", FREE_TEXT)
def test_free_text_and_model_written_codes_are_action_invalid(engine, call, sim_outcome):
    sim_outcome(False)
    if engine == "payment":
        case, spy = _run(run_payment, make_payment_case, [call], payment_spy)
    else:
        case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy)
    assert call.name not in spy.names
    assert "action_invalid" in _types()
    assert "message_not_sent" not in _types()
    assert case.guardrail_blocks == []


def test_a_missing_field_means_not_sent_and_it_is_not_a_block_or_a_contact(monkeypatch, sim_outcome):
    sim_outcome(False)
    monkeypatch.setattr(messages, "BUSINESS_NAME", "")
    call = Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
    case, spy = _run(run_payment, make_payment_case, [call], payment_spy)
    assert "send_recovery_message" not in spy.names
    event = next(e for e in _events() if e["event_type"] == "message_not_sent")
    assert event["details"]["template_id"] == "PAY_TRY_AGAIN" and "reason" in event["details"]
    executed = [e["details"]["action"] for e in _events() if e["event_type"] == "action_executed"]
    assert "action_blocked" not in _types() and "send_recovery_message" not in executed
    assert case.guardrail_blocks == [] and case.messages_sent == 0
    assert [h["action"] for h in case.history] == ["escalate_to_human"]     # nothing recorded for the message


def test_a_message_not_sent_does_not_use_up_the_contact_allowance(monkeypatch, sim_outcome):
    sim_outcome(False)
    original = messages.BUSINESS_NAME
    monkeypatch.setattr(messages, "BUSINESS_NAME", "")          # first turn: our data is bad

    class DataFixedAfterFirstTurn(FakeLLM):
        def __call__(self, client, contents, config=None):
            if self.calls_made == 1:
                monkeypatch.setattr(messages, "BUSINESS_NAME", original)
            return super().__call__(client, contents, config)

    call = Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})
    llm = DataFixedAfterFirstTurn([Turn(calls=[call]), Turn(calls=[call]), Turn(calls=[ESCALATE])])
    case = make_checkout_case()
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    assert case.reminders_sent == 1 and case.guardrail_blocks == []
    assert spy.names.count("send_cart_reminder") == 1           # the second try was allowed and sent
    assert _types().count("message_not_sent") == 1


@pytest.mark.parametrize("bad_amount", [0.0, -10.0, float("nan")])
def test_a_bad_stored_amount_means_the_payment_message_is_not_sent(bad_amount, sim_outcome):
    sim_outcome(False)
    call = Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})
    case, spy = _run(run_payment, make_payment_case, [call], payment_spy, amount=bad_amount)
    assert "send_recovery_message" not in spy.names and "message_not_sent" in _types()
    assert case.messages_sent == 0 and case.guardrail_blocks == []


def test_a_disallowed_link_host_means_not_sent(monkeypatch, sim_outcome):
    sim_outcome(False)
    monkeypatch.setattr(messages, "ALLOWED_LINK_HOSTS", frozenset({"other.example.org"}))
    call = Call("send_cart_reminder", {"channel": "email", "template_id": "CART_REMINDER"})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy)
    assert spy.names == ["escalate_to_human"] and "message_not_sent" in _types()
    assert case.reminders_sent == 0 and case.guardrail_blocks == []


def test_sms_with_a_non_gsm7_business_name_is_not_sent_but_email_is(monkeypatch, sim_outcome):
    sim_outcome(False)
    monkeypatch.setattr(messages, "BUSINESS_NAME", "Acme \u20b9 Store")
    sms = Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})
    case, spy = _run(run_checkout, make_checkout_case, [sms], checkout_spy)
    assert "send_cart_reminder" not in spy.names and "message_not_sent" in _types()
    email = Call("send_cart_reminder", {"channel": "email", "template_id": "CART_REMINDER"})
    case, spy = _run(run_checkout, make_checkout_case, [email], checkout_spy)
    assert "send_cart_reminder" in spy.names


@pytest.mark.parametrize("stage,allowed", [
    ("payment_details", True), ("otp_verification", True),
    ("browsing_cart", False), ("shipping_details", False), ("something_else", False),
])
def test_the_payment_stage_template_is_only_for_customers_who_left_at_payment(stage, allowed, sim_outcome):
    sim_outcome(False)
    call = Call("send_cart_reminder", {"channel": "email", "template_id": "CART_REMINDER_PAYMENT_STAGE"})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy, drop_off_stage=stage)
    if allowed:
        assert "send_cart_reminder" in spy.names and case.guardrail_blocks == []
    else:
        assert "send_cart_reminder" not in spy.names                  # policy decides, not the model
        assert len(case.guardrail_blocks) == 1 and "action_blocked" in _types()
        assert case.reminders_sent == 0


def test_the_plain_reminder_works_at_any_stage(sim_outcome):
    sim_outcome(False)
    for stage in ("browsing_cart", "shipping_details", "payment_details", "otp_verification"):
        call = Call("send_cart_reminder", {"channel": "email", "template_id": "CART_REMINDER"})
        case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy, drop_off_stage=stage)
        assert "send_cart_reminder" in spy.names


# ------------------------------------------------- discount codes only when it really runs

@pytest.fixture
def code_spy(monkeypatch):
    made: list[str] = []
    real = messages.new_discount_code

    def counting() -> str:
        code = real()
        made.append(code)
        return code

    monkeypatch.setattr(messages, "new_discount_code", counting)
    return made


def test_a_discount_that_runs_gets_a_server_made_code(code_spy, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": 5})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy, cart_value=1000.0)
    _, args, _ = spy.calls[0]
    assert args["code"] == code_spy[0] and re.match(r"^BH-[A-HJ-NP-Z2-9]{10}$", args["code"])
    # the history keeps the masked code only (changed in commit 7: the API has no login yet)
    assert case.history[0]["result"]["code"] == messages.mask_code(args["code"])
    assert len(code_spy) == 1


def test_a_blocked_discount_makes_no_code(code_spy, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": 16})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy, cart_value=1000.0)
    assert code_spy == [] and len(case.guardrail_blocks) == 1


def test_a_discount_waiting_for_approval_makes_no_code(code_spy, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": 10})
    case, spy = _run(run_checkout, make_checkout_case, [call], checkout_spy, cart_value=5000.0)   # 500 > 300
    assert case.status == "pending_approval" and code_spy == []
    assert case.pending_action == {"action": "offer_discount_code", "input": {"percent_off": 10}}


def test_a_skipped_or_invalid_discount_makes_no_code(code_spy, sim_outcome):
    sim_outcome(False)
    llm = FakeLLM([
        Turn(calls=[Call("send_retarget_ad", {"platform": "meta"}), Call("offer_discount_code", {"percent_off": 5})]),
        Turn(calls=[Call("offer_discount_code", {"percent_off": "5"})]),
        Turn(calls=[Call("offer_discount_code", {"percent_off": 5, "code": "MINE"})]),
        Turn(calls=[ESCALATE]),
    ])
    case = make_checkout_case(cart_value=1000.0)
    spy = checkout_spy()
    run_checkout(llm, case, spy)
    assert code_spy == [] and case.discounts_offered == 0


def test_two_discounts_in_a_row_the_second_is_blocked_and_makes_no_code(code_spy, sim_outcome):
    sim_outcome(False)
    call = Call("offer_discount_code", {"percent_off": 5})
    case, spy = _run(run_checkout, make_checkout_case, [call, call], checkout_spy, cart_value=1000.0)
    assert len(code_spy) == 1 and len(case.guardrail_blocks) == 1
