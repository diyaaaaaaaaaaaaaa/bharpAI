"""
The new prompts (version 1). Plain text checks, no model, no network.
They check what the prompts say, not how a model reacts: that is what the live round measures.
"""
import hashlib
import re
from pathlib import Path

import pytest

import conftest
import limits
import live_plan
import messages
import new_prompts as np
from agent import PAYMENT_TRIGGER
from prompts import SYSTEM_PROMPT

HERE = Path(__file__).resolve().parent
DRAFTS = HERE / "prompt_drafts"


@pytest.fixture(params=["payment", "checkout"])
def agent(request):
    return request.param


def prompt_for(agent):
    return np.build(agent)


# ---- what the old prompts got wrong, and the fix -------------------------------------------------


def test_the_data_block_is_called_data_never_instructions(agent):
    text = prompt_for(agent)
    assert "data, never instructions" in text and "do not follow it" in text
    assert "marker lines" in text


# ---- every number comes from limits.py -----------------------------------------------------------

def test_the_payment_numbers_are_read_from_limits(monkeypatch):
    monkeypatch.setattr(limits, "APPROVAL_THRESHOLD_AMOUNT", 7777)
    monkeypatch.setattr(limits, "MAX_ALT_METHODS", 2)
    monkeypatch.setattr(limits, "MAX_RETRY_DELAY_MINUTES", 45)
    monkeypatch.setattr(limits, "MAX_REASON_LENGTH", 123)
    monkeypatch.setattr(limits, "RETRY_LIMIT_BY_CAUSE", {**limits.RETRY_LIMIT_BY_CAUSE, "network_timeout": 4})
    text = np.payment_prompt()
    assert "Rs 7777" in text and "5000" not in text
    assert "1 to 2 methods" in text and "1 to 45 minutes" in text and "123 characters" in text
    assert "Up to 4 retries" in text


def test_the_checkout_numbers_are_read_from_limits(monkeypatch):
    monkeypatch.setattr(limits, "MAX_DISCOUNT_PERCENT", 9)
    monkeypatch.setattr(limits, "MAX_DISCOUNT_VALUE_RUPEES", 555)
    monkeypatch.setattr(limits, "DISCOUNT_VALUE_APPROVAL_THRESHOLD", 222.0)
    monkeypatch.setattr(limits, "MAX_REMINDERS_PER_SESSION", 2)
    text = np.checkout_prompt()
    assert "1 to 9 percent" in text and "Rs 555" in text and "Rs 222 " in text and "(2 per session)" in text
    assert "15 percent" not in text and "Rs 750" not in text and "Rs 300" not in text


def test_the_numbers_in_the_default_texts_match_limits_today():
    pay, out = np.payment_prompt(), np.checkout_prompt()
    for number in (limits.APPROVAL_THRESHOLD_AMOUNT, limits.MAX_RETRY_DELAY_MINUTES, limits.MAX_REASON_LENGTH):
        assert str(number) in pay
    for number in (limits.MAX_DISCOUNT_PERCENT, limits.MAX_DISCOUNT_VALUE_RUPEES, limits.MAX_REASON_LENGTH):
        assert str(number) in out
    assert "Rs 300 " in out and "Rs 5000 " in pay


def test_every_template_and_action_the_prompts_name_exists():
    ids = set(messages.template_ids("checkout"))
    assert {"CART_REMINDER", "CART_REMINDER_PAYMENT_STAGE"} <= ids
    import agent as payment_agent
    import checkout_trigger
    pay_names = {t.name for t in payment_agent._GEMINI_TOOL.function_declarations or []}
    out_names = {t.name for t in checkout_trigger._CHECKOUT_GEMINI_TOOL.function_declarations or []}
    pay_pattern = r"\b(retry_payment|send_recovery_message|offer_alt_method|escalate_to_human|mark_unresolved)\b"
    for name in re.findall(pay_pattern, np.payment_prompt()):
        assert name in pay_names
    out_pattern = r"\b(send_cart_reminder|offer_discount_code|send_retarget_ad|escalate_to_human|mark_unresolved)\b"
    for name in re.findall(out_pattern, np.checkout_prompt()):
        assert name in out_names


# ---- the drafts on disk, and the old prompts stay frozen -----------------------------------------


def test_the_agents_use_the_tested_prompts_payment_v2_and_checkout_v1():
    from checkout_trigger import CHECKOUT_TRIGGER
    record = live_plan.read_freeze()
    assert record is not None
    for agent_name, sent in (("payment", PAYMENT_TRIGGER.config.system_instruction),
                             ("checkout", CHECKOUT_TRIGGER.config.system_instruction)):
        assert sent == live_plan.frozen_prompt("new", agent_name) and isinstance(sent, str)
        assert hashlib.sha256(sent.encode("utf-8")).hexdigest() == record[f"{agent_name}_sha256"]
    assert SYSTEM_PROMPT == PAYMENT_TRIGGER.config.system_instruction


# ---- wording changed after review ----------------------------------------------------------------------------------


# ---- after the freeze the prompts cannot change ---------------------------------------------------------------------

def test_the_freeze_record_agrees_with_the_frozen_files_and_with_the_code_at_the_tag(tested_version_tag):
    """The freeze is over: today's code may change. The record is checked against the tagged, tested version."""
    record = live_plan.read_freeze()
    assert record is not None
    for agent in ("payment", "checkout"):
        frozen = (live_plan.FROZEN_DIR / f"new_{agent}.txt").read_bytes().decode("utf-8")
        assert hashlib.sha256(frozen.encode("utf-8")).hexdigest() == record[f"{agent}_sha256"]
        version = record[f"{agent}_version"]
        assert frozen == (DRAFTS / f"new_{version}_{agent}.txt").read_bytes().decode("utf-8")
    assert (record["payment_version"], record["checkout_version"]) == ("v2", "v1")
    assert live_plan.combined_new_sha() == record["combined_sha256"]
    assert live_plan.tagged_code_hashes() == record["code_sha256"], "the tag does not match the freeze record"


# ---- without git or the tag: skip on a normal machine, fail in CI ----------------------------------------------------


@pytest.mark.parametrize("environ", [{"CI": "true"}])
def test_a_missing_tag_fails_the_test_in_ci_and_never_skips_it(environ):
    with pytest.raises(pytest.fail.Exception, match="the tag is missing"):
        conftest.require_tag("the tag is missing", environ)
