"""
The tool definitions sent to Gemini (tools.py, checkout_trigger.py) and the argument
schemas that validate what comes back (schemas.py) must describe the same thing.
These tests fail if either side changes without the other.
"""
import pytest

import limits
import messages
from checkout_trigger import CHECKOUT_TOOLS
from schemas import CHECKOUT_ACTIONS, PAYMENT_ACTIONS
from tools import TOOLS

SETS = [
    pytest.param(TOOLS, PAYMENT_ACTIONS, id="payment"),
    pytest.param(CHECKOUT_TOOLS, CHECKOUT_ACTIONS, id="checkout"),
]


@pytest.mark.parametrize("tools,registry", SETS)
def test_same_arguments_required_and_types(tools, registry):
    for tool in tools:
        declared = tool["parameters"]
        derived = registry[tool["name"]].model_json_schema()
        name = tool["name"]
        assert set(declared["properties"]) == set(derived["properties"]), f"{name}: argument names differ"
        assert set(declared.get("required", [])) == set(derived.get("required", [])), f"{name}: required differs"
        for arg, spec in declared["properties"].items():
            assert spec["type"] == derived["properties"][arg]["type"], f"{name}.{arg}: type differs"


@pytest.mark.parametrize("tools,registry", SETS)
def test_same_allowed_values(tools, registry):
    for tool in tools:
        declared = tool["parameters"]["properties"]
        derived = registry[tool["name"]].model_json_schema()["properties"]
        for arg, spec in derived.items():
            wanted = spec.get("enum") or spec.get("items", {}).get("enum")
            if wanted is None:
                continue
            got = declared[arg].get("enum") or declared[arg].get("items", {}).get("enum")
            assert got is not None, (
                f"{tool['name']}.{arg}: schema restricts values but the tool definition does not say so"
            )
            assert set(got) == set(wanted), f"{tool['name']}.{arg}: allowed values differ"
        for arg, spec in declared.items():
            sent = spec.get("enum") or spec.get("items", {}).get("enum")
            if sent is not None:
                got = derived[arg].get("enum") or derived[arg].get("items", {}).get("enum")
                assert got is not None, (
                    f"{tool['name']}.{arg}: tool definition lists values the schema does not enforce"
                )


# ---- the limits from limits.py are told to Gemini, and must match --------------------------

def _tool(tools, name):
    return next(t for t in tools if t["name"] == name)


# (tools, action, argument) -> the keywords Gemini is told, taken from limits.py
EXPECTED_BOUNDS = {
    (id(TOOLS), "retry_payment", "delay_minutes"): {
        "minimum": limits.MIN_RETRY_DELAY_MINUTES,
        "maximum": limits.MAX_RETRY_DELAY_MINUTES,
    },
    (id(TOOLS), "offer_alt_method", "methods"): {
        "minItems": limits.MIN_ALT_METHODS,
        "maxItems": limits.MAX_ALT_METHODS,
    },
    (id(CHECKOUT_TOOLS), "offer_discount_code", "percent_off"): {
        "minimum": limits.MIN_DISCOUNT_PERCENT,
        "maximum": limits.MAX_DISCOUNT_PERCENT,
    },
}


def test_numeric_bounds_in_tool_definitions_match_limits_py():
    for (tools_id, action, arg), expected in EXPECTED_BOUNDS.items():
        tools = TOOLS if tools_id == id(TOOLS) else CHECKOUT_TOOLS
        spec = _tool(tools, action)["parameters"]["properties"][arg]
        for keyword, value in expected.items():
            told = spec.get(keyword)
            assert told == value, f"{action}.{arg}: {keyword} should be {value}, tool says {told}"


# ---- the model picks a template and a channel, never text ----------------------------------

def _all_property_names(tools):
    return {(t["name"], p) for t in tools for p in t["parameters"]["properties"]}


def test_no_tool_lets_the_model_send_free_text_or_a_code():
    for name, prop in _all_property_names(TOOLS) | _all_property_names(CHECKOUT_TOOLS):
        assert prop not in ("message", "code", "text", "body"), f"{name} still takes {prop!r}"


def test_template_ids_in_the_tools_match_the_registry():
    for tools, action, engine in ((TOOLS, "send_recovery_message", "payment"),
                                  (CHECKOUT_TOOLS, "send_cart_reminder", "checkout")):
        spec = _tool(tools, action)["parameters"]
        registry_ids = sorted(i for i, t in messages.TEMPLATES.items() if t.engine == engine)
        assert sorted(spec["properties"]["template_id"]["enum"]) == registry_ids
        assert set(spec["required"]) == {"template_id", "channel"}
        # the model is told what each template is for
        description = _tool(tools, action)["description"]
        for template_id in registry_ids:
            assert template_id in description
            assert messages.TEMPLATES[template_id].use in description
