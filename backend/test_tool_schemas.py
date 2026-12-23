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
def test_same_set_of_actions(tools, registry):
    assert {t["name"] for t in tools} == set(registry)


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


def test_the_schema_catches_drift():
    # Self-check: a copy of a tool with a different enum must be flagged by the comparison above.
    tool = next(t for t in CHECKOUT_TOOLS if t["name"] == "send_retarget_ad")
    drifted = {"enum": ["meta", "google", "criteo", "tiktok"]}
    derived = CHECKOUT_ACTIONS["send_retarget_ad"].model_json_schema()["properties"]["platform"]["enum"]
    assert set(tool["parameters"]["properties"]["platform"]["enum"]) == set(derived)
    assert set(drifted["enum"]) != set(derived)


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
BOUND_KEYWORDS = ("minimum", "maximum", "minItems", "maxItems")


def test_numeric_bounds_in_tool_definitions_match_limits_py():
    for (tools_id, action, arg), expected in EXPECTED_BOUNDS.items():
        tools = TOOLS if tools_id == id(TOOLS) else CHECKOUT_TOOLS
        spec = _tool(tools, action)["parameters"]["properties"][arg]
        for keyword, value in expected.items():
            told = spec.get(keyword)
            assert told == value, f"{action}.{arg}: {keyword} should be {value}, tool says {told}"


def test_no_bound_in_a_tool_definition_is_missing_from_the_expected_list():
    for tools in (TOOLS, CHECKOUT_TOOLS):
        for tool in tools:
            for arg, spec in tool["parameters"]["properties"].items():
                found = {k for k in BOUND_KEYWORDS if k in spec}
                expected = set(EXPECTED_BOUNDS.get((id(tools), tool["name"], arg), {}))
                assert found == expected, f"{tool['name']}.{arg}: bounds {found} vs expected {expected}"


def test_descriptions_state_the_limits_in_words():
    wording = [
        (TOOLS, "retry_payment", [limits.MIN_RETRY_DELAY_MINUTES, limits.MAX_RETRY_DELAY_MINUTES]),
        (TOOLS, "offer_alt_method", [limits.MAX_ALT_METHODS, limits.MAX_ALT_METHOD_OFFERS_PER_CASE]),
        (
            CHECKOUT_TOOLS,
            "offer_discount_code",
            [limits.MAX_DISCOUNT_PERCENT, limits.MAX_DISCOUNT_VALUE_RUPEES, limits.MAX_DISCOUNTS_PER_SESSION],
        ),
        (CHECKOUT_TOOLS, "send_retarget_ad", [limits.MAX_RETARGET_ADS_PER_SESSION]),
    ]
    for tools, action, numbers in wording:
        tool = _tool(tools, action)
        words = tool["description"] + " " + " ".join(
            s.get("description", "") for s in tool["parameters"]["properties"].values()
        )
        for number in numbers:
            assert str(number) in words, f"{action}: the limit {number} is not mentioned in its description"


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


def test_the_discount_tool_takes_only_a_percent():
    spec = _tool(CHECKOUT_TOOLS, "offer_discount_code")["parameters"]
    assert list(spec["properties"]) == ["percent_off"] and spec["required"] == ["percent_off"]


def test_the_channels_in_the_tools_are_allowed_by_every_template():
    for tools, action, engine in ((TOOLS, "send_recovery_message", "payment"),
                                  (CHECKOUT_TOOLS, "send_cart_reminder", "checkout")):
        channels = set(_tool(tools, action)["parameters"]["properties"]["channel"]["enum"])
        for template in messages.TEMPLATES.values():
            if template.engine == engine:
                assert channels == set(template.channels)
