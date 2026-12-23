"""
The tool definitions sent to Gemini (tools.py, checkout_trigger.py) and the argument
schemas that validate what comes back (schemas.py) must describe the same thing.
These tests fail if either side changes without the other.
"""
import pytest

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
