"""
Phase 1, commit 9b: one shared engine for both agents.

engine.py owns the loop and the order of the steps (case open -> validate -> policy -> approval
-> prepare -> execute). A trigger only hands over the functions for each step. These tests check:
- the steps run in that order, and an action that fails a step never reaches the later ones;
- a trigger with no policy or no approval rule cannot be built (that happens at startup);
- "never needs approval" works only when it is written out;
- both real triggers go through the one engine.

Every behaviour test runs against both triggers (payment and checkout).
"""
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import pytest

import agent
import checkout_trigger
import engine
from engine import NEVER_NEEDS_APPROVAL, EngineConfigError, Trigger
from fake_llm import Call, FakeLLM, Turn, make_checkout_case, make_payment_case


@dataclass
class Setup:
    trigger: Trigger
    make_case: Callable[..., Any]
    allowed: Call              # passes validation and policy, needs no approval
    blocked: Call              # passes validation, stopped by policy
    approvable: Call           # passes validation and policy, but waits for a human on the case below
    needs_approval_fields: dict[str, Any]   # case fields that make `approvable` wait for a human


PAYMENT = Setup(
    trigger=agent.PAYMENT_TRIGGER,
    make_case=make_payment_case,
    allowed=Call("retry_payment", {"delay_minutes": 5}),
    blocked=Call("retry_payment", {"delay_minutes": 999}),
    approvable=Call("retry_payment", {"delay_minutes": 5}),
    needs_approval_fields={"amount": 9000.0},
)
CHECKOUT = Setup(
    trigger=checkout_trigger.CHECKOUT_TRIGGER,
    make_case=make_checkout_case,
    allowed=Call("send_retarget_ad", {"platform": "meta"}),
    blocked=Call("offer_discount_code", {"percent_off": 99}),
    approvable=Call("offer_discount_code", {"percent_off": 10}),
    needs_approval_fields={"cart_value": 4000.0},
)
BOTH = pytest.mark.parametrize("setup", [PAYMENT, CHECKOUT], ids=["payment", "checkout"])


def _recording(trigger: Trigger, steps: list[str], approval_answer: bool | None = None) -> Trigger:
    """The same trigger, with each step also writing its name to `steps` when it is called."""
    def wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def inner(*args: Any, **kwargs: Any) -> Any:
            steps.append(name)
            return fn(*args, **kwargs)
        return inner

    approval = trigger.approval
    assert callable(approval)
    real_approval = approval
    if approval_answer is not None:
        def real_approval(*a: Any) -> bool:
            return approval_answer
    return replace(
        trigger,
        policy=wrap("policy", trigger.policy),
        approval=wrap("approval", real_approval),
        prepare=wrap("prepare", trigger.prepare),
        execute=wrap("execute", trigger.execute),
    )


def _run(trigger: Trigger, case: Any, calls: list[Call]) -> Any:
    llm = FakeLLM([Turn(calls=calls)])
    no_client: Any = None
    with patch.object(engine, "call_with_retry", llm):
        return engine.run(trigger, no_client, case)


# ---- the order -----------------------------------------------------------------------------

@BOTH
def test_an_allowed_action_goes_through_every_step_in_order(setup, sim_outcome):
    sim_outcome(True)
    steps: list[str] = []
    _run(_recording(setup.trigger, steps), setup.make_case(), [setup.allowed])
    assert steps == ["policy", "approval", "prepare", "execute"]


@BOTH
def test_an_invalid_action_reaches_no_later_step(setup):
    steps: list[str] = []
    case = _run(_recording(setup.trigger, steps), setup.make_case(), [Call("not_a_real_action", {})])
    assert steps == []
    assert case.status == "unresolved"


@BOTH
def test_a_blocked_action_never_reaches_approval_prepare_or_execute(setup):
    steps: list[str] = []
    _run(_recording(setup.trigger, steps), setup.make_case(), [setup.blocked])
    assert steps == ["policy"]


@BOTH
def test_an_action_waiting_for_approval_never_reaches_prepare_or_execute(setup):
    steps: list[str] = []
    case = _run(
        _recording(setup.trigger, steps), setup.make_case(**setup.needs_approval_fields), [setup.approvable]
    )
    assert steps == ["policy", "approval"]
    assert case.status == "pending_approval"


@BOTH
def test_only_the_first_call_of_a_turn_goes_through_the_steps(setup, sim_outcome):
    sim_outcome(False)
    steps: list[str] = []
    _run(_recording(setup.trigger, steps), setup.make_case(), [setup.allowed, setup.allowed, setup.allowed])
    assert steps == ["policy", "approval", "prepare", "execute"]


@BOTH
def test_a_case_that_is_not_open_reaches_no_step_and_no_model_call(setup):
    steps: list[str] = []
    llm = FakeLLM([Turn(calls=[setup.allowed])])
    no_client: Any = None
    with patch.object(engine, "call_with_retry", llm):
        engine.run(_recording(setup.trigger, steps), no_client, setup.make_case(status="resolved"))
    assert steps == []
    assert llm.calls_made == 0


# ---- a trigger with a missing step cannot be built (startup) --------------------------------

@BOTH
def test_a_trigger_with_no_policy_cannot_be_built(setup):
    with pytest.raises(EngineConfigError, match="no policy"):
        replace(setup.trigger, policy=None)


@BOTH
def test_a_trigger_with_no_approval_rule_cannot_be_built(setup):
    with pytest.raises(EngineConfigError, match="no approval rule"):
        replace(setup.trigger, approval=None)


@pytest.mark.parametrize("not_a_rule", ["never", True, False, 0, "", object()])
@BOTH
def test_only_a_function_or_the_explicit_marker_counts_as_an_approval_rule(setup, not_a_rule):
    with pytest.raises(EngineConfigError, match="no approval rule"):
        replace(setup.trigger, approval=not_a_rule)


@pytest.mark.parametrize("field", ["policy", "approval"])
def test_leaving_the_policy_or_the_approval_rule_out_is_an_error(field):
    fields = {f: getattr(agent.PAYMENT_TRIGGER, f) for f in agent.PAYMENT_TRIGGER.__dataclass_fields__}
    del fields[field]
    with pytest.raises(TypeError):
        Trigger(**fields)


@pytest.mark.parametrize(
    "field, bad",
    [("actions", {}), ("actions", None), ("config", None), ("name", ""), ("log_extra", None),
     ("execute", None), ("prepare", None), ("first_message", None), ("case_id", None),
     ("update_state", None), ("approval_details", None)],
)
@BOTH
def test_every_other_missing_piece_also_stops_startup(setup, field, bad):
    with pytest.raises(EngineConfigError):
        replace(setup.trigger, **{field: bad})


# ---- "never needs approval" must be written out ----------------------------------------------

@BOTH
def test_the_two_real_triggers_each_have_an_approval_rule_and_do_not_opt_out(setup):
    assert callable(setup.trigger.approval)
    assert setup.trigger.approval is not NEVER_NEEDS_APPROVAL


@BOTH
def test_a_trigger_that_says_never_needs_approval_runs_without_asking(setup, sim_outcome):
    sim_outcome(True)
    steps: list[str] = []
    opted_out = replace(_recording(setup.trigger, steps), approval=NEVER_NEEDS_APPROVAL)
    case = _run(opted_out, setup.make_case(**setup.needs_approval_fields), [setup.approvable])
    assert "approval" not in steps
    assert steps == ["policy", "prepare", "execute"]
    assert case.status != "pending_approval"
    assert case.pending_action is None


@BOTH
def test_the_policy_is_still_enforced_when_approval_is_opted_out(setup):
    steps: list[str] = []
    opted_out = replace(_recording(setup.trigger, steps), approval=NEVER_NEEDS_APPROVAL)
    _run(opted_out, setup.make_case(), [setup.blocked])
    assert steps == ["policy"]


# ---- both agents use the one engine ---------------------------------------------------------

def test_run_case_and_run_checkout_case_both_go_through_engine_run():
    seen: list[Trigger] = []

    def fake_run(trigger: Trigger, client: Any, case: Any) -> Any:
        seen.append(trigger)
        return case

    with patch.object(agent, "run", fake_run), patch.object(checkout_trigger, "run", fake_run):
        agent.run_case(None, make_payment_case())      # type: ignore[arg-type]
        checkout_trigger.run_checkout_case(None, make_checkout_case())      # type: ignore[arg-type]
    assert seen == [agent.PAYMENT_TRIGGER, checkout_trigger.CHECKOUT_TRIGGER]
