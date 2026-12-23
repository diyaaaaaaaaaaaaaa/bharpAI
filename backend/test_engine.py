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
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import pytest

import agent
import audit_log
import checkout_trigger
import engine
from engine import NEVER_NEEDS_APPROVAL, EngineConfigError, Trigger
from fake_llm import Call, FakeLLM, Turn, make_checkout_case, make_payment_case
from schemas import describe_raw


@dataclass
class Setup:
    trigger: Trigger
    make_case: Callable[..., Any]
    allowed: Call              # passes validation and policy, needs no approval
    blocked: Call              # passes validation, stopped by policy
    whole_number: Call         # runs, and has a whole-number argument
    approvable: Call           # passes validation and policy, but waits for a human on the case below
    needs_approval_fields: dict[str, Any]   # case fields that make `approvable` wait for a human


PAYMENT = Setup(
    trigger=agent.PAYMENT_TRIGGER,
    make_case=make_payment_case,
    allowed=Call("retry_payment", {"delay_minutes": 5}),
    blocked=Call("retry_payment", {"delay_minutes": 999}),
    whole_number=Call("retry_payment", {"delay_minutes": 5}),
    approvable=Call("retry_payment", {"delay_minutes": 5}),
    needs_approval_fields={"amount": 9000.0},
)
CHECKOUT = Setup(
    trigger=checkout_trigger.CHECKOUT_TRIGGER,
    make_case=make_checkout_case,
    allowed=Call("send_retarget_ad", {"platform": "meta"}),
    blocked=Call("offer_discount_code", {"percent_off": 99}),
    whole_number=Call("offer_discount_code", {"percent_off": 5}),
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


# ---- commit "Make engine fail safely" --------------------------------------------------------
# 1. a bad extra call never crashes a run whose first action already ran
# 2. policy and approval must answer with a real True/False, or the run stops before executing
# 3. prepare may add fields, never change or remove a validated argument

BAD_ARGS = [None, "abc", "", 5, 2.5, True, ["x"], [1, 2], ("a",), {1: 2}, {"reason": object()}, b"bytes", {"a", "b"}]


def _events() -> list[dict]:
    with open(audit_log.LOG_PATH) as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("bad", BAD_ARGS, ids=[repr(b)[:20] for b in BAD_ARGS])
@BOTH
def test_an_extra_call_with_bad_arguments_never_crashes_a_resolved_case(setup, bad, sim_outcome):
    sim_outcome(True)
    steps: list[str] = []
    case = _run(
        _recording(setup.trigger, steps), setup.make_case(), [setup.allowed, Call(setup.allowed.name, bad)]
    )
    assert case.status == "resolved"          # it ran once and stays resolved: never an error status
    assert steps.count("execute") == 1        # and the extra call never ran
    skipped = [e for e in _events() if e["event_type"] == "action_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["details"]["input"] == describe_raw(bad)    # the safe text, not the raw value


@pytest.mark.parametrize("bad", BAD_ARGS, ids=[repr(b)[:20] for b in BAD_ARGS])
@BOTH
def test_a_flood_of_extra_calls_with_bad_arguments_does_not_crash_either(setup, bad, sim_outcome):
    sim_outcome(True)
    case = _run(setup.trigger, setup.make_case(), [setup.allowed] + [Call("whatever", bad)] * 20)
    assert case.status == "resolved"


@BOTH
def test_skipped_arguments_are_logged_as_safe_text_even_when_they_are_a_normal_object(setup, sim_outcome):
    sim_outcome(True)
    _run(setup.trigger, setup.make_case(), [setup.allowed, Call("escalate_to_human", {"reason": "x" * 2000})])
    [skipped] = [e for e in _events() if e["event_type"] == "action_skipped"]
    assert isinstance(skipped["details"]["input"], str)
    assert len(skipped["details"]["input"]) <= 503      # describe_raw cuts long text


def _answering(steps: list[str], name: str, answer: Any) -> Callable[..., Any]:
    def step(*args: Any) -> Any:
        steps.append(name)
        return answer
    return step


BAD_POLICY_ANSWERS = [None, True, False, "yes", 1, (True,), [True, ""], (None, ""), ("yes", ""), (1, ""),
                      (0, "x"), (True, None), (False, 5), (True, "", "extra")]


@pytest.mark.parametrize("answer", BAD_POLICY_ANSWERS, ids=[repr(a) for a in BAD_POLICY_ANSWERS])
@BOTH
def test_a_policy_that_does_not_answer_with_a_real_true_or_false_stops_the_run(setup, answer):
    steps: list[str] = []
    trigger = replace(_recording(setup.trigger, steps), policy=_answering(steps, "policy", answer))
    case = setup.make_case()
    with pytest.raises(engine.BadPolicyAnswer):
        _run(trigger, case, [setup.allowed])
    assert "approval" not in steps and "prepare" not in steps and "execute" not in steps
    assert case.pending_action is None and case.guardrail_blocks == []


BAD_APPROVAL_ANSWERS = [None, 0, 1, "", "yes", "no", [], [True], (True,), object()]


@pytest.mark.parametrize("answer", BAD_APPROVAL_ANSWERS, ids=[repr(a)[:20] for a in BAD_APPROVAL_ANSWERS])
@BOTH
def test_an_approval_rule_that_does_not_answer_with_a_real_true_or_false_stops_the_run(setup, answer):
    steps: list[str] = []
    trigger = replace(_recording(setup.trigger, steps), approval=_answering(steps, "approval", answer))
    case = setup.make_case()
    with pytest.raises(engine.BadApprovalAnswer):
        _run(trigger, case, [setup.allowed])
    assert "prepare" not in steps and "execute" not in steps
    assert case.status == "open" and case.pending_action is None


@BOTH
def test_real_true_and_false_answers_are_still_accepted(setup, sim_outcome):
    sim_outcome(True)
    steps: list[str] = []
    trigger = _recording(setup.trigger, steps, approval_answer=False)
    assert _run(trigger, setup.make_case(), [setup.allowed]).status == "resolved"
    steps.clear()
    trigger = _recording(setup.trigger, steps, approval_answer=True)
    assert _run(trigger, setup.make_case(), [setup.allowed]).status == "pending_approval"
    assert "execute" not in steps


def _changing(how: str) -> Callable[[Any, str, dict], Any]:
    def prepare(case: Any, name: str, args: dict) -> Any:
        if how == "add":
            return {**args, "extra": "fine"}
        if how == "remove":
            return {k: v for k, v in args.items() if k != next(iter(args))}
        if how == "change":
            first = next(iter(args))
            return {**args, first: "changed"}
        if how == "same_number_other_type":
            first = next(iter(args))
            value = args[first]
            return {**args, first: float(value) if isinstance(value, int) else value}
        if how == "mutate_in_place":
            args.pop(next(iter(args)))
            return args
        if how == "not_a_dict":
            return None
        raise AssertionError(how)
    return prepare


@pytest.mark.parametrize("how", ["remove", "change", "mutate_in_place", "not_a_dict"])
@BOTH
def test_a_prepare_step_that_changes_removes_or_drops_an_argument_stops_before_execute(setup, how):
    steps: list[str] = []
    trigger = replace(_recording(setup.trigger, steps), prepare=_changing(how))
    case = setup.make_case()
    with pytest.raises(engine.PrepareChangedArguments):
        _run(trigger, case, [setup.allowed])
    assert "execute" not in steps


@BOTH
def test_a_prepare_step_that_turns_a_whole_number_into_a_float_is_a_change_too(setup):
    steps: list[str] = []
    trigger = replace(_recording(setup.trigger, steps), prepare=_changing("same_number_other_type"))
    with pytest.raises(engine.PrepareChangedArguments):
        _run(trigger, setup.make_case(), [setup.whole_number])
    assert "execute" not in steps


@BOTH
def test_a_prepare_step_may_add_fields(setup, sim_outcome):
    sim_outcome(True)
    seen: list[dict] = []

    def execute(name: str, args: dict, case: Any) -> dict:
        seen.append(args)
        return setup.trigger.execute(name, args, case)

    trigger = replace(setup.trigger, prepare=_changing("add"), execute=execute)
    assert _run(trigger, setup.make_case(), [setup.allowed]).status == "resolved"
    assert seen and seen[0]["extra"] == "fine"
    assert all(seen[0][k] == v for k, v in setup.allowed.args.items())
