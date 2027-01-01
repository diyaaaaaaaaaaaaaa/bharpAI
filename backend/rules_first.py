"""
The rules-first payment agent. It chooses who proposes the next action; it never decides what may run.

  exact failure code   -> the rule for that cause (baseline_rules, "rule_per_cause"). No model call.
  anything else        -> version B: the model only names the cause, and the rule for that cause acts.
                                     This is the agent in use (payment_agent.py).
                          version A: OLD, for comparison only. The model handles the whole case, as the old agent does
                          "keywords": as B, but keyword_rules.py names the cause. No model call.
                          "fixed_order": the same steps whatever the cause. No model call.

Every proposal goes through the shared engine: validation, policy, limits and the review hold. The policy reads the
raw gateway text and never sees a cause the model named, so a named cause can never unlock another retry.

If the model gives no usable answer it is asked once more, then the engine hands the case to a person.
"""
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from google.genai import types

import engine
import keyword_rules
import trail
import untrusted
from agent import PAYMENT_TRIGGER
from audit_log import log_event
from baseline_rules import PAYMENT_RULES, next_step
from engine import Decision, NoActionRule, NotSaved, Recorder, SoFar, Trigger
from limits import UNKNOWN_CAUSE, classify_cause, retry_limit_for
from llm_client import StopCalling
from new_prompts import cause_prompt
from schemas import CAUSE_FUNCTION, CAUSE_LABELS, InvalidArguments, cause_label, validate_action

VERSIONS = ("A", "B")            # these use the model for messy text. B is in use; A is old, for comparison only
NO_MODEL_VERSIONS = ("keywords", "fixed_order")  # what the model is compared with
_RULES = PAYMENT_RULES["rule_per_cause"]

RULE_FINISHED = "Every step for this failure cause was tried and the payment is not recovered."
RULE_UNCLEAR = "The cause is not clear and the one safe step did not recover the payment."
ORDER_FINISHED = "Every step of the fixed order was tried and the payment is not recovered."

ASK_FOR_ACTION = NoActionRule(
    ask_again="You did not call an action, so nothing has happened. Call exactly one action now.",
    then="escalate_to_human",
)
ASK_FOR_CAUSE = NoActionRule(
    ask_again="That was not a usable answer. Call name_cause exactly once, with one of the allowed labels.",
    then="escalate_to_human",
)

# Gemini must answer with this one function (mode ANY). The answer is still checked here: see _named_cause.
CAUSE_CONFIG = types.GenerateContentConfig(
    system_instruction=cause_prompt(),
    tools=[types.Tool(function_declarations=[types.FunctionDeclaration(
        name="name_cause",
        description="Name the cause of this failed payment.",
        parameters_json_schema={
            "type": "object",
            "properties": {"cause": {"type": "string", "enum": list(CAUSE_LABELS)}},
            "required": ["cause"],
        },
    )])],
    tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
        mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=["name_cause"])),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def proposal(name: str, args: dict, text: str = "") -> SimpleNamespace:
    """One proposed action, in the shape of a model reply."""
    content = types.Content(role="model", parts=[types.Part.from_function_call(name=name, args=dict(args))])
    return SimpleNamespace(
        text=text, function_calls=[SimpleNamespace(name=name, args=dict(args))],
        candidates=[SimpleNamespace(content=content)],
    )


def _step_of(plan: dict[str, Any], case: Any, contents: list[Any], finished: str) -> tuple[str, dict]:
    """The next step of a plan, or its closing action. The retry limit comes from the raw text, never from a cause."""
    replies = [
        part.function_response.response
        for content in contents if content.role == "user"
        for part in content.parts if part.function_response is not None
    ]
    step = next_step(plan, replies, retry_limit_for(case.transaction.gateway_response))
    return step or (plan["close"], {"reason": finished})


def _by_rule(case: Any, contents: list[Any], cause: str, cause_from: str, text: str = "") -> Decision:
    """The next step of the rule for this cause."""
    plan = _RULES.get(cause, _RULES[UNKNOWN_CAUSE])
    step = _step_of(plan, case, contents, RULE_FINISHED if cause in _RULES else RULE_UNCLEAR)
    return Decision(proposal(*step, text=text), "rule", cause, cause_from)


def _version_a(client: Any, case: Any, contents: list[Any], config: Any) -> Decision:
    """OLD, for comparison only."""
    code = classify_cause(case.transaction.gateway_response)
    if code != UNKNOWN_CAUSE:
        return _by_rule(case, contents, code, "code")
    response = engine.call_with_retry(client, contents, config)
    cause = cause_label(response.text)
    return Decision(response, "model", cause, "model" if cause else None)


def _named_cause(response: Any) -> str | None:
    """The cause in the first call of the reply, if it is exactly one of the six labels. Never corrected."""
    calls = response.function_calls or []
    if not calls:
        return None
    try:
        return validate_action(CAUSE_FUNCTION, calls[0].name, calls[0].args)["cause"]
    except InvalidArguments:
        return None


class _VersionB:
    """Remembers the cause the model named, for ONE case. Kept here and not on the case, where policy could read it."""

    def __init__(self, ask: Callable[..., Any] | None = None, cause: str | None = None) -> None:
        self._ask = ask                 # how to call the model (None: engine.call_with_retry)
        self._case: Any = None
        self._cause = cause             # already named before a pause: then the model is not asked again

    def __call__(self, client: Any, case: Any, contents: list[Any], config: Any) -> Decision:
        code = classify_cause(case.transaction.gateway_response)
        if code != UNKNOWN_CAUSE:
            return _by_rule(case, contents, code, "code")
        if self._case is not None and self._case is not case:
            raise engine.EngineError("a version B trigger handles one case: build a new one with trigger_for")
        self._case = case
        said = ""
        if self._cause is None:
            response = (self._ask or engine.call_with_retry)(client, contents, config)
            self._cause = _named_cause(response)
            if self._cause is None:
                # Passed on with no call and no model turn: a function call that never gets a reply cannot be sent back.
                return Decision(SimpleNamespace(text=response.text, function_calls=[], candidates=None), "model")
            said = f"Cause: {self._cause}"
        return _by_rule(case, contents, self._cause, "model", said)


def _keywords(client: Any, case: Any, contents: list[Any], config: Any) -> Decision:
    """As version B, but keyword rules name the cause. The same text always gets the same cause."""
    code = classify_cause(case.transaction.gateway_response)
    if code != UNKNOWN_CAUSE:
        return _by_rule(case, contents, code, "code")
    return _by_rule(case, contents, keyword_rules.name_cause(case.transaction.gateway_response), "keywords")


def _fixed_order(client: Any, case: Any, contents: list[Any], config: Any) -> Decision:
    """The same steps for every messy text. No cause is named, so none is saved."""
    code = classify_cause(case.transaction.gateway_response)
    if code != UNKNOWN_CAUSE:
        return _by_rule(case, contents, code, "code")
    return Decision(proposal(*_step_of(keyword_rules.FIXED_ORDER, case, contents, ORDER_FINISHED)), "rule")


def trigger_for(version: str, ask: Callable[..., Any] | None = None, cause: str | None = None) -> Trigger:
    """The payment trigger with a rules-first proposer. Build one per case: version B remembers its case.
    `ask` is how version B calls the model, `cause` is what it already named; the other versions do not use them."""
    if version == "A":
        return replace(PAYMENT_TRIGGER, name="old_payment_version_a", propose=_version_a, no_action=ASK_FOR_ACTION)
    if version == "B":
        return replace(
            PAYMENT_TRIGGER, name="payment_rules_first_b", propose=_VersionB(ask, cause), no_action=ASK_FOR_CAUSE,
            config=CAUSE_CONFIG, first_message=untrusted.payment_cause_message,
        )
    if version == "keywords":
        return replace(PAYMENT_TRIGGER, name="payment_keyword_rules", propose=_keywords)
    if version == "fixed_order":
        return replace(PAYMENT_TRIGGER, name="payment_fixed_order", propose=_fixed_order)
    raise ValueError(f"the version must be one of {', '.join((*VERSIONS, *NO_MODEL_VERSIONS))}")


def run_case(
    client: Any, case: Any, version: str, ask: Callable[..., Any] | None = None, recorder: Recorder | None = None,
    so_far: SoFar | None = None, actions: Any = None, approval: Callable[[Any, Any, dict], bool] | None = None,
) -> Any:
    """
    Run one case. If Gemini fails or times out, the case is saved as "error" with a safe label, and every action that
    already ran stays in its history. A case that is not open is never run again, so no action can run twice.
    With a `recorder`, every step is saved as it happens. If saving fails, NotSaved is raised and nothing more runs.
    `so_far` goes on with a case that paused.
    `actions` replaces what an ALLOWED action does (its `prepare` and `execute`). Nothing before that changes.
    `approval` replaces the approval rule (see case_runner.py). None: the fixed limit in limits.py.
    """
    trigger = replace(trigger_for(version, ask, so_far.cause if so_far else None), recorder=recorder)
    if actions is not None:
        trigger = replace(trigger, prepare=actions.prepare, execute=actions.execute)
    if approval is not None:
        trigger = replace(trigger, approval=approval)
    try:
        return engine.run(trigger, client, case, so_far)
    except (StopCalling, NotSaved):
        raise                       # our own quota or database stopped the run: it says nothing about this case
    except Exception as problem:
        if case.status == "open":   # (a recovered or held case keeps its status)
            case.status = "error"
        error_type = trail.add_error(case, problem)
        log_event(trigger.case_id(case), "case_error", {"error_type": error_type})
        return case
