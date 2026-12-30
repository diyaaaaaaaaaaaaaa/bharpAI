"""
The one agent loop, shared by every trigger (payment recovery, checkout recovery).

A trigger supplies a `Trigger` (below): its case, tools, validation, policy, approval rule,
executor, prompt and first message. It never supplies the loop. The loop, and the order every
proposed action goes through, live here and only here:

    case still open -> validate -> policy -> approval -> prepare -> execute

- The LLM proposes. Nothing it says skips a step.
- A trigger cannot skip or reorder a step: it only hands over the functions for each step, and
  `_judge_and_run` below is the only place that calls them.
- A trigger with no policy, or no approval rule, cannot be built (see `Trigger.__post_init__`).
  Triggers are built when their module is imported, so this fails at startup, never mid-run.
- Only the first call of a turn is judged. Extra calls get a `skipped` reply (one action per turn).
"""
import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

from google import genai
from google.genai import types

import trail
from audit_log import log_event
from limits import MAX_SKIPPED_SAVED_PER_TURN
from llm_client import call_with_retry
from messages import MessageNotSent, mask_codes
from schemas import InvalidArguments, describe_raw, validate_action

MAX_LOOP_ITERATIONS = 5      # hard safety cap so a bug can never loop forever


class EngineConfigError(ValueError):
    """A trigger was built with a missing or wrong piece. Raised at startup, never mid-run."""


class EngineError(RuntimeError):
    """
    A trigger's own code broke a rule while the engine was running it. The run stops with this
    error BEFORE the action executes. The case is left as it was (still open), nothing is run.
    The messages never repeat what the trigger or the model sent, only what kind of mistake it was.
    """


class BadPolicyAnswer(EngineError):
    """The policy did not answer with (a real True/False, a text reason)."""


class BadApprovalAnswer(EngineError):
    """The approval rule did not answer with a real True or False."""


class PrepareChangedArguments(EngineError):
    """prepare changed or removed a validated argument, or did not return a dict."""


class BadDecision(EngineError):
    """A trigger's `propose` did not return a Decision."""


class NotSaved(Exception):
    """A recorder could not save. The run stops here, so no further action runs. The case is left as it was."""


@dataclass(frozen=True)
class SoFar:
    """What already happened on a case that goes on after a pause: the turns used, the conversation after the first
    message, and the cause the model named (for the trigger; the engine does not read it)."""

    turns: int
    contents: Sequence[Any]
    cause: str | None = None


class Recorder(Protocol):
    """
    Saves a case while it runs (see case_store.py). The engine knows nothing else about storage, and nothing here can
    change a decision: both methods return nothing. If either one fails it raises NotSaved, and the run stops.
    """

    def starting(self, case: Any, turn: int, action: str, args: dict, source: dict[str, str]) -> None:
        """Called right before an action runs. If this raises, the action does not run."""

    def save(self, case: Any, result: dict | None = None) -> None:
        """Save what is new. `result` is the full result of the action that just ran, if one did."""


@dataclass(frozen=True)
class Decision:
    """
    One proposed turn, and who decided it. `response` has the shape of a Gemini reply (text,
    function_calls, candidates). It is only a proposal: it goes through every step below.

    decided_by   "rule", "model", or "system" (the engine's own escalation)
    cause        the failure cause the decision was based on, if one was named
    cause_from   who named it: "code" (the exact gateway code), "keywords" (keyword_rules.py) or
                 "model". For the history only: policy never reads it, so a named cause can never raise a limit.
    """

    response: Any
    decided_by: str
    cause: str | None = None
    cause_from: str | None = None

    def __post_init__(self) -> None:
        if self.decided_by not in ("rule", "model", "system"):
            raise ValueError("decided_by must be rule, model or system")
        named_by = (None, "code", "keywords", "model")
        if (self.cause is None) != (self.cause_from is None) or self.cause_from not in named_by:
            raise ValueError("a cause needs cause_from (code, keywords or model), and cause_from needs a cause")

    @property
    def source(self) -> dict[str, str]:
        """The fields saved with each action in the history and the audit log."""
        named = {"cause": self.cause, "cause_from": self.cause_from} if self.cause and self.cause_from else {}
        return {"decided_by": self.decided_by, **named}


@dataclass(frozen=True)
class NoActionRule:
    """When the model gives no usable answer: send `ask_again` once per case, then run the action named `then`."""

    ask_again: str
    then: str


class _NeverNeedsApproval:
    """The explicit way for a trigger to say "no action of mine ever needs a human"."""

    def __repr__(self) -> str:
        return "NEVER_NEEDS_APPROVAL"


NEVER_NEEDS_APPROVAL = _NeverNeedsApproval()


@dataclass(frozen=True)
class Trigger:
    """
    Everything a trigger source supplies. Every field is required except the last four, and
    `policy` and `approval` must be real: a missing one fails when the Trigger is built.

    name              label for error messages
    log_extra         extra fields added to the END of every audit event ({} if none)
    case_id           case -> id used in the audit log
    config            Gemini config: this trigger's system prompt and tools
    first_message     case -> the first user message
    actions           the validation registry: action name -> Pydantic model (schemas.py)
    policy            (case, name, args) -> (allowed, reason)
    approval          (case, name, args) -> bool, or NEVER_NEEDS_APPROVAL (must be written out)
    approval_details  (case, args) -> extra fields saved with an approval request
    prepare           (case, name, args) -> args to run (may raise MessageNotSent)
    execute           (name, args, case) -> result dict
    update_state      (case, name, result) -> None: counters, status and history after a run
    propose           optional. (client, case, contents, config) -> Decision. None: ask the model
    no_action         optional NoActionRule. None: a turn with no action closes the case as unresolved
    recorder          optional Recorder, built for one case. None: nothing is saved while the case runs
    models            optional: the only models to ask. None: the usual chain (llm_client.py)
    """

    name: str
    log_extra: Mapping[str, Any]
    case_id: Callable[[Any], str]
    config: types.GenerateContentConfig
    first_message: Callable[[Any], str]
    actions: Mapping[str, Any]
    policy: Callable[[Any, Any, dict], tuple[bool, str]]
    approval: Callable[[Any, Any, dict], bool] | _NeverNeedsApproval
    approval_details: Callable[[Any, dict], dict]
    prepare: Callable[[Any, str, dict], dict]
    execute: Callable[[str, dict, Any], dict]
    update_state: Callable[[Any, str, dict], None]
    propose: Callable[[Any, Any, list[Any], Any], Decision] | None = None
    no_action: NoActionRule | None = None
    recorder: Recorder | None = None
    models: Sequence[str] | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and self.name):
            raise EngineConfigError("a trigger needs a name")
        if not callable(self.policy):
            raise EngineConfigError(f"trigger {self.name!r} has no policy: refusing to start")
        if not (callable(self.approval) or self.approval is NEVER_NEEDS_APPROVAL):
            raise EngineConfigError(
                f"trigger {self.name!r} has no approval rule: refusing to start "
                "(say NEVER_NEEDS_APPROVAL out loud if that is really intended)"
            )
        if not (isinstance(self.actions, Mapping) and self.actions):
            raise EngineConfigError(f"trigger {self.name!r} has no actions to validate against")
        if not isinstance(self.log_extra, Mapping):
            raise EngineConfigError(f"trigger {self.name!r}: log_extra must be a mapping ({{}} if none)")
        if self.config is None:
            raise EngineConfigError(f"trigger {self.name!r} has no model config (prompt and tools)")
        for step in ("case_id", "first_message", "approval_details", "prepare", "execute", "update_state"):
            if not callable(getattr(self, step)):
                raise EngineConfigError(f"trigger {self.name!r}: {step} must be a function")
        if self.propose is not None and not callable(self.propose):
            raise EngineConfigError(f"trigger {self.name!r}: propose must be a function or None")
        rule = self.no_action
        if rule is not None and not (
            isinstance(rule, NoActionRule) and isinstance(rule.ask_again, str) and rule.ask_again.strip()
            and rule.then in self.actions
        ):
            raise EngineConfigError(f"trigger {self.name!r}: no_action needs a question and one of its own actions")


def _reply_name(call: Any) -> str:
    # The reply must carry the call's name. A junk name (not text) gets an empty name, so
    # building the reply can never crash and end the case.
    return call.name if isinstance(call.name, str) else ""


def _skip_reply() -> dict:
    return {
        "status": "skipped",
        "reason": (
            "Only one action runs per turn, and only your first call was judged. "
            "Choose again if you still need this."
        ),
    }


def _log(trigger: Trigger, case_id: str, event: str, details: dict) -> None:
    log_event(case_id, event, {**details, **trigger.log_extra})


def _hold_for_approval(
    trigger: Trigger, case: Any, case_id: str, action_name: str, action_input: dict, source: dict[str, str]
) -> None:
    """
    Park an action that needs human approval. Nothing is executed and no counter moves.
    `pending_action` holds the exact action and arguments, so what a human approves is
    exactly what would run.
    """
    details = trigger.approval_details(case, action_input)
    _log(trigger, case_id, "requires_approval", {"action": action_name, "input": action_input, **details, **source})
    case.approval_flags.append({"action": action_name, "input": action_input, **details})
    case.pending_action = {"action": action_name, "input": action_input}
    case.status = "pending_approval"
    case.history.append(
        {"action": action_name, "result": {"status": "pending_approval"}, "requires_approval": True}
    )


def _judge_and_run(
    trigger: Trigger, case: Any, case_id: str, turn: int, call: Any, source: dict[str, str]
) -> dict:
    """
    THE ORDER, in one place. The case is open here (checked before the first turn, and the loop
    stops as soon as it is not). Then, for the one call being judged:
    validate -> policy -> approval -> prepare -> execute. Returns the reply for the model.
    `source` (who decided) is only saved with the action. No step reads it.
    """
    # 1. validate
    try:
        clean_args = validate_action(trigger.actions, call.name, call.args)
    except InvalidArguments as problem:
        # Bad arguments never reach policy, approval or the executor, and are not
        # counted as an attempt, a block or an approval request. The bad turn still
        # uses up one of the turns, so a model that keeps doing this ends safely.
        trail.add_action(case, turn, call.name, None, "invalid", str(problem), source=source)
        _log(
            trigger, case_id, "action_invalid",
            {"action": str(call.name), "input": describe_raw(call.args), "reason": str(problem), **source},
        )
        return {"error": "invalid_arguments", "reason": str(problem)}

    # 2. policy. The answer must be exactly (True or False, text). Anything else (None, "yes", 1, a
    #    wrong-length tuple) stops the run: a broken policy is never read as "allowed".
    answer = trigger.policy(case, call.name, clean_args)
    if not (isinstance(answer, tuple) and len(answer) == 2 and type(answer[0]) is bool and isinstance(answer[1], str)):
        raise BadPolicyAnswer(f"the policy of trigger {trigger.name!r} did not answer (True or False, reason)")
    allowed, reason = answer
    if not allowed:
        trail.add_action(case, turn, call.name, clean_args, "blocked", reason, source=source)
        _log(
            trigger, case_id, "action_blocked",
            {"action": call.name, "input": dict(clean_args), "reason": reason, **source},
        )
        # Record the block on the case itself, not just in the log file -- this is what lets
        # main.py surface a real "guardrail activations" count and the dashboard show it.
        case.guardrail_blocks.append({"action": call.name, "input": dict(clean_args), "reason": reason})
        return {"error": "action_blocked", "reason": reason}

    # 3. approval -- checked BEFORE anything runs. A waiting action never reaches the executor:
    #    the case stops here and a human decides.
    #    The answer must be a real True or False, never "something truthy" or None.
    needs_approval = False
    if trigger.approval is not NEVER_NEEDS_APPROVAL:
        needs_approval = trigger.approval(case, call.name, clean_args)  # type: ignore[operator]
        if type(needs_approval) is not bool:
            raise BadApprovalAnswer(f"the approval rule of trigger {trigger.name!r} did not answer True or False")
    if needs_approval:
        _hold_for_approval(trigger, case, case_id, call.name, dict(clean_args), source)
        trail.add_action(
            case, turn, call.name, clean_args, "pending_approval", "Needs human approval before it can run.",
            source=source,
        )
        return {"status": "pending_approval"}

    # 4. prepare. It may ADD fields (a message text, a code). It gets a copy, and what comes back
    #    must still hold every validated argument exactly (same value, same type).
    try:
        run_args = trigger.prepare(case, call.name, copy.deepcopy(clean_args))
    except MessageNotSent as problem:
        # Our own data was missing or unsafe. Not a model mistake, not a policy
        # block, not a contact: nothing is counted and nothing is recorded as sent.
        trail.add_action(case, turn, call.name, clean_args, "message_not_sent", str(problem), source=source)
        _log(
            trigger, case_id, "message_not_sent",
            {
                "action": call.name,
                "template_id": clean_args.get("template_id"),
                "channel": clean_args.get("channel"),
                "reason": str(problem),
                **source,
            },
        )
        return {"error": "message_not_sent", "reason": str(problem)}

    if not isinstance(run_args, dict) or any(
        key not in run_args or type(run_args[key]) is not type(value) or run_args[key] != value
        for key, value in clean_args.items()
    ):
        raise PrepareChangedArguments(f"prepare in trigger {trigger.name!r} changed or removed a validated argument")

    # 5. execute. With a recorder, the action is saved as started first: if that fails, it does not run.
    if trigger.recorder is not None:
        trigger.recorder.starting(case, turn, call.name, clean_args, source)
    result = trigger.execute(call.name, run_args, case)
    result = mask_codes(result)      # the real code is never saved, logged or shown to the model
    trail.add_action(case, turn, call.name, clean_args, "executed", "", result.get("status"), source=source)
    _log(
        trigger, case_id, "action_executed",
        {"action": call.name, "input": dict(run_args), "result": result, **source},
    )
    trigger.update_state(case, call.name, result)
    _save(trigger, case, result)
    return result


def _save(trigger: Trigger, case: Any, result: dict | None = None) -> None:
    if trigger.recorder is not None:
        trigger.recorder.save(case, result)


def _next_turn(trigger: Trigger, client: Any, case: Any, contents: list[Any]) -> tuple[Any, dict[str, str]]:
    """The next proposed turn, and who decided it ({} for a trigger that does not say)."""
    if trigger.propose is None:
        if trigger.models is None:
            return call_with_retry(client, contents, trigger.config), {}
        return call_with_retry(client, contents, trigger.config, models=trigger.models), {}
    decision = trigger.propose(client, case, contents, trigger.config)
    if not isinstance(decision, Decision):
        raise BadDecision(f"propose in trigger {trigger.name!r} did not return a Decision")
    return decision.response, decision.source


def _model_turn(response: Any) -> list[Any]:
    """The model's own turn, to send back to it. Empty when it said nothing: Gemini refuses an empty turn."""
    candidates = getattr(response, "candidates", None)
    content = candidates[0].content if candidates else None
    return [content] if content is not None and content.parts else []


def _escalate_no_action(
    trigger: Trigger, rule: NoActionRule, case: Any, case_id: str, turn: int, was_asked: bool
) -> None:
    """The engine's own escalation. It is judged like any other action, so it is never forced through."""
    reason = "The model gave no usable answer, " + (
        "even after being asked once more." if was_asked else "and no turn was left to ask again."
    )
    call = SimpleNamespace(name=rule.then, args={"reason": reason})
    _judge_and_run(trigger, case, case_id, turn, call, Decision(None, "system").source)
    # Still open means the escalation itself was refused: then the case closes as unresolved, as before.
    case.close_reason = "model_ended_turn_without_further_action" if case.status == "open" else "no_action_escalated"


def run(trigger: Trigger, client: genai.Client, case: Any, so_far: SoFar | None = None) -> Any:
    """`so_far`: go on with a case that paused. The turns it already used still count."""
    # A case that is already closed (or waiting for a human) is never touched again.
    if case.status != "open":
        return case

    case_id = trigger.case_id(case)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=trigger.first_message(case))])]
    if so_far is not None:
        contents += so_far.contents

    asked_again = False
    for turn in range(so_far.turns + 1 if so_far else 1, MAX_LOOP_ITERATIONS + 1):
        response, source = _next_turn(trigger, client, case, contents)

        if response.text:
            _log(trigger, case_id, "reasoning", {"text": response.text})
            # (reasoning is always the model's own text, even when a rule then chose the action)
            trail.add_reasoning(case, turn, response.text, {"decided_by": "model"} if source else None)
            _save(trigger, case)

        function_calls = response.function_calls or []
        if not function_calls and trigger.no_action is not None:
            if asked_again or turn == MAX_LOOP_ITERATIONS:
                _escalate_no_action(trigger, trigger.no_action, case, case_id, turn, asked_again)
                break
            asked_again = True
            by_system = Decision(None, "system").source
            why = "The model gave no usable answer, so it was asked once more."
            trail.add_action(case, turn, "", None, "asked_again", why, source=by_system)
            _log(trigger, case_id, "asked_again", {"turn": turn, **by_system})
            _save(trigger, case)
            contents += _model_turn(response)
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=trigger.no_action.ask_again)])
            )
            continue
        if not function_calls:
            # The model ended its turn without calling a tool -- distinct from actually
            # exhausting MAX_LOOP_ITERATIONS, and logged separately for that reason.
            case.close_reason = "model_ended_turn_without_further_action"
            break

        # Gemini needs to see its own function_call turn reflected back
        # alongside your function_response turn on the next call.
        contents.append(response.candidates[0].content)

        response_parts = []
        skipped_calls = 0
        for index, call in enumerate(function_calls):
            if index > 0:
                # One action per turn: only the first call is judged and run. Every
                # other call still gets a reply (Gemini requires one per call, in order).
                result = _skip_reply()
                skipped_calls += 1
                if skipped_calls <= MAX_SKIPPED_SAVED_PER_TURN:
                    trail.add_action(case, turn, call.name, None, "skipped", result["reason"], source=source)
                    _log(
                        trigger, case_id, "action_skipped",
                        {"action": call.name, "input": describe_raw(call.args), "reason": result["reason"], **source},
                    )
            else:
                result = _judge_and_run(trigger, case, case_id, turn, call, source)
            response_parts.append(types.Part.from_function_response(name=_reply_name(call), response=result))

        if skipped_calls > MAX_SKIPPED_SAVED_PER_TURN:
            # A flood of extra calls: every one still got its reply above, but only the first few
            # are saved one by one. One summary keeps the trail and the log small.
            more = skipped_calls - MAX_SKIPPED_SAVED_PER_TURN
            trail.add_skipped_summary(case, turn, more, source=source)
            _log(trigger, case_id, "action_skipped_more", {"count": more, **source})

        contents.append(types.Content(role="user", parts=response_parts))
        _save(trigger, case)

        if case.status != "open":
            break

    if case.status == "open":
        # Safety cap hit without a clean resolution, or the model stopped early -- always
        # close honestly instead of leaving it in limbo.
        case.status = "unresolved"
        _log(
            trigger, case_id, "case_closed",
            {"status": "unresolved", "reason": case.close_reason or "max_iterations_reached"},
        )

    _save(trigger, case)
    return case
