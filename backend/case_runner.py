"""
Runs saved cases. The agents decide exactly as they do without a database. If saving fails, engine.NotSaved is raised
and no further action runs.

  receive                      save a new event, with its first job. Nothing runs yet
  run_next                     take one job from the queue and run it. The worker (worker.py) calls this
  work_on                      the same, for one case
  run_payment, run_checkout    save a new event and run it at once, WITHOUT waiting before a retry and without a worker.
                               Only for tests and comparisons

Whether a payment action waits for a person is decided with the limit that a person chose (approval_limit.py). It is
read from the database again for every action.

An action that a person approved runs in a job of its own (`_approved`), for payments and for checkouts.

A payment runs one action per job. A checkout runs in one job, because its model needs the whole conversation.
How waits, crashes and duplicates are handled is explained in case_store.py.
"""
import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from google.genai import types

import approval_limit
import engine
import payment_agent
import razorpay_events
import rules_first
import trail
from agent import PAYMENT_TRIGGER
from audit_log import log_event
from case_store import NEEDS_CHECK, CaseRecorder, CaseStore, DifferentContent, Paused, SameEvent
from checkout_trigger import CHECKOUT_TRIGGER, CheckoutCase
from gemini_limit import GeminiLimit
from llm_client import ModelNotSetUp, StopCalling
from models import RecoveryCase


@dataclass(frozen=True)
class Done:
    """One job that ended, and in plain words how. Without a case: an event was handled."""

    case_id: int | None
    said: str


def receive(store: CaseStore, case: Any, source: str) -> tuple[int, bool]:
    """
    Save a new event. Returns (the id of its case, whether it is new). The same event again changes nothing. If it was
    already saved with other content, DifferentContent is raised and nothing is changed.
    """
    return _logged(lambda: (store.receive(case, source), True), case, source)


def run_next(store: CaseStore, client: Any) -> Done | None:
    """Handle the next saved event, tidy up one payment link, or run the next job that is due. None: there is none now.
    Events go first, because one may say that a payment was paid."""
    handled = razorpay_events.handle_next(store) or (store.razorpay.tidy_next(store) if store.razorpay else None)
    if handled is not None:
        return Done(None, handled)
    recorder = store.claim_next()
    return _work(client, recorder) if recorder is not None else None


def work_on(store: CaseStore, client: Any, case_id: int) -> bool:
    """Run the next job of this case. False: it has none that is due, or another program holds it, or it is closed."""
    recorder = store.claim(case_id)
    if recorder is None:
        return False
    _work(client, recorder)
    return True


def run_payment(store: CaseStore, client: Any, case: RecoveryCase, source: str) -> int:
    """For tests and comparisons. `client` may be None: then only exact failure codes can be handled."""
    return _run_at_once(store, client, case, source, _payment)


def run_checkout(store: CaseStore, client: Any, case: CheckoutCase, source: str) -> int:
    """For tests and comparisons."""
    return _run_at_once(store, client, case, source, _checkout)


def _run_at_once(store: CaseStore, client: Any, case: Any, source: str,
                 run: Callable[[Any, CaseRecorder], None]) -> int:
    def save_and_run() -> tuple[int, bool]:
        recorder = store.create(case, source)
        run(client, recorder)
        return recorder.case_id, True

    return _logged(save_and_run, case, source)[0]


def _logged(save: Callable[[], tuple[int, bool]], case: Any, source: str) -> tuple[int, bool]:
    reference = case.transaction.transaction_id if isinstance(case, RecoveryCase) else case.session.session_id
    try:
        return save()
    except SameEvent as same:
        log_event(reference, "event_repeated", {"case": same.case_id, "source": source})
        return same.case_id, False
    except DifferentContent as other:
        log_event(reference, "event_refused", {"case": other.case_id, "source": source, "different": other.fields})
        raise


def _work(client: Any, recorder: CaseRecorder) -> Done:
    case = recorder.case
    try:
        if recorder.planned is not None and recorder.planned["approved_by"] is not None:
            _approved(recorder)
        else:
            (_payment if isinstance(case, RecoveryCase) else _checkout)(client, recorder)
    except Paused as pause:
        return Done(recorder.case_id, str(pause))
    except GeminiLimit as limit:
        recorder.postpone(case, limit.until)
    return Done(recorder.case_id, "it runs again later" if case.status == "open" else case.status)


def _so_far(recorder: CaseRecorder) -> engine.SoFar | None:
    """
    What the engine needs to go on with a payment: the replies to its earlier actions, and the cause that was named.
    None: no action was planned, run or blocked yet, so the case starts at the beginning.
    """
    case, planned = recorder.case, recorder.planned
    done = [e for e in case.trail if e["kind"] == "action" and e["outcome"] in ("executed", "blocked",
                                                                               "message_not_sent")]
    if planned is None and not done:
        return None
    results = [h["result"] for h in case.history if not h.get("requires_approval")]        # (a held action has none)
    contents: list[types.Content] = []
    for entry in done:
        if entry["outcome"] == "executed":
            answer = results.pop(0)
        else:
            error = "action_blocked" if entry["outcome"] == "blocked" else "message_not_sent"
            answer = {"error": error, "reason": entry["reason"]}
        contents.append(rules_first.proposal(entry["action"], entry["input"]).candidates[0].content)
        contents.append(types.Content(role="user", parts=[
            types.Part.from_function_response(name=entry["action"], response=answer)]))
    last = planned or done[-1]
    return engine.SoFar(
        turns=planned["turn"] - 1 if planned else last["turn"], contents=contents,
        cause=last.get("cause") if last.get("cause_from") == "model" else None)


def _saved_limit(recorder: CaseRecorder) -> Callable[[Any, Any, dict], bool]:
    """The approval rule of a saved payment. The recorder saves the limit that was read with the held action."""
    def approval(case: Any, action: Any, _values: dict) -> bool:
        recorder.limit_read = approval_limit.read(recorder.database)
        return approval_limit.needs_approval(case, action, recorder.limit_read)
    return approval


def _payment(client: Any, recorder: CaseRecorder) -> None:
    payment_agent.run_case(client, recorder.case, recorder, _so_far(recorder), recorder.actions, _saved_limit(recorder))
    recorder.finish(recorder.case)      # an error and its close reason are added after the engine stopped


def _checkout(client: Any, recorder: CaseRecorder) -> None:
    case = recorder.case
    # The model of the evaluation, and no other: each other model would have a free limit of its own.
    trigger = replace(CHECKOUT_TRIGGER, recorder=recorder, models=(payment_agent.MODEL,))
    try:
        if client is None:
            raise ModelNotSetUp("no Gemini key")
        engine.run(trigger, client, case)
    except (StopCalling, engine.NotSaved):
        raise
    except Exception as problem:
        if case.status == "open":       # (a recovered or held case keeps its status)
            case.status = "error"
        error_type = trail.add_error(case, problem)
        log_event(case.session.session_id, "case_error", {"error_type": error_type, **CHECKOUT_TRIGGER.log_extra})
    recorder.finish(case)


class _OneActionOnly(Exception):
    """The approved action was judged. No other action may follow in this job."""


DID_NOT_RECOVER = "the_approved_action_ran_and_did_not_recover_it"
_NOT_RUN = {"blocked": "a_limit_did_not_allow_the_approved_action_so_it_did_not_run",
            "invalid": "the_approved_action_is_not_valid_any_more_so_it_did_not_run",
            "message_not_sent": "the_message_of_the_approved_action_was_not_usable_so_it_did_not_run"}


def _approved(recorder: CaseRecorder) -> None:
    """
    Run exactly the action that a person approved, through the same engine and in the same order as every action:
    validate -> policy -> approval -> ask Razorpay (recorder.starting) -> save as started -> run. Only the approval step
    knows that this one action, with these values, was approved. Neither Gemini nor a rule is asked.

    A payment then goes on by its rule, as after every action. A checkout cannot: its conversation with the model is not
    saved. So it is closed. If a check refuses the action, a person gets the case with the reason.
    """
    case, planned = recorder.case, recorder.planned
    assert planned is not None
    name, args = planned["action"], planned["input"]
    base = (replace(PAYMENT_TRIGGER, approval=_saved_limit(recorder)) if isinstance(case, RecoveryCase)
            else CHECKOUT_TRIGGER)
    judged = False

    def propose(*_: Any) -> engine.Decision:
        nonlocal judged
        if judged:
            raise _OneActionOnly
        judged = True
        return engine.Decision(rules_first.proposal(name, copy.deepcopy(args)), planned["decided_by"], planned["cause"],
                               planned["cause_from"])

    def approval(of: Any, action: Any, values: dict) -> bool:
        if action == name and values == args:
            return False                                # a person said yes to exactly this
        return base.approval(of, action, values)        # type: ignore[operator]

    trigger = replace(base, propose=propose, approval=approval, recorder=recorder)
    if recorder.actions is not None:
        trigger = replace(trigger, prepare=recorder.actions.prepare, execute=recorder.actions.execute)
    before = len(case.trail)
    try:
        engine.run(trigger, None, case, engine.SoFar(turns=planned["turn"] - 1, contents=()))    # type: ignore[arg-type]
    except _OneActionOnly:
        pass
    except (StopCalling, engine.NotSaved):
        raise
    except Exception as problem:
        if case.status == "open":
            case.status = "error"
        error_type = trail.add_error(case, problem)
        log_event(trigger.case_id(case), "case_error", {"error_type": error_type, **trigger.log_extra})
    outcome = next((e["outcome"] for e in case.trail[before:] if e["kind"] == "action"), None)
    if outcome in _NOT_RUN:
        case.status, case.close_reason = NEEDS_CHECK, _NOT_RUN[outcome]
    elif outcome == "executed" and case.status in ("open", "unresolved"):
        case.status, case.close_reason = "unresolved", DID_NOT_RECOVER
    recorder.finish(case)
