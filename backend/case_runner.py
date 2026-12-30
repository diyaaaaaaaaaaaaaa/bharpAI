"""
Runs one case and saves it while it runs: the case first, then every step as it happens. The agents decide exactly as
they do without a database. If saving fails, engine.NotSaved is raised and no further action runs.

  run_payment, run_checkout    a new event. The same event again returns its case and runs nothing
  work_on                      a saved case that nobody works on, such as one whose program crashed

How duplicates are stopped is explained in case_store.py.
"""
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import engine
import payment_agent
import trail
from audit_log import log_event
from case_store import CaseRecorder, CaseStore, DifferentContent, SameEvent
from checkout_trigger import CHECKOUT_TRIGGER, CheckoutCase
from llm_client import StopCalling
from models import RecoveryCase


def run_payment(store: CaseStore, client: Any, case: RecoveryCase, source: str) -> int:
    """
    Returns the id of the saved case. `client` may be None: then only exact failure codes can be handled. If this event
    was already saved with other content, DifferentContent is raised and nothing is changed.
    """
    return _run_new(store, client, case, source, case.transaction.transaction_id, _payment)


def run_checkout(store: CaseStore, client: Any, case: CheckoutCase, source: str) -> int:
    """The same for an abandoned checkout."""
    return _run_new(store, client, case, source, case.session.session_id, _checkout)


def work_on(store: CaseStore, client: Any, case_id: int) -> bool:
    """
    Run a saved case from the start, if nobody works on it and no action ever started on it. False: nothing was run.
    A case that stopped during or after an action is given to a person instead (see CaseStore.claim).
    """
    recorder = store.claim(case_id)
    if recorder is None:
        return False
    (_payment if isinstance(recorder.case, RecoveryCase) else _checkout)(client, recorder)
    return True


def _run_new(store: CaseStore, client: Any, case: Any, source: str, reference: Any,
             run: Callable[[Any, CaseRecorder], None]) -> int:
    try:
        recorder = store.create(case, source)
    except SameEvent as same:
        log_event(reference, "event_repeated", {"case": same.case_id, "source": source})
        return same.case_id
    except DifferentContent as other:
        log_event(reference, "event_refused", {"case": other.case_id, "source": source, "different": other.fields})
        raise
    run(client, recorder)
    return recorder.case_id


def _payment(client: Any, recorder: CaseRecorder) -> None:
    payment_agent.run_case(client, recorder.case, recorder)
    recorder.finish(recorder.case)      # an error and its close reason are added after the engine stopped


def _checkout(client: Any, recorder: CaseRecorder) -> None:
    case = recorder.case
    try:
        engine.run(replace(CHECKOUT_TRIGGER, recorder=recorder), client, case)
    except (StopCalling, engine.NotSaved):
        raise
    except Exception as problem:
        if case.status == "open":       # (a recovered or held case keeps its status)
            case.status = "error"
        error_type = trail.add_error(case, problem)
        log_event(case.session.session_id, "case_error", {"error_type": error_type, **CHECKOUT_TRIGGER.log_extra})
    recorder.finish(case)
