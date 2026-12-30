"""
Runs one NEW case and saves it while it runs: the case first, then every step as it happens. The agents decide exactly
as they do without a database. If saving fails, engine.NotSaved is raised and no further action runs.

A case that stopped halfway is never run again from here. Its steps can be loaded and read (case_store.CaseStore.load),
but continuing it safely needs duplicate protection, which is not built yet.
"""
from dataclasses import replace
from typing import Any

import engine
import payment_agent
import trail
from audit_log import log_event
from case_store import CaseStore
from checkout_trigger import CHECKOUT_TRIGGER, CheckoutCase
from llm_client import StopCalling
from models import RecoveryCase


def run_payment(store: CaseStore, client: Any, case: RecoveryCase) -> int:
    """Returns the id of the saved case. `client` may be None: then only exact failure codes can be handled."""
    recorder = store.create(case)
    payment_agent.run_case(client, case, recorder)
    recorder.save(case)                 # an error and its close reason are added after the engine stopped
    return recorder.case_id


def run_checkout(store: CaseStore, client: Any, case: CheckoutCase) -> int:
    """Returns the id of the saved case."""
    recorder = store.create(case)
    try:
        engine.run(replace(CHECKOUT_TRIGGER, recorder=recorder), client, case)
    except (StopCalling, engine.NotSaved):
        raise
    except Exception as problem:
        if case.status == "open":       # (a recovered or held case keeps its status)
            case.status = "error"
        error_type = trail.add_error(case, problem)
        log_event(case.session.session_id, "case_error", {"error_type": error_type, **CHECKOUT_TRIGGER.log_extra})
    recorder.save(case)
    return recorder.case_id
