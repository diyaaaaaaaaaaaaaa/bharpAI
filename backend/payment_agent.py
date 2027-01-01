"""
The payment agent: rules first (version B in rules_first.py, exactly as tested in saved_rules_first/).

  exact failure code   -> the rule for that cause. No model call, so no key and no network are needed.
  any other text       -> Gemini names the cause, once. The rule for that cause then acts.

Every action goes through the shared engine: validation, policy, limits and the review hold.

If Gemini is not set up or fails, the case ends as "error" with a close reason, and no action has run: Gemini is only
asked before the first action. A finished case is never run again.

The old agent (agent.run_old_agent) and version A stay in the code for comparison only.
"""
from typing import Any

import engine
import rules_first
from llm_client import ModelNotSetUp

MODEL = "gemini-3.5-flash-lite"         # the tested model. No other model is tried: version B was not tested on one.

_NOT_READ = "so_the_message_was_not_read"
_REASONS = {
    "model_not_set_up": f"gemini_key_missing_{_NOT_READ}",
    "timeout": f"gemini_did_not_answer_in_time_{_NOT_READ}",
    "network_error": f"gemini_could_not_be_reached_{_NOT_READ}",
}


def run_case(
    client: Any, case: Any, recorder: engine.Recorder | None = None, so_far: engine.SoFar | None = None,
    actions: Any = None, approval: Any = None,
) -> Any:
    """Run one payment case. `client` may be None: then only exact failure codes can be handled.
    `recorder` saves each step as it happens (see case_runner.py). Without one, nothing is saved.
    `so_far` goes on with a case that paused: the cause it holds is used, and Gemini is not asked again.
    `actions` says what an allowed action does (razorpay_actions.py). None: the simulation.
    `approval` says which allowed action waits for a person (case_runner.py). None: the fixed limit in limits.py."""
    gemini_failed = False

    def ask(client: Any, contents: Any, config: Any) -> Any:
        nonlocal gemini_failed
        try:
            if client is None:
                raise ModelNotSetUp("no Gemini key")
            return engine.call_with_retry(client, contents, config, models=(MODEL,))
        except Exception:
            gemini_failed = True
            raise

    rules_first.run_case(client, case, "B", ask, recorder, so_far, actions, approval)
    if gemini_failed and case.status == "error":
        case.close_reason = _REASONS.get(case.trail[-1]["error_type"], f"gemini_call_failed_{_NOT_READ}")
    return case
