"""
The case trail: one ordered list of everything that happened on a case, for the dashboard.

  reasoning entry: {"kind": "reasoning", "turn", "time", "text", "truncated"}
                   plus "decided_by": "model", only when the trigger says who proposes
  action entry:    {"kind": "action", "turn", "time", "action", "input", "outcome", "reason", "result"}
                   plus, only when the trigger says who proposes: "decided_by" ("rule", "model" or "system")
                   and, when a cause was named, "cause" and "cause_from" ("code", "keywords" or "model")

Outcomes: executed, blocked, pending_approval, invalid, skipped, message_not_sent, asked_again (the engine
asked the model once more because it gave no usable answer; the action name is empty).
`input` is the VALIDATED input, or None when the action was invalid or skipped (the raw
arguments are never saved). Reasoning is the model's own text, so it is untrusted: it is cut to a
fixed length (and marked), control characters are removed, and it is never rewritten as HTML. The
dashboard shows it as plain text.

Recording the trail never changes any count, limit, status or other history. Every limit is in limits.py.

There is no overall cap, on purpose: a cap could push out an action that really ran. Instead the only
thing that can repeat without bound, skipped calls in one reply, is limited: the first few are saved,
then ONE summary entry says how many more were skipped. That bounds a turn to a reasoning entry, one
judged action, a few skipped entries and the summary, so a whole case stays small.
"""
import unicodedata
from datetime import datetime, timezone
from typing import Any

import httpx
from google.genai import errors as genai_errors

from limits import MAX_REASON_LENGTH, MAX_REASONING_LENGTH, MAX_TRAIL_NAME_LENGTH
from llm_client import ModelNotSetUp

OUTCOMES = ("executed", "blocked", "pending_approval", "invalid", "skipped", "message_not_sent", "asked_again")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _without_control_characters(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")


def add_reasoning(case: Any, turn: int, text: Any, source: dict[str, str] | None = None) -> None:
    """Save the model's reasoning for this turn (once per turn). Nothing is saved if there is none."""
    if not isinstance(text, str):
        return
    clean = _without_control_characters(text)
    if not clean.strip():
        return
    case.trail.append(
        {
            "kind": "reasoning",
            "turn": turn,
            "time": _now(),
            "text": clean[:MAX_REASONING_LENGTH],
            "truncated": len(clean) > MAX_REASONING_LENGTH,
            **(source or {}),
        }
    )


def add_action(
    case: Any, turn: int, action: Any, validated_input: dict | None, outcome: str, reason: str = "",
    result: Any = None, source: dict[str, str] | None = None,
) -> None:
    """Save one action and what happened to it. `source` says who decided it (see engine.Decision)."""
    assert outcome in OUTCOMES, outcome
    case.trail.append(
        {
            "kind": "action",
            "turn": turn,
            "time": _now(),
            "action": action[:MAX_TRAIL_NAME_LENGTH] if isinstance(action, str) else "",
            "input": dict(validated_input) if validated_input is not None else None,
            "outcome": outcome,
            "reason": str(reason)[:MAX_REASON_LENGTH],
            "result": result if isinstance(result, str) else None,
            **(source or {}),
        }
    )


def add_skipped_summary(case: Any, turn: int, more: int, source: dict[str, str] | None = None) -> None:
    """One entry for all the skipped calls in a reply that were not saved one by one."""
    add_action(
        case, turn, "", None, "skipped",
        f"{more} more call{'s' if more != 1 else ''} in this reply were also skipped (not saved one by one).",
        source=source,
    )


def safe_error_type(exc: BaseException) -> str:
    """
    A short, safe label for why a case ended in status "error". Chosen from a fixed list, never built
    from the exception text, which can hold private data (card or contact details, URLs, keys).
    """
    if isinstance(exc, ModelNotSetUp):
        return "model_not_set_up"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
            return f"model_api_error_{code}"
        return "model_api_error"
    if isinstance(exc, (ConnectionError, OSError, httpx.TransportError)):      # Google's library uses httpx
        return "network_error"
    return "unexpected_error"


def add_error(case: Any, exc: BaseException) -> str:
    """Record that the run stopped with an error. Returns the safe error type."""
    error_type = safe_error_type(exc)
    turn = max((e["turn"] for e in case.trail), default=0)
    case.trail.append({"kind": "error", "turn": turn, "time": _now(), "error_type": error_type})
    return error_type
