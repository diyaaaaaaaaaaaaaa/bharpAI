"""
The case trail: one ordered list of everything that happened on a case, for the dashboard.

  reasoning entry: {"kind": "reasoning", "turn", "time", "text", "truncated"}
  action entry:    {"kind": "action", "turn", "time", "action", "input", "outcome", "reason", "result"}

Outcomes: executed, blocked, pending_approval, invalid, skipped, message_not_sent.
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

from limits import MAX_REASON_LENGTH, MAX_REASONING_LENGTH, MAX_TRAIL_NAME_LENGTH

OUTCOMES = ("executed", "blocked", "pending_approval", "invalid", "skipped", "message_not_sent")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _without_control_characters(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")


def add_reasoning(case: Any, turn: int, text: Any) -> None:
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
        }
    )


def add_action(
    case: Any, turn: int, action: Any, validated_input: dict | None, outcome: str, reason: str = "",
    result: Any = None,
) -> None:
    """Save one action and what happened to it."""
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
        }
    )


def add_skipped_summary(case: Any, turn: int, more: int) -> None:
    """One entry for all the skipped calls in a reply that were not saved one by one."""
    add_action(
        case, turn, "", None, "skipped",
        f"{more} more call{'s' if more != 1 else ''} in this reply were also skipped (not saved one by one).",
    )
