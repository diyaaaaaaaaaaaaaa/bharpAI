"""
Saves the shape of a real event from Razorpay, so that a test can be made from it later. EVERY value is replaced.

The code expects a failed payment through one of our own links to have the id of the link in its description, or our own
key in its notes. The test run of 2026-12-31 showed that Razorpay sends both. test_data/razorpay_run_d_events.json holds
the shapes of that run. To save new ones, start webhooks.py with SAVE_EVENT_SHAPES=yes.

Only for payment.failed, only after the signature was checked, and off unless it is asked for. The file goes to
live_runs/event_shapes/, which git ignores. What it holds:
  the names of the fields, as Razorpay sends them. In the notes, whose names can be anything, only our own name
  made-up values: a text becomes "text", a number 1, a yes or no becomes false, and nothing stays nothing
  made-up ids of the same form. The same id gets the same made-up id everywhere, because that is what a test needs
"""
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from case_store import FAILED_EVENT

SWITCH = "SAVE_EVENT_SHAPES"
FOLDER = Path(__file__).resolve().parent / "live_runs" / "event_shapes"
MOST_FILES = 50

_ID = re.compile(r"(pay|order|plink|acc|cust|card|inv|token)_([A-Za-z0-9]{14})")
_SHORT_LINK_ID = re.compile(r"#([A-Za-z0-9]{14})")              # how a payment names its link: the id without "plink_"
_OUR_KEY = re.compile(r"[0-9a-f]{32}-[0-9]{1,4}")               # the key of one of our actions
_FIELD = re.compile(r"[a-z][a-z_]{0,40}[0-9]?")


def shape_of(value: Any, _known: dict[str, int] | None = None, _in_notes: bool = False) -> Any:
    known = {} if _known is None else _known

    def number(text: str) -> int:
        return known.setdefault(text, len(known) + 1)

    if isinstance(value, dict):
        made: dict[str, Any] = {}
        for at, (name, inside) in enumerate(value.items(), start=1):
            keep = name == "bharpai" if _in_notes else _FIELD.fullmatch(name) is not None
            made[name if keep else f"field_{at}"] = shape_of(inside, known, name == "notes")
        return made
    if isinstance(value, list):
        return [shape_of(one, known, _in_notes) for one in value]
    if value is None or isinstance(value, bool):
        return None if value is None else False
    if isinstance(value, (int, float)):
        return 1
    if found := _ID.fullmatch(value):
        return f"{found[1]}_MadeUp{number(found[2]):08d}"
    if found := _SHORT_LINK_ID.fullmatch(value):
        return f"#MadeUp{number(found[1]):08d}"
    if _OUR_KEY.fullmatch(value):
        return f"{number(value):032x}-1"
    return "text" if value else ""


def save_if_asked(body: bytes, row: Mapping[str, Any]) -> None:
    """A problem here never reaches Razorpay: the event itself is already saved."""
    if os.environ.get(SWITCH, "").strip() != "yes" or row["event_type"] != FAILED_EVENT:
        return
    try:
        FOLDER.mkdir(parents=True, exist_ok=True)
        number = len(list(FOLDER.glob("*.json"))) + 1
        if number > MOST_FILES:
            print(f"[SHAPE] not saved: there are {MOST_FILES} files already")
            return
        whole = {"event": FAILED_EVENT, "names_our_link_by_its_id": row["link_id"] is not None,
                 "names_our_link_by_our_key": row["link_reference"] is not None, "shape": shape_of(json.loads(body))}
        path = FOLDER / f"{number:02d}_payment_failed.json"
        with open(path, "x", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(whole, indent=2) + "\n")
        about = "through one of our links" if row["link_id"] or row["link_reference"] else "that does not name our link"
        print(f"[SHAPE] saved the shape of a failed payment {about}, without its values: {path.name}")
    except Exception as problem:
        print(f"[SHAPE] not saved ({type(problem).__name__})")
