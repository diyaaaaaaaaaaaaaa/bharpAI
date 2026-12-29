"""
Makes saved_runs/ (in the repo) from live_runs/ (not in the repo), so anyone can rebuild the dashboard data and the
README numbers. No key, no network, no model call.

  python clean_runs.py                                    make saved_runs/ again (needs live_runs/)
  python build_dashboard.py                               the dashboard data, from saved_runs/
  python live_test.py final-report --runs-dir saved_runs  the README numbers, from saved_runs/

Kept: every run record and model reply of the stages the README quotes. Records are not edited, only these are dropped:
  - other stages (development rounds, checks), the call ledger, and the maps that belong to the owner's label files
  - in a reply: Google's response headers, response id, call ids and opaque thought signatures. No report reads them.
The diagnosis accuracy needs the owner's labels, which stay private, so that one figure cannot be rebuilt from here.

If anything that looks like a key, a private path, an email or a label file is left, nothing is written.
"""
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "live_runs"
SAVED_DIR = HERE / "saved_runs"
STAGES = ("full-new-1", "inj-control", "inj-attack", "diag-test-new")

_PRIVATE = {
    "a key": re.compile(r"AIza[0-9A-Za-z_\-]{20,}|[?&]key="),
    "a Windows path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    "a home folder": re.compile(r"/(?:home|Users)/", re.IGNORECASE),
    "a label file": re.compile(r"bharpai-labels|labelled\.csv|_reading\.csv", re.IGNORECASE),
    "an email address": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
}


class PrivateText(Exception):
    """Something private would have been written. The message names the kind, never the text."""


def private_things(text: str) -> list[str]:
    return [name for name, pattern in _PRIVATE.items() if pattern.search(text)]


def _clean_reply(row: dict[str, Any]) -> dict[str, Any]:
    response = {k: v for k, v in row["response"].items() if k not in ("sdk_http_response", "response_id")}
    for candidate in response.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            part.pop("thought_signature", None)
            if part.get("function_call"):
                part["function_call"].pop("id", None)
    return {**row, "response": response}


def _rows(path: Path) -> list[dict[str, Any]]:
    # split on real line ends only: the model's text can hold other characters that count as line breaks
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def clean(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """Writes both files and returns the size of each in bytes."""
    kept = {
        "runs.jsonl": [r for r in _rows(raw_dir / "runs.jsonl") if r["stage"] in STAGES],
        "replies.jsonl": [_clean_reply(r) for r in _rows(raw_dir / "replies.jsonl")
                          if r["key"].split("|", 1)[0] in STAGES],
    }
    texts = {name: "".join(json.dumps(r) + "\n" for r in rows) for name, rows in kept.items()}
    for name, text in texts.items():
        found = private_things(text)
        if found:
            raise PrivateText(f"{name} would hold {' and '.join(found)}")
    out_dir.mkdir(exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return {name: len(text.encode("utf-8")) for name, text in texts.items()}


if __name__ == "__main__":
    try:
        for file, size in clean(RAW_DIR, SAVED_DIR).items():
            print(f"saved_runs/{file}: {size / 1024:,.0f} KB")
    except (PrivateText, OSError) as problem:
        sys.exit(f"Nothing was written. {problem}")
