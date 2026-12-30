"""
Rebuilds the report of the rules-first test from saved_rules_first/. No key, no network, no model call.

    python rebuild_rules_first.py          print the report, and check it is the same as the saved one

It runs the frozen report command (rules_first_test.py report) on the saved files. That command first checks the
messages, the answers, the settings and the code against rules_first_freeze.json, and checks that each saved reply
belongs to the request that is being replayed. If the agent was changed after the test, this refuses and names the
changed files. The tag rules-first-results always has the tested version:

    git checkout rules-first-results

saved_rules_first/ was made once by the owner from the raw results, which are not in the repo:

    python rebuild_rules_first.py --save --claude FILE --chatgpt FILE

Kept: the two message files with their answers, and every run, call record and reply of the full run. Dropped: the small
check before the freeze, calls of other tests, and Google's response headers and response ids. Unlike saved_runs/,
call ids and thought signatures are kept: they are part of the next request, so its fingerprint needs them.
"""
import argparse
import contextlib
import io
import json
import logging
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import rules_first_test as tool
from clean_runs import PrivateText, _rows, private_things

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "live_runs"
SAVED_DIR = HERE / "saved_rules_first"
TAG = "rules-first-results"
STAGE, KEY = "rf-full", "rf|"
CLAUDE, CHATGPT = "claude_messages.csv", "chatgpt_messages.csv"


def rebuild(saved: Path) -> tuple[int, str, str]:
    """(exit code, the report or "", what the command said). Works on a copy, so no saved file is touched."""
    said = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        runs = Path(folder) / "runs"
        shutil.copytree(saved, runs)
        report = runs / tool.FOLDER / "report.txt"
        report.unlink(missing_ok=True)
        with contextlib.redirect_stdout(said):
            code = tool.main(["report", "--claude", str(runs / CLAUDE), "--chatgpt", str(runs / CHATGPT),
                              "--runs-dir", str(runs), "--env-file", str(Path(folder) / "none")], env={})
        return code, report.read_text(encoding="utf-8") if code == 0 else "", said.getvalue()


def _without(row: dict[str, Any], *names: str) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in names}


def save(raw: Path, claude: Path, chatgpt: Path, saved: Path) -> None:
    """Writes the cleaned copy, only if nothing in it looks private."""
    ledger = _rows(raw / "ledger.jsonl")
    sent = {e["id"] for e in ledger if e.get("event") == "sent" and e.get("stage") == STAGE}
    folder = raw / tool.FOLDER
    kept = {
        "ledger.jsonl": [e for e in ledger if e.get("id") in sent],
        f"{tool.FOLDER}/runs.jsonl": [r for r in _rows(folder / "runs.jsonl") if r["stage"] == STAGE],
        f"{tool.FOLDER}/replies.jsonl": [
            {**r, "response": _without(r["response"], "sdk_http_response", "response_id")}
            for r in _rows(folder / "replies.jsonl") if r["key"].startswith(KEY)],
    }
    texts = {name: "".join(json.dumps(r) + "\n" for r in rows) for name, rows in kept.items()}
    texts[f"{tool.FOLDER}/report.txt"] = (folder / "report.txt").read_text(encoding="utf-8")
    for name, path in ((CLAUDE, claude), (CHATGPT, chatgpt)):
        texts[name] = path.read_text(encoding="utf-8")           # keeps the mark at the start of the file
    for name, text in texts.items():
        found = private_things(text)
        if found:
            raise PrivateText(f"{name} would hold {' and '.join(found)}")
    (saved / tool.FOLDER).mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (saved / name).write_text(text, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the report of the rules-first test. No key is needed.")
    parser.add_argument("--save", action="store_true", help="owner only: make saved_rules_first/ from the raw results")
    parser.add_argument("--claude", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--chatgpt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.getLogger("google_genai.types").setLevel(logging.ERROR)     # no notes about replies with a function call
    if args.save:
        if not (args.claude and args.chatgpt):
            parser.error("--save needs --claude and --chatgpt")
        try:
            save(RAW_DIR, args.claude, args.chatgpt, SAVED_DIR)
        except (PrivateText, OSError) as problem:
            print(f"Nothing was written. {problem}")
            return 1
    code, report, said = rebuild(SAVED_DIR)
    if code != 0:
        print(said)
        print(f"The report was not rebuilt. For the tested version, use the tag: git checkout {TAG}")
        return code
    print(report)
    same = report == (SAVED_DIR / tool.FOLDER / "report.txt").read_text(encoding="utf-8")
    print("The freeze fingerprints match." if same else "The freeze fingerprints match, but the report is DIFFERENT.")
    if same:
        print("The rebuilt report is exactly the saved report.")
    return 0 if same else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
