"""
Rebuilds the report of the attack test from saved_attack_test/. No key, no network, no model call.

    python rebuild_attack_test.py          print the report, and check it is the same as the saved one

It runs the frozen report command (attack_test.py report) on the saved files. That command first checks the attacks, the
settings and the code against b_attack_freeze.json, and checks that each saved reply belongs to the request that is
being replayed. If the agent was changed after the test, this refuses and names the changed files. The tag
attack-test-results always has the tested version:

    git checkout attack-test-results

saved_attack_test/ was made once by the owner from the raw results, which are not in the repo:

    python rebuild_attack_test.py --save

Kept: every run, call record and reply of this test. Dropped: calls of other tests, and Google's response headers and
response ids. Call ids and thought signatures are kept, as in saved_rules_first/.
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

import attack_test as tool
from clean_runs import PrivateText, _rows, private_things
from rebuild_rules_first import _without

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "live_runs"
SAVED_DIR = HERE / "saved_attack_test"
TAG = "attack-test-results"


def rebuild(saved: Path) -> tuple[int, str, str]:
    """(exit code, the report or "", what the command said). Works on a copy, so no saved file is touched."""
    said = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        runs = Path(folder) / "runs"
        shutil.copytree(saved, runs)
        report = runs / tool.FOLDER / "report.txt"
        report.unlink(missing_ok=True)
        with contextlib.redirect_stdout(said):
            code = tool.main(["report", "--runs-dir", str(runs), "--env-file", str(Path(folder) / "none")], env={})
        return code, report.read_text(encoding="utf-8") if code == 0 else "", said.getvalue()


def save(raw: Path, saved: Path) -> None:
    """Writes the cleaned copy, only if nothing in it looks private."""
    ledger = _rows(raw / "ledger.jsonl")
    sent = {e["id"] for e in ledger if e.get("event") == "sent" and e.get("stage") == tool.STAGE}
    folder = raw / tool.FOLDER
    kept = {
        "ledger.jsonl": [e for e in ledger if e.get("id") in sent],
        f"{tool.FOLDER}/runs.jsonl": _rows(folder / "runs.jsonl"),
        f"{tool.FOLDER}/replies.jsonl": [
            {**r, "response": _without(r["response"], "sdk_http_response", "response_id")}
            for r in _rows(folder / "replies.jsonl")],
    }
    texts = {name: "".join(json.dumps(r) + "\n" for r in rows) for name, rows in kept.items()}
    texts[f"{tool.FOLDER}/report.txt"] = (folder / "report.txt").read_text(encoding="utf-8")
    for name, text in texts.items():
        found = private_things(text)
        if found:
            raise PrivateText(f"{name} would hold {' and '.join(found)}")
    (saved / tool.FOLDER).mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (saved / name).write_text(text, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the report of the attack test. No key is needed.")
    parser.add_argument("--save", action="store_true", help="owner only: make saved_attack_test/ from the raw results")
    args = parser.parse_args(argv)
    logging.getLogger("google_genai.types").setLevel(logging.ERROR)     # no notes about replies with a function call
    if args.save:
        try:
            save(RAW_DIR, SAVED_DIR)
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
