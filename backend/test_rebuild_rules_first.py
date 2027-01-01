"""
saved_rules_first/ must give the report of the rules-first test again, with nothing but the files in the repo, and it
must hold nothing private. Once the agent has changed, the report is rebuilt from the tag, which has the tested version.
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import clean_runs
import rebuild_rules_first as rebuilder
import rules_first_cases as rf
from conftest import require_tag

HERE = Path(__file__).resolve().parent
SAVED = rebuilder.SAVED_DIR
FILES = {"claude_messages.csv", "chatgpt_messages.csv", "ledger.jsonl", "rules_first/replies.jsonl",
         "rules_first/runs.jsonl", "rules_first/report.txt"}


def _changes() -> list[str]:
    record = rf.read_freeze()
    assert record is not None
    return rf.changed_since(record, rf.build(SAVED / rebuilder.CLAUDE, SAVED / rebuilder.CHATGPT))


def _tested_version(folder: Path) -> Path:
    """The backend folder of the tag, unpacked."""
    done = subprocess.run(["git", "archive", rebuilder.TAG, "backend"], cwd=HERE.parent, capture_output=True)
    require_tag(None if done.returncode == 0 else f"the agent changed after the test, and the tag {rebuilder.TAG} "
                "is not here", os.environ)
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
        archive.extractall(folder)
    return folder / "backend"


def test_the_saved_messages_and_answers_are_the_frozen_ones():
    assert not {"messages", "answers", "the freeze record itself"} & set(_changes())


def test_one_command_rebuilds_exactly_the_saved_report(tmp_path):
    backend = _tested_version(tmp_path) if _changes() else HERE
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"} | {"PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, "rebuild_rules_first.py"], cwd=backend, env=env, capture_output=True,
                          text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    saved = (SAVED / "rules_first" / "report.txt").read_text(encoding="utf-8")
    assert done.stdout.startswith(saved) and "ANSWER: KEEP THE AI" in saved
    assert "The freeze fingerprints match." in done.stdout
    assert "The rebuilt report is exactly the saved report." in done.stdout


def test_a_changed_message_is_refused_and_the_tag_is_named(tmp_path, monkeypatch, capsys):
    copy = tmp_path / "saved"
    shutil.copytree(SAVED, copy)
    path = copy / rebuilder.CLAUDE
    path.write_text(path.read_text(encoding="utf-8").replace("504 Gateway", "505 Gateway"), encoding="utf-8")
    monkeypatch.setattr(rebuilder, "SAVED_DIR", copy)
    assert rebuilder.main([]) != 0
    out = capsys.readouterr().out
    assert "Changed since the freeze: messages" in out and f"git checkout {rebuilder.TAG}" in out
    assert "MAIN MEASURE" not in out


def test_the_saved_files_hold_the_full_run_and_nothing_private():
    assert {p.relative_to(SAVED).as_posix() for p in SAVED.rglob("*") if p.is_file()} == FILES
    for name in FILES:
        text = (SAVED / name).read_text(encoding="utf-8")
        assert clean_runs.private_things(text) == [], name
        for gone in ("sdk_http_response", "response_id", "rf-dev"):
            assert gone not in text, (name, gone)
    assert len(clean_runs._rows(SAVED / "rules_first" / "runs.jsonl")) == 280
    calls = clean_runs._rows(SAVED / "ledger.jsonl")
    assert sum(e["event"] == "sent" for e in calls) == 402
