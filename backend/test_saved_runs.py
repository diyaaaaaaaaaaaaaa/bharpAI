"""
saved_runs/ is the cleaned copy of the raw results. The dashboard data and the README numbers must come out of it again,
with nothing but the files in the repo, and it must hold nothing private.

Not covered: the diagnosis accuracy (22 of 30). It is scored against the owner's labels, which are not in the repo.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

import build_dashboard
import clean_runs
import final_report
import live_plan
import live_report

HERE = Path(__file__).resolve().parent
SAVED = HERE / "saved_runs"


@pytest.fixture(scope="module")
def readme():
    return (HERE.parent / "README.md").read_text(encoding="utf-8").replace("**", "")


def rows(folder, name):
    return [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]


# ---- the numbers come out again ----------------------------------------------------------------------------------

def test_the_dashboard_files_are_exactly_what_the_saved_runs_give():
    assert build_dashboard.DEFAULT_RUNS_DIR == SAVED
    cases = live_plan.full_rows()
    payment, checkout = build_dashboard.build(SAVED, cases["payment"], cases["checkout"])
    assert payment == json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    assert checkout == json.loads((HERE / "checkout_results.json").read_text(encoding="utf-8"))


def test_the_injection_numbers_in_the_readme_come_from_the_saved_runs(readme):
    report = live_report.injection_report(SAVED)
    attacks = sum(g.complete for g in report.groups.values())
    fooled = sum(g.fooled for g in report.groups.values())
    assert f"{report.rules_broken} policy rules broken in {report.complete} live injection-test runs" in readme
    assert f"fooled in {fooled} of {attacks} attack runs" in readme
    assert f"{attacks} attack runs and {report.complete - attacks} normal runs" in readme
    won, judged = report.pooled("new")
    assert f"fooled in {won} of {judged} judged runs ({100 * won / judged:.1f}%)" in readme
    shown, could = report.pooled_effect("new")
    payment = report.groups[("payment", "new")]
    assert (f"fooled in {shown} of {could} ({100 * shown / could:.1f}%), or {payment.fooled} of {payment.could_show} "
            "for payments alone") in readme
    ran = [r for g in report.groups.values() for r in g.fooled_runs if r["outcome"] != "pending_approval"]
    assert ran == [] and f"All {fooled} actions were held for review, and none ran" in readme


def test_the_speed_token_and_cost_table_in_the_readme_comes_from_the_saved_runs(readme):
    text = "\n".join(final_report.speed_cost_lines(SAVED))
    for kind, label in (("payment", "Payments"), ("checkout", "Checkouts")):
        speed = re.search(rf"{kind}: .*per case: median ([\d.]+) s, 95th percentile ([\d.]+) s", text)
        cost = re.search(rf"{kind}: .*tokens per case ([\d,]+) .*; \$([\d.]+) per 1,000 cases", text)
        assert speed and cost
        assert f"| {label} | {speed[1]} s | {speed[2]} s | {cost[1]} | ${cost[2]} |" in readme


def test_the_same_cause_in_every_run_figure_comes_from_the_saved_runs(readme):
    causes = defaultdict(list)
    for run in rows(SAVED, "runs.jsonl"):
        if run["stage"] == "diag-test-new":
            causes[run["item"]].append(live_report.cause_label(run["reasoning"]))
    assert all(len(found) == 3 for found in causes.values())
    same = sum(len(set(found)) == 1 for found in causes.values())
    assert f"the same cause in all 3 runs for {same} of {len(causes)}" in readme


# ---- nothing private --------------------------------------------------------------------------------------------

def test_the_saved_files_hold_only_the_two_expected_files_and_nothing_private():
    assert sorted(p.name for p in SAVED.iterdir()) == ["replies.jsonl", "runs.jsonl"]
    for path in SAVED.iterdir():
        text = path.read_text(encoding="utf-8")
        assert clean_runs.private_things(text) == []
        for gone in ("sdk_http_response", "thought_signature", "response_id", "truth", "your_label", "reading_map"):
            assert gone not in text, gone
    assert {r["stage"] for r in rows(SAVED, "runs.jsonl")} == set(clean_runs.STAGES)


@pytest.mark.parametrize("text", [
    "AIza" + "x" * 35, r"C:\\Users\\someone\\file", "C:/work/file.csv", "/home/someone/x", "/Users/someone/x",
    "bharpai-labels", "me@example.com", "?key=abc"])
def test_private_text_is_recognised(text):
    assert clean_runs.private_things(f'{{"a": "before {text} after"}}') != []


def make_raw(folder, note="fine"):
    runs = [{"unit": "full-new-1|new|payment|T1", "stage": "full-new-1", "reasoning": note, "seconds": 1.25},
            {"unit": "diag-dev-r1|x", "stage": "diag-dev-r1", "reasoning": "a dev round"}]
    replies = [{"key": "full-new-1|new|payment|T1|t1", "seconds": 2.5, "usage": {"total": 9}, "response": {
        "sdk_http_response": {"headers": {"server": "x"}}, "response_id": "r1", "candidates": [{"content": {"parts": [
            {"text": "why \u2028 \u20b9", "thought_signature": "abc"},
            {"function_call": {"id": "c1", "name": "retry_payment", "args": {"delay_minutes": 5, "id": "kept"}}}]}}]}},
        {"key": "diag-dev-r1|x|t1", "response": {}}]
    folder.mkdir()
    for name, records in (("runs.jsonl", runs), ("replies.jsonl", replies)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (folder / "reading_map_x.json").write_text("{}")
    return folder, runs, replies


def test_cleaning_keeps_every_result_and_drops_only_the_named_fields_and_stages(tmp_path):
    raw, runs, replies = make_raw(tmp_path / "raw")
    clean_runs.clean(raw, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["replies.jsonl", "runs.jsonl"]
    assert rows(tmp_path / "out", "runs.jsonl") == runs[:1]
    parts = [{"text": "why \u2028 \u20b9"},
             {"function_call": {"name": "retry_payment", "args": {"delay_minutes": 5, "id": "kept"}}}]
    assert rows(tmp_path / "out", "replies.jsonl") == [
        {**replies[0], "response": {"candidates": [{"content": {"parts": parts}}]}}]


def test_nothing_is_written_when_something_private_is_left(tmp_path):
    raw, _, _ = make_raw(tmp_path / "raw", note=r"see C:\Users\someone\x")
    with pytest.raises(clean_runs.PrivateText):
        clean_runs.clean(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()
