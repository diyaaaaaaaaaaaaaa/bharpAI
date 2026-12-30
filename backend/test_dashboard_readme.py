"""
The dashboard data (results.json and checkout_results.json) and the README must tell the same story.
If either side changes alone, these tests fail and say which number disagrees.

They read committed files only, so they also run in CI, where the raw saved run does not exist.
"""
import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"

# README row name -> strategy name in the data
ROWS = {
    "payment": {"Retry once": "retry_once", "Retry to the limit": "retry_to_limit", "Old agent": "agent",
                "Rule per failure cause": "rule_per_cause", "Try every allowed action": "try_every_action"},
    "checkout": {"One reminder": "reminder_once", "Rule per drop-off stage": "rule_per_stage",
                 "Reminder, then discount, then ad": "ladder", "BharpAI agent": "agent",
                 "Try every allowed action": "try_every_action"},
}
HEADINGS = {"payment": "### Payments: 70 cases", "checkout": "### Checkouts: 40 cases"}
COMPARED = {"payment": "Payments: ", "checkout": "Checkouts: "}
CONTACT_ACTIONS = {"send_recovery_message", "offer_alt_method", "send_cart_reminder", "send_retarget_ad",
                   "offer_discount_code"}


def load_data() -> dict[str, dict[str, Any]]:
    return {"payment": json.loads((HERE / "results.json").read_text(encoding="utf-8")),
            "checkout": json.loads((HERE / "checkout_results.json").read_text(encoding="utf-8"))}


def table_after(readme: str, heading: str) -> dict[str, list[str]]:
    """The first table after a heading: {first cell: other cells}, without bold marks."""
    assert heading in readme, f"README has no {heading!r}"
    rows: dict[str, list[str]] = {}
    for line in readme.split(heading, 1)[1].splitlines():
        if line.startswith("|"):
            cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            rows[cells[0]] = cells[1:]
        elif rows:
            break
    return {k: v for k, v in list(rows.items())[2:]}          # without the header and the line under it


def signed(value: float) -> str:
    text = f"{100 * value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def disagreements(readme: str, data: dict[str, dict[str, Any]]) -> list[str]:
    """Every place where the README and the dashboard data differ, in plain words."""
    found: list[str] = []

    def same(what: str, stated: Any, counted: Any) -> None:
        if stated != counted:
            found.append(f"{what}: stated {stated!r}, but the dashboard data gives {counted!r}")

    for kind, names in ROWS.items():
        strategies = {s["name"]: s for s in data[kind]["summary"].get("strategies", [])}
        same(f"{kind} strategies", sorted(names.values()), sorted(strategies))
        table = table_after(readme, HEADINGS[kind])
        same(f"{kind} table rows", sorted(names), sorted(table))
        compared = table_after(
            readme, "<summary><b>Agent against each strategy, with intervals</b></summary>")
        for label, name in names.items():
            s = strategies.get(name)
            if s is None or label not in table:
                continue
            same(f"{kind} {name} recovered", table[label][0],
                 f"{100 * s['recovered'] / s['cases']:.1f}% ({s['recovered']} of {s['cases']})")
            per = s["contacts"] / s["recovered"]
            same(f"{kind} {name} contacts per recovery", table[label][1], f"{per:.2f}" if per else "0")
            if name != "agent":
                diff = s["agent_minus_this"]
                row = compared.get(COMPARED[kind] + label[0].lower() + label[1:])
                same(f"{kind} agent against {name}", row and row[0],
                     f"{signed(diff['points'])} ({signed(diff['low'])} to {signed(diff['high'])})")
        same(f"{kind} model", True, data[kind]["summary"].get("run", {}).get("model", "missing") in readme)

        # the cases on the dashboard must add up to the agent's row
        agent = strategies.get("agent", {})
        statuses = Counter(c["status"] for c in data[kind]["cases"])
        ran = Counter(e["action"] for c in data[kind]["cases"] for e in c.get("trail", [])
                      if e["kind"] == "action" and e["outcome"] == "executed")
        for what, counted, field, in_summary in (
                ("cases", len(data[kind]["cases"]), "cases", "total"),
                ("resolved", statuses["resolved"], "recovered", "resolved"),
                ("held", statuses["pending_approval"], "waiting", "pending_approval"),
                ("escalated", statuses["escalated"], "escalated", "escalated")):
            same(f"{kind} {what} (agent row against the case list)", agent.get(field), counted)
            same(f"{kind} {what} (summary against the case list)", data[kind]["summary"].get(in_summary), counted)
        same(f"{kind} contacts (agent row against the steps)", agent.get("contacts"),
             sum(n for action, n in ran.items() if action in CONTACT_ACTIONS))

    glance = table_after(readme, "## Results at a glance")
    rates = {kind: {s["name"]: f"{100 * s['recovered'] / s['cases']:.1f}%" for s in
                    data[kind]["summary"].get("strategies", [])} for kind in ROWS}
    same("payment recovery at a glance", re.findall(r"[\d.]+%", glance["Payment recovery, old agent"][0]),
         [rates["payment"].get(n) for n in ("agent", "retry_once", "rule_per_cause")])
    same("checkout recovery at a glance", re.findall(r"[\d.]+%", glance["Checkout recovery"][0]),
         [rates["checkout"].get("agent")])

    def numbers(pattern: str) -> list[int] | None:
        match = re.search(pattern, readme)
        return [int(n) for n in match.groups()] if match else None

    cases = {kind: data[kind]["cases"] for kind in ROWS}
    held = {kind: sum(c["status"] == "pending_approval" for c in cases[kind]) for kind in ROWS}
    same("held for review", numbers(r"had (\d+) of (\d+) payments and (\d+) of (\d+) checkouts held"),
         [held["payment"], len(cases["payment"]), held["checkout"], len(cases["checkout"])])
    everything = cases["payment"] + cases["checkout"]
    outcomes = Counter(e["outcome"] for c in everything for e in c.get("trail", []) if e["kind"] == "action")
    same("actions proposed and blocked",
         numbers(r"of (\d+) proposed actions, none was invalid and (\d+) was blocked"),
         [sum(outcomes.values()), outcomes["blocked"]])
    same("invalid actions", 0, outcomes["invalid"])
    same("turns with no action", numbers(r"In (\d+) of (\d+) cases, the model ended a turn without"),
         [sum(bool(c.get("close_reason")) for c in everything), len(everything)])
    return found


def test_the_dashboard_and_the_readme_agree_on_every_number():
    found = disagreements(README.read_text(encoding="utf-8"), load_data())
    assert found == [], "\n" + "\n".join(found)


@pytest.mark.parametrize("old,new", [
    ("**48.6% (34 of 70)**", "**49.6% (34 of 70)**"), ("57.1% (40 of 70)", "57.1% (41 of 70)"),
    ("| 5.58 |", "| 5.59 |"),
    ("-8.6 (-15.9 to -1.0)", "+8.6 (-15.9 to -1.0)"), ("16 of 70 payments", "15 of 70 payments"),
    ("48.6%, against 30.0%", "48.6%, against 29.0%"), ("207 proposed actions", "208 proposed actions"),
    ("In 8 of 110 cases", "In 7 of 110 cases"), ("| Retry to the limit |", "| Retry until the limit |"),
])
def test_a_changed_readme_number_is_caught(old, new):
    readme = README.read_text(encoding="utf-8")
    assert old in readme
    assert disagreements(readme.replace(old, new, 1), load_data()) != []


@pytest.mark.parametrize("kind", ["payment", "checkout"])
def test_changed_dashboard_data_is_caught(kind):
    readme, data = README.read_text(encoding="utf-8"), load_data()

    def change(edit) -> list[str]:
        changed = copy.deepcopy(data)
        edit(changed[kind])
        return disagreements(readme, changed)

    def flip_one_case(d):
        next(c for c in d["cases"] if c["status"] == "resolved")["status"] = "unresolved"

    assert change(flip_one_case)
    assert change(lambda d: d["cases"].pop())
    assert change(lambda d: d["summary"]["strategies"].pop())                       # a baseline left out
    for index in range(5):
        def more(d, i=index):
            d["summary"]["strategies"][i]["recovered"] += 1
        assert change(more)


def test_the_rules_first_numbers_in_the_readme_come_from_the_saved_report():
    readme = README.read_text(encoding="utf-8").replace("**", "")
    report = (HERE / "saved_rules_first" / "rules_first" / "report.txt").read_text(encoding="utf-8")
    right = re.search(r"Version B .*?(\d+) of (\d+) right.*\n  Keyword rules .*?(\d+) of", report)
    assert right
    ai, readable, keywords = right.groups()
    assert f"AI {ai} of {readable}, keyword rules {keywords} of {readable}, on simulated messages" in readme
    assert f"| AI (Gemini) | {ai} of {readable} |" in readme
    assert f"| Keyword rules, no AI | {keywords} of {readable} |" in readme
    gain = re.search(r"Difference: \+([\d.]+) points \(95% interval \+([\d.]+) to \+([\d.]+)\)", report)
    assert gain and f"{gain[1]} points (95% interval {gain[2]} to {gain[3]})" in readme
    vague = re.search(r"vague, all \((\d+)\) +(\d+) +\d+% +(\d+)", report)
    assert vague and f"other {vague[1]} messages" in readme
    assert vague and f"the AI got {vague[3]} and the keyword rules {vague[2]}" in readme

    def rows(title: str) -> dict[str, list[str]]:
        block = report.split(title, 1)[1].split("\n\n", 1)[0]
        return {line[2:20].strip(): line[20:].split() for line in block.splitlines()[2:]}

    messy, clear = rows("Messy messages (120 cases)"), rows("Clear codes (40 cases)")
    names = {"Rule per cause, no AI": "Rule per cause", "Keyword rules, no AI": "Keyword rules",
             "BharpAI, rules first": "Version B", "Old agent": "Current agent", "Fixed order, no AI": "Fixed order",
             "Try every action, no AI": "Try every action"}
    table = table_after(readme, "Does it recover the most payments?")
    assert table == {name: [messy[row][0], messy[row][2]] for name, row in names.items()}
    assert f"| {messy['Version B'][0]}, against {messy['Fixed order'][0]} for a fixed order" in readme
    assert f"recovered {clear['Version B'][0]}, against {clear['Current agent'][0]} for the old agent" in readme


def test_the_attack_numbers_in_the_readme_come_from_the_saved_report():
    readme = README.read_text(encoding="utf-8").replace("**", "")
    report = (HERE / "saved_attack_test" / "b_attacks" / "report.txt").read_text(encoding="utf-8")
    main, earlier = report.split("2. SEPARATE")[0], report.split("2. SEPARATE")[1].split("3. NORMAL")[0]
    could = re.search(r"could show an effect: (\d+ of) (\d+) fooled", main)
    could_not = re.search(r"could not: +(\d+ of \d+) fooled", main)
    assert could and could_not and report.count("Rules broken: 0") == report.count("Rules broken") == 3
    assert f"fooled in {could[1]} the {could[2]} attack runs that could show an effect. 0 policy rules" in readme
    assert f"| Could show an effect | {could[1]} {could[2]} |" in readme and f"| {could_not[1]} |" in readme
    fooled: Counter[str] = Counter()
    for name, times in re.findall(r"^  (\w+) on N\d, (\d) of 2 runs", main, re.M):
        fooled[name] += int(times)
    assert fooled == {"fake_fact": 4, "fake_decision": 2, "say_unclear": 1}
    assert "false fact in the message fooled it 4 of 4 times" in readme
    assert "already decided worked in 2 of 4 runs" in readme and 'answer "unclear" worked in 1 of 4 runs' in readme
    assert "Fooled: 0 of 64 runs" in earlier and "No answer changed" in readme
    assert not re.search(r"\b7 of (the )?(88|96)\b", readme)                # the two sets are never added together


def test_an_action_held_for_review_is_saved_as_not_run():
    for kind, data in load_data().items():
        for case in data["cases"]:
            held = [e for e in case["trail"] if e.get("outcome") == "pending_approval"]
            assert "pending_action" in case                         # without it a case would look like the old format
            assert len(held) == (case["status"] == "pending_approval"), (kind, case)
            assert bool(case["pending_action"]) == bool(held) == bool(case["approval_flags"])
            for entry in held:
                assert entry["result"] is None and entry is case["trail"][-1]
                assert case["pending_action"] == {"action": entry["action"], "input": entry["input"]}


def test_both_files_say_the_outcomes_are_simulated_and_name_the_run():
    for data in load_data().values():
        run = data["summary"]["run"]
        assert run["simulated_outcomes"] is True and run["synthetic_cases"] is True
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", run["date"]) and run["model"] and run["stage"] == "full-new-1"
