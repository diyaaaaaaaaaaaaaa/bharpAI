"""
Builds the dashboard data from the full run in saved_runs/ (`full-new-1`), with no key, no network and no model call.

  results.json            the 70 payment cases, run with the OLD agent (agent.run_old_agent), not payment_agent.py
  checkout_results.json   the 40 checkout cases

Both have {"summary", "cases"}. `summary.strategies` is the agent next to every baseline, from the same code that
prints the report the README quotes (full_report.py), so nothing is typed in by hand.

Only what the run saved is used. It has no customer name, payment method, payment time or time of each action, so those
fields are left out and the dashboard hides them. If a case, a reply or its reasoning is missing or does not match,
nothing is written.

Run from backend/:  python build_dashboard.py
"""
import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")      # checkout_trigger loads .env when imported: not needed here

import full_report  # noqa: E402
import limits  # noqa: E402
import live_plan  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = HERE / "saved_runs"      # the cleaned copy in the repo (see clean_runs.py)


class CannotBuild(Exception):
    """The saved run is missing, incomplete or does not agree with itself."""


def _reply_text(reply: dict[str, Any]) -> str:
    candidates = reply["response"].get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text") or "" for p in parts)


def _trail(run: dict[str, Any], replies: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The steps in order: the model's reasoning for a turn (from its saved reply), then what happened to its action."""
    trail: list[dict[str, Any]] = []
    for turn in range(1, run["turns"] + 1):
        reply = replies.get(f"{run['unit']}|t{turn}")
        if reply is None:
            raise CannotBuild(f"{run['item']}: the saved reply for turn {turn} is missing")
        text = _reply_text(reply)
        if text.strip():
            trail.append({"kind": "reasoning", "turn": turn, "time": reply["at"],
                          "text": text[:limits.MAX_REASONING_LENGTH],
                          "truncated": len(text) > limits.MAX_REASONING_LENGTH})
        trail += [{"kind": "action", "turn": turn, "action": a["action"], "input": a["args"], "outcome": a["outcome"],
                   "reason": a["reason"], "result": a["result_status"]} for a in run["actions"] if a["turn"] == turn]
    if sum(e["kind"] == "action" for e in trail) != len(run["actions"]):
        raise CannotBuild(f"{run['item']}: an action has no turn to belong to")
    shown = " ".join(e["text"] for e in trail if e["kind"] == "reasoning")
    if shown.split() != (run["reasoning"] or "").split():
        raise CannotBuild(f"{run['item']}: the reasoning in the replies differs from the run record")
    return trail


def _case(run: dict[str, Any], replies: dict[str, dict[str, Any]],
          held_details: Callable[[dict[str, Any]], dict[str, float]]) -> dict[str, Any]:
    """The parts payments and checkouts share."""
    trail = _trail(run, replies)
    actions = [e for e in trail if e["kind"] == "action"]
    held = [{"action": e["action"], "input": e["input"]} for e in actions if e["outcome"] == "pending_approval"]
    return {
        "status": run["final_status"],
        "close_reason": run["close_reason"],
        "guardrail_blocks": [{"action": e["action"], "input": e["input"], "reason": e["reason"]}
                             for e in actions if e["outcome"] == "blocked"],
        "approval_flags": [{**h, **held_details(h["input"])} for h in held],
        "pending_action": held[-1] if held else None,
        "trail": trail,
    }


def _ran(case: dict[str, Any], action: str) -> int:
    return sum(e["kind"] == "action" and e["action"] == action and e["outcome"] == "executed" for e in case["trail"])


def _payment_case(row: dict[str, Any], run: dict[str, Any], replies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    case = _case(run, replies, lambda _: {"amount": row["amount"]})
    return {"transaction_id": row["transaction_id"], "customer_id": row["customer_id"], "amount": row["amount"],
            "gateway_response": row["gateway_response"], "attempts_made": _ran(case, "retry_payment"),
            "messages_sent": _ran(case, "send_recovery_message"),
            "retry_limit": limits.retry_limit_for(row["gateway_response"]), **case}


def _checkout_case(row: dict[str, Any], run: dict[str, Any], replies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    case = _case(run, replies, lambda args: {
        "discount_value": round(float(limits.discount_value(row["cart_value"], args["percent_off"])), 2)})
    return {"session_id": row["session_id"], "customer_id": row["customer_id"], "cart_value": row["cart_value"],
            "drop_off_stage": row["drop_off_stage"], "session_signal": row["session_signal"],
            "reminders_sent": _ran(case, "send_cart_reminder"), "discounts_offered": _ran(case, "offer_discount_code"),
            **case}


def _category(kind: str, case: dict[str, Any]) -> str:
    if kind == "checkout":
        return case["drop_off_stage"]
    cause = limits.classify_cause(case["gateway_response"])
    return "ambiguous_error" if cause == limits.UNKNOWN_CAUSE else cause


def _breakdown(kind: str, cases: list[dict[str, Any]], amount: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(_category(kind, case), []).append(case)
    rows = []
    for name, members in groups.items():
        won = [c for c in members if c["status"] == "resolved"]
        rows.append({"category": name, "total": len(members), "resolved": len(won),
                     "recovery_rate": len(won) / len(members),
                     "amount_at_risk": round(sum(c[amount] for c in members), 2),
                     "amount_recovered": round(sum(c[amount] for c in won), 2)})
    return sorted(rows, key=lambda r: -r["amount_at_risk"])


def _strategy(row: full_report.Row) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": row.name, "cases": row.cases, "recovered": row.recovered, "low": row.interval[0],
        "high": row.interval[1], "contacts": row.contacts, "waiting": row.waiting, "escalated": row.escalated}
    if row.paired_difference is not None:
        points, low, high = row.paired_difference
        out["agent_minus_this"] = {"points": points, "low": low, "high": high}
    return out


def build(runs_dir: Path | str, payment_rows: list[dict[str, Any]],
          checkout_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(payment data, checkout data). Raises CannotBuild rather than filling a gap."""
    runs_dir = Path(runs_dir)
    stage = full_report.STAGE
    runs = {(r["agent"], r["item"]): r for r in full_report._read(runs_dir / "runs.jsonl") if r.get("stage") == stage}
    replies = {r["key"]: r for r in full_report._read(runs_dir / "replies.jsonl")
               if r.get("key", "").startswith(f"{stage}|")}
    models = {r["model"] for r in replies.values()}
    if len(models) != 1:
        raise CannotBuild(f"expected saved replies from one model in {runs_dir}, found {sorted(models)}")
    report = full_report.full_report(runs_dir, payment_rows, checkout_rows)
    about = {"stage": stage, "date": min(r["at"] for r in replies.values())[:10], "model": models.pop(),
             "seed": report.seed, "simulated_outcomes": True, "synthetic_cases": True}

    built = []
    for kind, rows, make, amount, threshold in (
            ("payment", payment_rows, _payment_case, "amount", limits.APPROVAL_THRESHOLD_AMOUNT),
            ("checkout", checkout_rows, _checkout_case, "cart_value", limits.DISCOUNT_VALUE_APPROVAL_THRESHOLD)):
        cases = []
        for row in rows:
            item = row[full_report.KEYS[kind]]
            run = runs.get((kind, item))
            if run is None or run.get("status") != "complete":
                raise CannotBuild(f"{item}: no complete saved run")
            cases.append(make(row, run, replies))
        found = report.kinds[kind]
        if found.agent is None:
            raise CannotBuild(f"no {kind} cases in the saved run")
        count = Counter(c["status"] for c in cases)
        blocks = [len(c["guardrail_blocks"]) for c in cases]
        flags = [len(c["approval_flags"]) for c in cases]
        built.append({"summary": {
            "run": about,
            "total": len(cases), "resolved": count["resolved"], "escalated": count["escalated"],
            "unresolved": count["unresolved"], "errored": count["error"], "pending_approval": count["pending_approval"],
            f"{amount}_at_risk": round(sum(c[amount] for c in cases), 2),
            f"{amount}_recovered": round(sum(c[amount] for c in cases if c["status"] == "resolved"), 2),
            "guardrail_activations": sum(blocks), "cases_with_a_guardrail_block": sum(map(bool, blocks)),
            "approval_activations": sum(flags), "cases_requiring_approval": sum(map(bool, flags)),
            "approval_threshold_amount": threshold,
            "strategies": [_strategy(r) for r in (found.agent, *found.baselines)],
            "leakage_breakdown": _breakdown(kind, cases, amount),
        }, "cases": cases})
    return built[0], built[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the dashboard data from the saved full run. No model call.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    rows = live_plan.full_rows()
    payment, checkout = build(args.runs_dir, rows["payment"], rows["checkout"])
    for name, data in (("results.json", payment), ("checkout_results.json", checkout)):
        path = args.out_dir / name
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        summary = data["summary"]
        print(f"Wrote {path}: {summary['resolved']} of {summary['total']} recovered.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CannotBuild as problem:
        sys.exit(f"Nothing was written. {problem}")
