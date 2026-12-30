"""
Entry point for the sample payments.

    python main.py                       save them in the database as cases. The worker (worker.py) then runs them.
                                         Saving the same samples again creates nothing new. Gemini is not called here
    python main.py --without-database    the older way: run them all at once, without waiting before a retry

The rest of this text is about the older way. It runs the payment agent (payment_agent.py) on the sample batch.
Exact failure codes need no Gemini key. Messy messages need one: without
it they end as "error", with the reason, and no action runs on them.
Writes two output files:
  - audit_log.jsonl  -- every decision, one line per event
  - results.json     -- final structured results, one entry per case,
                         used by api.py to serve the dashboard without
                         re-running any LLM calls
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from dotenv import load_dotenv
from google import genai

import baselines
import trail
from audit_log import log_event
from limits import UNKNOWN_CAUSE, classify_cause, retry_limit_for
from models import RecoveryCase, Transaction
from payment_agent import run_case
from policy_engine import APPROVAL_THRESHOLD_AMOUNT

load_dotenv()

# The clean, named root causes generate_dataset.py actually draws from
# (excluding "ambiguous_error", which isn't a real gateway_response
# value -- it's the label for the deliberately-messy raw strings). Any
# gateway_response that isn't one of these known causes gets bucketed
# as "ambiguous_error" for reporting, same normalization
# generate_dataset.py's own sanity-check counter already does.
# The matching rule is shared with the retry policy (limits.classify_cause), so the reports and
# the policy always agree on what counts as a known cause.


def _leakage_category(gateway_response: str) -> str:
    cause = classify_cause(gateway_response)
    return "ambiguous_error" if cause == UNKNOWN_CAUSE else cause


def run_one_case(client, case: RecoveryCase) -> None:
    """Run one case. If it fails, mark it "error" and save a SAFE error type, never the raw text."""
    try:
        run_case(client, case)
        print(f"--- Final status: {case.status}{f' ({case.close_reason})' if case.close_reason else ''} ---")
    except Exception as e:
        # run_case already saves a Gemini failure on the case. This is for anything else:
        # one bad case must not take down the whole batch -- log it honestly and move on.
        if case.status == "open":       # (a recovered or held case keeps its status)
            case.status = "error"
        error_type = trail.add_error(case, e)
        log_event(case.transaction.transaction_id, "case_error", {"error_type": error_type})
        print(f"--- FAILED: {error_type} ---")


def case_record(r: RecoveryCase) -> dict:
    """One case as saved in results.json."""
    return {
        "transaction_id": r.transaction.transaction_id,
        "customer_id": r.transaction.customer_id,
        "customer_name": r.transaction.customer_name,
        "payment_method": r.transaction.payment_method,
        "created_at": r.transaction.created_at,
        "amount": r.transaction.amount,
        "gateway_response": r.transaction.gateway_response,
        "status": r.status,
        "close_reason": r.close_reason,
        "attempts_made": r.attempts_made,
        "messages_sent": r.messages_sent,
        # How many retries this case's cause allows (limits.py). The dashboard shows attempts/limit.
        "retry_limit": retry_limit_for(r.transaction.gateway_response),
        "history": r.history,
        "guardrail_blocks": r.guardrail_blocks,
        "approval_flags": r.approval_flags,
        "pending_action": r.pending_action,
        "trail": r.trail,
    }


def _samples() -> list[dict]:
    with open(os.path.join(os.path.dirname(__file__), "data", "sample_transactions.json"), encoding="utf-8") as f:
        return json.load(f)


def save_samples(store, raw_transactions: list[dict]) -> dict[str, int]:
    """Save each payment as a case. Returns how many were new, already there, or refused."""
    from case_runner import receive  # here, so that the older way needs no database code
    from case_store import CaseRefused, DifferentContent

    counts = {"new": 0, "already saved": 0, "refused": 0}
    for raw in raw_transactions:
        fields: dict[str, Any] = {"amount": None, **raw}
        try:
            _, new = receive(store, RecoveryCase(Transaction(**fields)), "sample")
            counts["new" if new else "already saved"] += 1
        except (CaseRefused, DifferentContent) as problem:
            counts["refused"] += 1
            print(f"{raw.get('transaction_id')}: {problem}")
    return counts


def save_to_database() -> int:
    from case_store import CaseStore, DatabaseNotSetUp, connect

    try:
        store = CaseStore(connect())
        store.check()
    except DatabaseNotSetUp as problem:
        print(problem)
        return 1
    counts = save_samples(store, _samples())
    print("Sample payments: " + ", ".join(f"{n} {name}" for name, n in counts.items()) + ".")
    print("Now run: python worker.py")
    return 0


def run_without_database():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "No GEMINI_API_KEY found. Exact failure codes still run on rules. "
            "Messy messages cannot be read: they end as an error and no action runs on them."
        )
    client = genai.Client(api_key=api_key) if api_key else None

    raw_transactions = _samples()

    results = []
    for raw in raw_transactions:
        txn = Transaction(**raw)
        case = RecoveryCase(transaction=txn)
        print(f"\n=== Processing {txn.transaction_id} ({txn.gateway_response}) ===")
        run_one_case(client, case)
        results.append(case)

    resolved = sum(1 for c in results if c.status == "resolved")
    escalated = sum(1 for c in results if c.status == "escalated")
    unresolved = sum(1 for c in results if c.status == "unresolved")
    errored = sum(1 for c in results if c.status == "error")
    pending_approval = sum(1 for c in results if c.status == "pending_approval")
    total = len(results)

    # Guardrail activations -- every time the PolicyEngine blocked a
    # proposed action, across the whole batch. Shown in the
    # dashboard's "Blocked by policy" panel.
    guardrail_activations = sum(len(c.guardrail_blocks) for c in results)
    cases_with_a_block = sum(1 for c in results if c.guardrail_blocks)

    # Approval-tiering activations -- every money-moving action flagged
    # because the transaction amount exceeded the policy threshold (see
    # policy_engine.APPROVAL_THRESHOLD_AMOUNT). Same pattern as the
    # guardrail count above, kept as its own metric since it's a
    # separate axis: policy allowed the action, but it was held for a
    # person and did not run.
    approval_activations = sum(len(c.approval_flags) for c in results)
    cases_requiring_approval = sum(1 for c in results if c.approval_flags)

    print("\n\n=== BATCH SUMMARY ===")
    print(f"Total cases:      {total}")
    print(f"Resolved:         {resolved} ({resolved/total:.0%})")
    print(f"Escalated:        {escalated} ({escalated/total:.0%})")
    print(f"Unresolved:       {unresolved} ({unresolved/total:.0%})")
    if pending_approval:
        print(f"Awaiting approval: {pending_approval} ({pending_approval/total:.0%}) -- stopped before running")
    if errored:
        print(f"API errors:       {errored} ({errored/total:.0%}) -- the reason is saved on each case")
    print(f"Guardrail blocks: {guardrail_activations} (across {cases_with_a_block} case(s))")
    print(
        f"Approval flags:   {approval_activations} "
        f"(across {cases_requiring_approval} case(s), amount > ₹{APPROVAL_THRESHOLD_AMOUNT:,})"
    )

    # Baseline comparison, computed on the exact same batch, averaged
    # over several seeds since it's a random simulation.
    baseline_runs = [
        baselines.resolved_count("payment", "retry_once", raw_transactions, seed) for seed in range(20)
    ]
    baseline_avg = sum(baseline_runs) / len(baseline_runs)

    print(f"\nNaive retry-only baseline on same batch: {baseline_avg:.1f}/{total} ({baseline_avg/total:.0%})")
    print(f"BharpAI resolved rate:                   {resolved}/{total} ({resolved/total:.0%})")

    # Money-at-risk / recovered totals -- headline numbers for
    # the dashboard.
    at_risk_amount = sum(r.transaction.amount for r in results)
    recovered_amount = sum(r.transaction.amount for r in results if r.status == "resolved")

    print(f"\n₹ at risk:     {at_risk_amount:,.2f}")
    print(f"₹ recovered:   {recovered_amount:,.2f} ({recovered_amount/at_risk_amount:.0%})")

    # Revenue leakage category breakdown -- same data you already have
    # per case, just grouped by root cause instead of left flat. Lets
    # the dashboard show *where* the money at risk actually
    # concentrates, not just the aggregate total.
    breakdown: defaultdict[str, dict[str, float]] = defaultdict(
        lambda: {"total": 0, "resolved": 0, "amount_at_risk": 0.0, "amount_recovered": 0.0}
    )
    for r in results:
        cat = _leakage_category(r.transaction.gateway_response)
        b = breakdown[cat]
        b["total"] += 1
        b["amount_at_risk"] += r.transaction.amount
        if r.status == "resolved":
            b["resolved"] += 1
            b["amount_recovered"] += r.transaction.amount

    leakage_breakdown = [
        {
            "category": cat,
            "total": vals["total"],
            "resolved": vals["resolved"],
            "recovery_rate": (vals["resolved"] / vals["total"]) if vals["total"] else 0.0,
            "amount_at_risk": round(vals["amount_at_risk"], 2),
            "amount_recovered": round(vals["amount_recovered"], 2),
        }
        for cat, vals in sorted(breakdown.items(), key=lambda kv: -kv[1]["amount_at_risk"])
    ]

    print("\nLeakage category breakdown:")
    for row in leakage_breakdown:
        print(
            f"  {row['category']:<20} {row['total']:>3} cases  "
            f"{row['resolved']:>3} resolved ({row['recovery_rate']:.0%})  "
            f"₹{row['amount_at_risk']:,.0f} at risk"
        )

    # Write structured results for the dashboard/API to read -- this
    # is what api.py serves, so the dashboard never needs to re-call the LLM.
    output = {
        "summary": {
            "total": total,
            "resolved": resolved,
            "escalated": escalated,
            "unresolved": unresolved,
            "errored": errored,
            "pending_approval": pending_approval,
            "amount_at_risk": at_risk_amount,
            "amount_recovered": recovered_amount,
            "baseline_avg_resolved": baseline_avg,
            "guardrail_activations": guardrail_activations,
            "cases_with_a_guardrail_block": cases_with_a_block,
            "approval_activations": approval_activations,
            "cases_requiring_approval": cases_requiring_approval,
            "approval_threshold_amount": APPROVAL_THRESHOLD_AMOUNT,
            "leakage_breakdown": leakage_breakdown,
        },
        "cases": [case_record(r) for r in results],
    }
    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {results_path} for the dashboard/API to serve.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The sample payments.")
    parser.add_argument("--without-database", action="store_true",
                        help="run them at once, and overwrite the saved dashboard results")
    if parser.parse_args(argv).without_database:
        run_without_database()
        return 0
    return save_to_database()


if __name__ == "__main__":
    sys.exit(main())
