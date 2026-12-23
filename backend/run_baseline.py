"""
The "dumb" baseline the PRD promises to compare against: no diagnosis, just retry every failed
payment once. It now runs through the real engine (policy, approval, caps), with the seeded
simulation, as the "retry_once" baseline in baselines.py. There is no second "retry once"
implementation. The rules of every baseline are in baseline_rules.py.

Run with: python run_baseline.py
"""
import json
import os

import baselines

RUNS = 20      # seeds 0..19: the same batch, a different (but repeatable) luck each time


def retry_once_runs(transactions):
    return [baselines.resolved_count("payment", "retry_once", transactions, seed) for seed in range(RUNS)]


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "data", "sample_transactions.json")
    with open(data_path) as f:
        transactions = json.load(f)

    results = retry_once_runs(transactions)
    avg_resolved = sum(results) / RUNS
    total = len(transactions)

    print(f"Baseline 'retry once' (through the real engine) over {RUNS} seeds on {total} cases:")
    print(f"Average resolved: {avg_resolved:.1f} ({avg_resolved/total:.0%})")
    print(f"Range across runs: {min(results)}-{max(results)} resolved")
    print("\nCases over the approval amount wait for a human and are not counted as resolved.")
