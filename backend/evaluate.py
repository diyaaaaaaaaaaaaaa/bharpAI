"""
The evaluation report: how well each baseline recovers cases in the SIMULATION. No live model.

DECIDED ON 2026-12-23, BEFORE ANY RESULT EXISTED (a test pins these; do not change them after seeing results):
  main measure    recovery rate. A case waiting for approval counts as NOT recovered. It is shown
                  separately as "waiting for approval".
  main baseline   "retry_once" for payments, "reminder_once" for checkout. Every other baseline is
                  compared with it, batch by batch (same cases, same luck).
  sample          seeds 0..999: 1000 batches of 70 payment cases and 1000 batches of 40 checkout
                  cases. Batch i uses seed i for both the cases and the luck.
  intervals       95%, normal approximation over the batches (see stats.py).
The agent is NOT measured: it needs live Gemini, which is not part of this report.

Run from backend/:  python evaluate.py            (about 10 minutes)
"""
import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import baseline_rules
import baselines
import stats
from checkout_trigger import generate_checkout_batch
from generate_dataset import generate_batch
from limits import classify_cause, discount_value

DECIDED_ON = "2026-12-23"
PRIMARY_MEASURE = (
    "recovery rate: cases resolved / cases. A case waiting for approval is counted as NOT recovered "
    "(it is reported separately as waiting for approval)."
)
SEEDS = 1000
PAYMENT_CASES = 70
CHECKOUT_CASES = 40
CONFIDENCE = 0.95
MAIN_BASELINE = {"payment": "retry_once", "checkout": "reminder_once"}
AGENT_ROW = "not measured (needs live Gemini)"
DEFAULT_OUT = "evaluation_simulated.json"

LIMITATIONS = [
    "Only retry odds depend on the failure cause. Every other action has one fixed chance of working, "
    "whatever the cause or stage.",
    "All odds are invented placeholders, not measured from real payments or customers.",
    "Delay has no effect: retrying after 1 minute or after 60 minutes has the same chance.",
    "Approval is undecided: a case waiting for approval is counted as not recovered. It is neither "
    "approved nor rejected, so the rates for actions that need approval are a floor, not a forecast.",
    "The agent cannot be run here without live Gemini, so it has no measured row.",
    "Discount size does not change the chance of success, so a 1% and a 15% discount look the same.",
    "Trying more actions always looks good, because annoying the customer has no cost here.",
]

_KINDS = ("payment", "checkout")
_COUNTERS = ("recovered", "waiting", "rupees_recovered", "messages", "retries", "alt_offers", "ads",
             "discounts", "discount_rupees", "actions")


def git_state() -> tuple[str, list[str]]:
    """(commit the code was run at, files with uncommitted changes). ("unknown", []) if git is missing."""
    here = str(Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown", []
    return commit, sorted(line[3:] for line in status.splitlines() if line[3:])


# ---- running --------------------------------------------------------------------------------------------

def _group_of(kind: str, case: Any) -> str:
    if kind == "payment":
        return classify_cause(case.transaction.gateway_response)
    stage = case.session.drop_off_stage
    return stage if stage in baseline_rules.CHECKOUT_STAGES else "unknown"


def _record(kind: str, cases: list[Any]) -> dict[str, Any]:
    record: dict[str, Any] = {"cases": len(cases), **{name: 0 for name in _COUNTERS}, "groups": {}}
    record["rupees_recovered"] = 0.0
    record["discount_rupees"] = 0.0
    for case in cases:
        group = record["groups"].setdefault(_group_of(kind, case), {"cases": 0, "recovered": 0, "waiting": 0})
        group["cases"] += 1
        resolved = case.status == "resolved"
        waiting = case.status == "pending_approval"
        record["recovered"] += resolved
        record["waiting"] += waiting
        group["recovered"] += resolved
        group["waiting"] += waiting
        if kind == "payment":
            if resolved:
                record["rupees_recovered"] += case.transaction.amount
            record["messages"] += case.messages_sent
            record["retries"] += case.attempts_made
            record["alt_offers"] += case.alt_method_offers
            record["actions"] += case.messages_sent + case.attempts_made + case.alt_method_offers
        else:
            if resolved:
                record["rupees_recovered"] += case.session.cart_value
            record["messages"] += case.reminders_sent
            record["ads"] += case.ads_sent
            record["discounts"] += case.discounts_offered
            for entry in case.history:
                # a discount held for approval is in the history too, but it never ran and gave nothing
                if entry["action"] == "offer_discount_code" and "percent_off" in entry["result"]:
                    record["discount_rupees"] += float(
                        discount_value(case.session.cart_value, entry["result"]["percent_off"]))
            record["actions"] += case.reminders_sent + case.ads_sent + case.discounts_offered
    return record


def collect(
    seeds: Iterable[int],
    payment_cases: int = PAYMENT_CASES,
    checkout_cases: int = CHECKOUT_CASES,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Run every baseline on batch `seed` for every seed. raw[kind][strategy][i] is the record of the i-th seed."""
    seeds = list(seeds)
    raw: dict[str, dict[str, list[dict[str, Any]]]] = {
        "payment": {s: [] for s in baseline_rules.PAYMENT_STRATEGIES},
        "checkout": {s: [] for s in baseline_rules.CHECKOUT_STRATEGIES},
    }
    for index, seed in enumerate(seeds):
        batches = {
            "payment": generate_batch(payment_cases, seed=seed),
            "checkout": generate_checkout_batch(checkout_cases, seed=seed),
        }
        for kind in _KINDS:
            for strategy in raw[kind]:
                cases = baselines.run_batch(kind, strategy, batches[kind], seed)
                raw[kind][strategy].append(_record(kind, cases))
        if progress:
            progress(index + 1, len(seeds))
    return raw


# ---- summarising ----------------------------------------------------------------------------------------

def _pct(triple: tuple[float, float, float]) -> dict[str, float]:
    """A rate interval in percent, clipped to 0-100 (the normal interval can poke past the ends)."""
    rate, low, high = triple
    return {"mean": 100 * rate, "low": max(0.0, 100 * low), "high": min(100.0, 100 * high)}


def _mean_ci(values: Sequence[float]) -> dict[str, float]:
    centre, low, high = stats.mean_ci(values)
    return {"mean": centre, "low": low, "high": high}


def summarize(raw: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for kind in _KINDS:
        main = MAIN_BASELINE[kind]
        main_rates = [r["recovered"] / r["cases"] for r in raw[kind][main]]
        results[kind] = {}
        for strategy, records in raw[kind].items():
            cases = [r["cases"] for r in records]
            rates = [r["recovered"] / r["cases"] for r in records]
            recovered_total = sum(r["recovered"] for r in records)
            row: dict[str, Any] = {
                "is_main_baseline": strategy == main,
                "cases_total": sum(cases),
                "recovery_rate": _pct(stats.ratio_ci([r["recovered"] for r in records], cases)),
                "batch_spread": {
                    "sd": 100 * stats.sample_sd(rates),
                    "p2_5": 100 * stats.percentile(rates, 2.5),
                    "p97_5": 100 * stats.percentile(rates, 97.5),
                },
                "waiting_rate": _pct(stats.ratio_ci([r["waiting"] for r in records], cases)),
                "paired_diff_vs_main": None,
                "rupees_recovered_per_batch": _mean_ci([r["rupees_recovered"] for r in records]),
                "per_batch": {
                    name: stats.mean([r[name] for r in records])
                    for name in ("messages", "retries", "alt_offers", "ads", "discounts", "discount_rupees", "actions")
                },
                "actions_per_recovered_case": (
                    sum(r["actions"] for r in records) / recovered_total if recovered_total else None
                ),
                "by_group": {},
            }
            if strategy != main:
                diff = stats.paired_diff_ci(rates, main_rates)
                row["paired_diff_vs_main"] = {"mean": 100 * diff[0], "low": 100 * diff[1], "high": 100 * diff[2]}
            names = sorted({g for r in records for g in r["groups"]})
            for name in names:
                ns = [r["groups"].get(name, {}).get("cases", 0) for r in records]
                row["by_group"][name] = {
                    "cases": sum(ns),
                    "recovery_rate": _pct(stats.ratio_ci(
                        [r["groups"].get(name, {}).get("recovered", 0) for r in records], ns)),
                    "waiting_rate": _pct(stats.ratio_ci(
                        [r["groups"].get(name, {}).get("waiting", 0) for r in records], ns)),
                }
            results[kind][strategy] = row
    return results


def build_report(
    raw: dict[str, dict[str, list[dict[str, Any]]]],
    seeds: Sequence[int],
    command: str,
    today: str | None = None,
) -> dict[str, Any]:
    seeds = list(seeds)
    commit, changed = git_state()
    cases_per_batch = {kind: raw[kind][MAIN_BASELINE[kind]][0]["cases"] for kind in _KINDS}
    return {
        "meta": {
            "date": today or date.today().isoformat(),
            "decided_on": DECIDED_ON,
            "commit": commit,
            "uncommitted_changes": changed,
            "seeds": {"first": seeds[0], "last": seeds[-1], "count": len(seeds)},
            "cases_per_batch": cases_per_batch,
            "command": command,
            "confidence_level": CONFIDENCE,
            "interval_method": "normal approximation over batches (mean +/- 1.96 standard errors); "
                               "rates clipped to 0-100",
            "primary_measure": PRIMARY_MEASURE,
            "main_baseline": MAIN_BASELINE,
            "data": "simulated (no live model)",
            "baseline_rules_date": baseline_rules.RULES_DATE,
            "baseline_rules_fingerprint": baseline_rules.rules_fingerprint(),
            "units": "rates and differences are in percent / percentage points; money in rupees",
        },
        "agent": {"payment": AGENT_ROW, "checkout": AGENT_ROW},
        "results": summarize(raw),
        "limitations": LIMITATIONS,
    }


# ---- showing ---------------------------------------------------------------------------------------------

def _ci(t: dict[str, float], digits: int = 1) -> str:
    return f"{t['mean']:.{digits}f} [{t['low']:.{digits}f}, {t['high']:.{digits}f}]"


def _signed_ci(t: dict[str, float]) -> str:
    return f"{t['mean']:+.1f} [{t['low']:+.1f}, {t['high']:+.1f}]"


def _grid(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=True)]
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip(),
           "  ".join("-" * w for w in widths)]
    out += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    return out


def render_table(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        "BharpAI simulated evaluation report",
        f"Date {meta['date']}   commit {meta['commit']}"
        + (f" (+{len(meta['uncommitted_changes'])} uncommitted files)" if meta["uncommitted_changes"] else ""),
        f"Seeds {meta['seeds']['first']}-{meta['seeds']['last']} ({meta['seeds']['count']} batches); "
        f"{meta['cases_per_batch']['payment']} payment and {meta['cases_per_batch']['checkout']} checkout "
        f"cases per batch; {int(meta['confidence_level'] * 100)}% intervals",
        f"Command: {meta['command']}",
        f"Main measure: {meta['primary_measure']}",
        "Data: SIMULATED (invented odds, no live model). Rates and differences are in percent / points.",
        "",
        "Note: a narrow interval means many simulated runs, not real-world certainty. The 'single batch' "
        "column shows how much one batch of cases varies; the interval is only for the average over all batches.",
    ]
    for kind in _KINDS:
        main = MAIN_BASELINE[kind]
        rows = report["results"][kind]
        size = meta["cases_per_batch"][kind]
        lines += ["", "=" * 100, f"{kind.upper()}  ({size} cases per batch; main baseline: {main})", "=" * 100, ""]
        lines.append("Recovery (waiting for approval counts as NOT recovered)")
        grid = []
        for name, row in rows.items():
            diff = row["paired_diff_vs_main"]
            grid.append([
                name + (" *" if row["is_main_baseline"] else ""),
                _ci(row["recovery_rate"]),
                _spread(row["batch_spread"]),
                "(main baseline)" if diff is None else _signed_ci(diff),
                _ci(row["waiting_rate"]),
            ])
        grid.append(["agent", report["agent"][kind], "", "", ""])
        lines += _grid(
            ["strategy", "recovered % [95% CI]", "single batch: SD; 2.5-97.5%",
             f"diff vs {main}, points [95% CI]", "waiting for approval % [95% CI]"], grid)
        lines += ["  * main baseline", ""]

        lines.append("Activity per batch (average) and money")
        if kind == "payment":
            headers = ["strategy", "Rs recovered [95% CI]", "messages", "retries", "alt offers",
                       "actions / recovered case"]
            grid = [[n, _money_ci(r),
                     f"{r['per_batch']['messages']:.1f}", f"{r['per_batch']['retries']:.1f}",
                     f"{r['per_batch']['alt_offers']:.1f}", _per_case(r)] for n, r in rows.items()]
        else:
            headers = ["strategy", "Rs recovered [95% CI]", "reminders", "ads", "discounts", "Rs discount given",
                       "actions / recovered case"]
            grid = [[n, _money_ci(r),
                     f"{r['per_batch']['messages']:.1f}", f"{r['per_batch']['ads']:.1f}",
                     f"{r['per_batch']['discounts']:.1f}", f"{r['per_batch']['discount_rupees']:,.0f}",
                     _per_case(r)] for n, r in rows.items()]
        grid.append(["agent", report["agent"][kind]] + [""] * (len(headers) - 2))
        lines += _grid(headers, grid)

        by = "failure cause" if kind == "payment" else "drop-off stage"
        lines += ["", f"By {by}: recovered % (waiting for approval %); cases over all batches in the header"]
        groups = sorted(rows[main]["by_group"])
        headers = ["strategy"] + [f"{g} (n={rows[main]['by_group'][g]['cases']})" for g in groups]
        grid = []
        for name, row in rows.items():
            cells = [name]
            for g in groups:
                cell = row["by_group"].get(g)
                cells.append("-" if cell is None else
                             f"{cell['recovery_rate']['mean']:.1f} ({cell['waiting_rate']['mean']:.1f})")
            grid.append(cells)
        grid.append(["agent"] + ["n/m"] * len(groups))
        lines += _grid(headers, grid)
        lines.append("  n/m = " + AGENT_ROW)
    lines += ["", "=" * 100, "What this simulation cannot show", "=" * 100]
    lines += [f"  - {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def _spread(t: dict[str, float]) -> str:
    return f"SD {t['sd']:.1f}; {t['p2_5']:.1f}-{t['p97_5']:.1f}"


def _money_ci(row: dict[str, Any]) -> str:
    t = row["rupees_recovered_per_batch"]
    return f"{t['mean']:,.0f} [{t['low']:,.0f}, {t['high']:,.0f}]"


def _per_case(row: dict[str, Any]) -> str:
    value = row["actions_per_recovered_case"]
    return "none recovered" if value is None else f"{value:.2f}"


# ---- command line ----------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulated evaluation of every baseline (no live model).")
    parser.add_argument("--seeds", type=int, default=SEEDS, help=f"number of batches, seeds 0..N-1 (default {SEEDS})")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"JSON file to write (default {DEFAULT_OUT})")
    args = parser.parse_args(argv)
    if args.seeds < stats.MIN_BATCHES:
        parser.error(f"--seeds must be at least {stats.MIN_BATCHES} for a normal interval")

    def progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            print(f"  ... {done}/{total} batches", file=sys.stderr, flush=True)

    seeds = range(args.seeds)
    raw = collect(seeds, PAYMENT_CASES, CHECKOUT_CASES, progress=progress)
    command = f"python evaluate.py --seeds {args.seeds} --out {args.out}"
    report = build_report(raw, seeds, command)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(render_table(report))
    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
