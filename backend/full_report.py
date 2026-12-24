"""
The full-run report (Phase 2): the agent's live runs next to every scripted baseline, on the same cases and seed.

No network and no key. It reads two saved files in the runs folder (`runs.jsonl` and `replies.jsonl`) and runs the
baselines again offline through the real engine (`baselines.run_batch`).

Every figure is marked [live] (the model's own replies) or [simulated] (scripted rules, same executor and seed).
Only COMPLETE agent units are used, and the baselines are run on exactly those cases, so both sides see the same cases.
The report shows totals only: no case id and no message text.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import baseline_rules
import baselines
import evaluate
import live_report
import stats

STAGE = "full-new-1"
SEED = 101
NO_ACTION = "model_ended_turn_without_further_action"
KEYS = {"payment": "transaction_id", "checkout": "session_id"}
STRATEGIES = {"payment": baseline_rules.PAYMENT_STRATEGIES, "checkout": baseline_rules.CHECKOUT_STRATEGIES}

LIMITATIONS = [
    "One run per case: the agent ran each case once, so the interval counts cases, not repeats.",
    "The executor is simulated: the odds of success are invented and depend only on the action (and, for payment, "
    "the cause), so a recovery rate is a comparison between strategies here, never a prediction for real customers.",
    "Discount size does not change the simulated chance of success. A discount over Rs 300 needs approval, so an agent "
    "that offers small discounts can look better than the baselines' 10% discounts without being better.",
    "Recovery means the case ended 'resolved'. A case waiting for approval counts as not recovered.",
    "Contacts are messages and alternative-method offers (payment), or reminders, ads and discounts (checkout). "
    "Retries are not contacts. Contacts per recovered case = all contacts in the group / recovered cases.",
]


def case_metrics(kind: str, case: Any) -> dict[str, Any]:
    """The fixed numbers of one finished case. The same function measures the agent's case and a baseline's case."""
    record = evaluate._record(kind, [case])
    if kind == "payment":
        contacts = record["messages"] + record["alt_offers"]
    else:
        contacts = record["messages"] + record["ads"] + record["discounts"]
    percents = [
        entry["result"]["percent_off"] for entry in getattr(case, "history", [])
        if entry.get("action") == "offer_discount_code" and "percent_off" in (entry.get("result") or {})
    ]
    return {"recovered": bool(record["recovered"]), "waiting": bool(record["waiting"]),
            "escalated": case.status == "escalated", "contacts": contacts, "discount_percents": percents,
            "discount_rupees": record["discount_rupees"], "rupees_recovered": record["rupees_recovered"]}


@dataclass
class Row:
    name: str
    cases: int = 0
    recovered: int = 0
    interval: tuple[float, float] = (0.0, 0.0)
    contacts: int = 0
    escalated: int = 0
    waiting: int = 0
    discount_percents: list[float] = field(default_factory=list)
    discount_rupees: float = 0.0
    cases_offered_discount: int = 0
    rupees_recovered: float = 0.0
    no_action: int = 0
    no_action_after_fail: int = 0
    paired_difference: tuple[float, float, float] | None = None     # agent minus this baseline, with its interval

    @property
    def rate(self) -> float | None:
        return self.recovered / self.cases if self.cases else None

    @property
    def contacts_per_recovered(self) -> float | None:
        return self.contacts / self.recovered if self.recovered else None

    @property
    def average_discount_percent(self) -> float | None:
        return sum(self.discount_percents) / len(self.discount_percents) if self.discount_percents else None

    @property
    def discount_rupees_per_case(self) -> float | None:
        return self.discount_rupees / self.cases if self.cases else None

    @property
    def share_offered_discount(self) -> float:
        return self.cases_offered_discount / self.cases if self.cases else 0.0


@dataclass
class Timing:
    calls: int = 0
    tokens_per_case: float | None = None
    case_seconds_median: float | None = None
    case_seconds_p95: float | None = None
    call_seconds_median: float | None = None
    call_seconds_p95: float | None = None


@dataclass
class KindReport:
    kind: str
    total: int
    complete: int
    agent: Row | None
    baselines: list[Row]
    timing: Timing


@dataclass
class FullReport:
    stage: str
    seed: int
    kinds: dict[str, KindReport]


def _read(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _add(row: Row, m: dict[str, Any]) -> None:
    row.cases += 1
    row.recovered += bool(m["recovered"])
    row.waiting += bool(m["waiting"])
    row.escalated += bool(m["escalated"])
    row.contacts += int(m["contacts"])
    row.discount_percents += list(m["discount_percents"])
    row.discount_rupees += float(m["discount_rupees"])
    row.cases_offered_discount += bool(m["discount_percents"])
    row.rupees_recovered += float(m["rupees_recovered"])


def _finish(row: Row) -> Row:
    if row.cases:
        row.interval = live_report.wilson_interval(row.recovered, row.cases)
    return row


def _timing(replies: list[dict[str, Any]], units: list[str]) -> Timing:
    wanted = set(units)
    last: dict[str, dict[str, Any]] = {}
    for row in replies:
        key = row.get("key", "")
        if key.rsplit("|t", 1)[0] in wanted:
            last[key] = row
    if not last or not units:
        return Timing()
    per_case: dict[str, float] = {}
    tokens = 0
    seconds: list[float] = []
    for key, row in last.items():
        unit = key.rsplit("|t", 1)[0]
        value = float(row.get("seconds") or 0.0)
        seconds.append(value)
        per_case[unit] = per_case.get(unit, 0.0) + value
        tokens += int((row.get("usage") or {}).get("total") or 0)
    case_values = [per_case.get(u, 0.0) for u in units]
    return Timing(len(last), tokens / len(units), stats.percentile(case_values, 50), stats.percentile(case_values, 95),
                  stats.percentile(seconds, 50), stats.percentile(seconds, 95))


def full_report(runs_dir: Path | str, payment_rows: list[dict], checkout_rows: list[dict],
                stage: str = STAGE, seed: int = SEED) -> FullReport:
    runs_dir = Path(runs_dir)
    last: dict[str, dict[str, Any]] = {}
    for row in _read(runs_dir / "runs.jsonl"):
        if row.get("stage") == stage:
            last[row.get("unit", "")] = row
    complete = [r for r in last.values() if r.get("status") == "complete" and r.get("metrics")]
    replies = _read(runs_dir / "replies.jsonl")
    kinds: dict[str, KindReport] = {}
    for kind, rows in (("payment", payment_rows), ("checkout", checkout_rows)):
        mine = {r["item"]: r for r in complete if r.get("agent") == kind}
        agent_row: Row | None = None
        base_rows: list[Row] = []
        if mine:
            agent_row = Row("agent")
            for run in mine.values():
                _add(agent_row, run["metrics"])
                if run.get("close_reason") == NO_ACTION:
                    agent_row.no_action += 1
                    if any(a.get("result_status") in live_report.FAILED_RESULTS for a in run.get("actions") or []):
                        agent_row.no_action_after_fail += 1
            _finish(agent_row)
            chosen = [r for r in rows if r[KEYS[kind]] in mine]
            for strategy in STRATEGIES[kind]:
                base = Row(strategy)
                both = {"11": 0, "10": 0, "01": 0, "00": 0}
                for source, case in zip(chosen, baselines.run_batch(kind, strategy, chosen, seed), strict=True):
                    m = case_metrics(kind, case)
                    _add(base, m)
                    mine_right = bool(mine[source[KEYS[kind]]]["metrics"]["recovered"])
                    both[f"{int(mine_right)}{int(m['recovered'])}"] += 1
                _finish(base)
                # new = the agent, old = the baseline: n10 = only the baseline right, n01 = only the agent right
                base.paired_difference = live_report.paired_difference(
                    both["11"], both["01"], both["10"], both["00"])
                base_rows.append(base)
        units = [r["unit"] for r in mine.values()]
        kinds[kind] = KindReport(kind, len(rows), len(mine), agent_row, base_rows, _timing(replies, units))
    return FullReport(stage, seed, kinds)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _row_lines(row: Row, kind: str, mark: str) -> list[str]:
    low, high = row.interval
    lines = [f"  {row.name} [{mark}]: recovered {row.recovered} of {row.cases} = {_pct(row.rate)} "
             f"(95% interval {_pct(low)} to {_pct(high)})"]
    if row.paired_difference is not None:
        diff, lo, hi = row.paired_difference
        lines.append(f"    agent minus this baseline, same cases: {100 * diff:+.1f} points "
                     f"(95% interval {100 * lo:+.1f} to {100 * hi:+.1f})")
    lines.append(f"    contacts per recovered case: {_num(row.contacts_per_recovered, 2)} ({row.contacts} contacts)")
    lines.append(f"    escalated {row.escalated} of {row.cases} ({_pct(row.escalated / row.cases)}); "
                 f"waiting for approval {row.waiting} of {row.cases} ({_pct(row.waiting / row.cases)})")
    if kind == "checkout":
        lines.append(f"    discounts: cases offered one {_pct(row.share_offered_discount)}; average "
                     f"{_num(row.average_discount_percent)}% per offer; "
                     f"Rs {_num(row.discount_rupees_per_case)} per case")
    return lines


def format_full_report(report: FullReport, *, limits: bool = True, speed: bool = True) -> str:
    lines = [f"Full-run report ({report.stage}, simulation seed {report.seed}).",
             "agent: live model replies, simulated executor. baselines: scripted rules run offline through the same "
             "engine, policy, approval and seed, on exactly the cases the agent completed.", ""]
    for kind in ("payment", "checkout"):
        k = report.kinds[kind]
        lines.append(f"{kind}: {k.complete} of {k.total} cases complete")
        if k.agent is None:
            lines += ["  no complete agent run yet", ""]
            continue
        lines += _row_lines(k.agent, kind, "live")
        for base in k.baselines:
            lines += _row_lines(base, kind, "simulated")
        t = k.timing
        if speed:
            lines.append(
                f"  speed and cost [live]: {t.calls} calls; tokens per case {_num(t.tokens_per_case, 0)}; "
                f"seconds per case median {_num(t.case_seconds_median)}, "
                f"95th percentile {_num(t.case_seconds_p95)}; "
                f"seconds per call median {_num(t.call_seconds_median)}, "
                f"95th percentile {_num(t.call_seconds_p95)}")
        lines.append(f"  turns that ended with no action [live]: {k.agent.no_action} of {k.agent.cases} cases, "
                     f"{k.agent.no_action_after_fail} of them after a failed action")
        lines.append("")
    if limits:
        lines += ["Limits:"] + [f"- {text}" for text in LIMITATIONS]
    return "\n".join(lines).rstrip()
