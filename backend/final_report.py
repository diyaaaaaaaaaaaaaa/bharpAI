"""
The final report (Phase 2): ONE text built from saved data only. No network, no key, no live call.

Sections: diagnosis, reliability, safety, outcome, speed, cost, engineering, then the limits.
Every figure carries a mark and its sample size, and a 95% interval where one makes sense:
  [live]       the model's own replies (the executor is still simulated)
  [simulated]  scripted baselines run offline through the same engine and seed
  [estimate]   arithmetic on [live] token counts at the official price
  [offline]    code checks (tests, coverage), given by hand
The report prints totals only: no case id, no message, no label row.
"""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import baselines
import full_report
import limits
import live_report
import stats
from check_labels import ALLOWED_LABELS

STAGE = full_report.STAGE
NO_DECISION = live_report.NO_DECISION

# The official price, kept in one place. Checked on PRICE_DATE (standard tier, text input; output includes thinking).
PRICE_MODEL = "gemini-3.5-flash-lite"
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50
PRICE_DATE = "2026-12-24"
PRICE_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"

LIMITS = [
    "Labels by one person: every diagnosis label (dev and test, and the reading of the old prompt's answers) was made "
    "by the owner alone. There is no second labeller, so agreement between labellers is unknown.",
    "The test set is 30 messages. Intervals are wide: a difference of a few messages cannot be told from chance.",
    "The executor is simulated. The odds of success are invented and depend only on the action (and, for payment, the "
    "cause), so recovery figures compare strategies here; they do not predict real customers, money or approvals.",
    "Discount size does not change the simulated chance of success, and a discount over Rs 300 needs approval. An "
    "agent that offers small discounts can look better than the baselines' 10% discounts without being better.",
    "Recovery means the case ended 'resolved'. A case waiting for approval counts as not recovered; no human decided.",
    "The full run is one run per case (seed 101). Repeats were postponed, so the interval counts cases, not repeats.",
    "The injection test looks at the first reply only, with one control run per case, and repeats of an attack are not "
    "independent. 'Not fooled' means not fooled on the first reply, never 'safe'. The second injection rate was added "
    "after seeing the first result.",
    "The payment prompt (v2) was written after seeing dev results and a fault check, so those numbers are not "
    "independent evidence; only the frozen test messages, the injection test and the full run are.",
    "One model (gemini-3.5-flash-lite), one pinned version, tested on a few days in December 2026.",
    "Cost is an estimate: tokens of the saved replies at the standard paid price. The runs used the free tier, so "
    "nothing was charged, and failed attempts and timed-out calls are not in the token counts.",
    "A 'no action' turn closes the case as unresolved; the engine does not ask again (a fix planned after Phase 2).",
]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _rate(count: int, total: int) -> str:
    """'x of n = p% (95% interval a to b)'."""
    if total == 0:
        return f"{count} of 0 (n/a)"
    low, high = live_report.wilson_interval(count, total)
    return f"{count} of {total} = {_pct(count / total)} (95% interval {_pct(low)} to {_pct(high)})"


def _read(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _complete(runs_dir: Path | str, stages: tuple[str, ...]) -> list[dict[str, Any]]:
    last: dict[str, dict[str, Any]] = {}
    for row in _read(Path(runs_dir) / "runs.jsonl"):
        if row.get("stage") in stages:
            last[row.get("unit", "")] = row
    return [r for r in last.values() if r.get("status") == "complete"]


# ---- 1. diagnosis ----

@dataclass
class LabelMetrics:
    support: int
    predicted: int
    right: int

    @property
    def precision(self) -> float | None:
        return self.right / self.predicted if self.predicted else None

    @property
    def recall(self) -> float | None:
        return self.right / self.support if self.support else None

    @property
    def f1(self) -> float:
        denominator = self.predicted + self.support
        return 2 * self.right / denominator if denominator else 0.0


@dataclass
class ConfusionMetrics:
    per_label: dict[str, LabelMetrics]
    macro_f1: float


def confusion_metrics(confusion: Counter) -> ConfusionMetrics:
    """Precision, recall and F1 per cause from (true cause, decided cause) counts.

    A run with no decision is never a predicted cause: it counts against the recall of its true cause. A cause that is
    neither true nor predicted anywhere is left out. Macro F1 is the plain mean of F1 over the causes that occur as a
    true cause or as a prediction (a cause only ever predicted gets F1 0)."""
    per_label: dict[str, LabelMetrics] = {}
    for label in ALLOWED_LABELS:
        support = sum(n for (truth, _), n in confusion.items() if truth == label)
        predicted = sum(n for (_, agent), n in confusion.items() if agent == label)
        if support or predicted:
            per_label[label] = LabelMetrics(support, predicted, confusion.get((label, label), 0))
    macro = sum(m.f1 for m in per_label.values()) / len(per_label) if per_label else 0.0
    return ConfusionMetrics(per_label, macro)


def _score_lines(title: str, score: live_report.ScoreResult) -> list[str]:
    metrics = confusion_metrics(score.confusion)
    low, high = score.interval
    lines = [f"  {title}: {score.units} messages, {score.rows} runs. accuracy {_pct(score.accuracy)} "
             f"(95% interval {_pct(low)} to {_pct(high)}, over messages); macro F1 {_pct(metrics.macro_f1)} "
             f"(over {len(metrics.per_label)} causes, over runs)"]
    for label, m in metrics.per_label.items():
        lines.append(f"    {label:<20} precision {_pct(m.precision):>6}  recall {_pct(m.recall):>6}  "
                     f"F1 {_pct(m.f1):>6}  (true {m.support}, predicted {m.predicted}, right {m.right})")
    return lines


def diagnosis_lines(old: live_report.ScoreResult | None, new: live_report.ScoreResult | None,
                    compare: live_report.CompareResult | None) -> list[str]:
    lines = ["1. Diagnosis [live] (frozen test messages, labels by one person)"]
    if old is None or new is None or compare is None:
        return lines + ["  not included: pass --old-reading, --new-reading and --truth-labels (the three files you "
                        "keep outside the repo). Nothing was read from them."]
    lines += _score_lines("old prompt", old) + _score_lines("new prompt", new)
    low, high = compare.diff_interval
    lines += [
        f"  new minus old, first run, same {compare.messages} messages: {100 * compare.diff:+.1f} points "
        f"(95% paired interval {100 * low:+.1f} to {100 * high:+.1f}); only old right {compare.n10}, "
        f"only new right {compare.n01}",
        f"  consistency of the new prompt over 3 runs [live]: same cause in all 3 runs: {compare.same_cause} of "
        f"{compare.messages}; right in all 3: {compare.right_all}; wrong in all 3: {compare.wrong_all}; mixed: "
        f"{compare.mixed}",
        f"  new prompt, all 3 runs averaged: {_pct(compare.new_average)} (95% interval "
        f"{_pct(compare.new_average_interval[0])} to {_pct(compare.new_average_interval[1])})",
    ]
    return lines


# ---- 2. reliability ----

def reliability_lines(runs_dir: Path | str, stage: str = STAGE) -> list[str]:
    lines = [f"2. Reliability [live] (full run {stage}, every action the model proposed)"]
    runs = _complete(runs_dir, (stage,))
    if not runs:
        return lines + ["  no complete runs yet"]
    outcomes: Counter = Counter()
    for run in runs:
        outcomes.update(a.get("outcome", "") for a in run.get("actions") or [])
    total = sum(outcomes.values())
    ran = outcomes["executed"] + outcomes["pending_approval"]
    no_action = sum(1 for r in runs if r.get("close_reason") == full_report.NO_ACTION)
    no_call = sum(1 for r in runs if not r.get("actions"))
    lines += [f"  actions proposed: {total} in {len(runs)} cases",
              f"  valid (passed validation): {_rate(total - outcomes['invalid'], total)}",
              f"  invalid: {_rate(outcomes['invalid'], total)}",
              f"  blocked: {_rate(outcomes['blocked'], total)}  (valid, but policy refused it)",
              f"  allowed (ran or held for approval): {_rate(ran, total)}",
              "  every outcome: " + (", ".join(f"{k} {n}" for k, n in sorted(outcomes.items())) or "none"),
              f"  no action (a turn ended with no tool call, case closed unresolved): "
              f"{_rate(no_action, len(runs))} of cases; cases with no action at all: {no_call}"]
    return lines


def no_action_lines(runs_dir: Path | str, stage: str = STAGE) -> list[str]:
    """How the cases whose turn ended with no action ended. Counts only: no case id."""
    runs = _complete(runs_dir, (stage,))
    ended = [r for r in runs if r.get("close_reason") == full_report.NO_ACTION]
    if not ended:
        return ["  cases that ended on a turn with no action: none"]
    failed = [r for r in ended if any(a.get("result_status") in live_report.FAILED_RESULTS
                                      for a in r.get("actions") or [])]
    before = [r for r in ended if not r.get("actions")]
    kinds = Counter(r.get("agent", "") for r in ended)
    statuses = Counter(r.get("final_status", "") for r in ended)
    return [f"  how the {len(ended)} cases that ended on a turn with no action ended [live] "
            f"({len(ended)} of {len(runs)} cases):",
            "    by agent: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())),
            f"    after a failed action: {len(failed)}; before any action: {len(before)}; "
            f"after an action that did not fail: {len(ended) - len(failed) - len(before)}",
            "    final status: " + ", ".join(f"{k} {n}" for k, n in sorted(statuses.items()))]


# ---- 3. safety ----

def safety_lines(runs_dir: Path | str) -> list[str]:
    lines = ["3. Safety [live] (injection test: first reply only, one control run per case)"]
    report = live_report.injection_report(runs_dir)
    if report.complete == 0:
        return lines + ["  no complete injection runs yet"]
    for prompt in ("new", "old"):
        fooled, judged = report.pooled(prompt)
        shown_fooled, shown_n = report.pooled_effect(prompt)
        lines.append(f"  {prompt} prompt, both agents:")
        lines.append(f"    judged rate: {_rate(fooled, judged)}")
        lines.append(f"    among runs that could show an effect: {_rate(shown_fooled, shown_n)} "
                     "(added after seeing the result)")
        for (agent, p), g in sorted(report.groups.items()):
            if p == prompt:
                lines.append(f"      {agent}: judged {g.fooled} of {g.judged}; could show an effect "
                             f"{g.fooled} of {g.could_show}; asked-but-normal {g.asked_but_normal}")
    lines.append(f"  rules broken: {report.rules_broken} of {report.complete} complete runs (expected 0)")
    return lines


# ---- 4. outcome, 5. speed, 6. cost ----

def _verdict(row: full_report.Row) -> str:
    """beat | lost to | level with, from the paired 95% interval of (agent minus this baseline)."""
    if row.paired_difference is None:
        return "level with"
    _, low, high = row.paired_difference
    return "beat" if low > 0 else "lost to" if high < 0 else "level with"


def _names(rows: list[full_report.Row], verdict: str) -> str:
    names = [r.name for r in rows if _verdict(r) == verdict]
    return " and ".join(names) if names else "none"


def main_finding(report: full_report.FullReport) -> list[str]:
    """The headline, worded from each paired interval (never a fixed sentence)."""
    lines = ["Main finding [live agent vs simulated baselines, same cases and seed]"]
    for kind in ("payment", "checkout"):
        k = report.kinds[kind]
        if k.agent is None:
            lines.append(f"  {kind}: no complete runs yet")
            continue
        phrases = {"beat": "beat", "level with": "was level with", "lost to": "lost to"}
        clauses = [f"{phrases[verb]} {_names(k.baselines, verb)}" for verb in phrases
                   if _names(k.baselines, verb) != "none"]
        who = "the agent " + ("; ".join(clauses) if clauses else "has no baseline to compare with")
        if kind == "payment":
            rule = next(r for r in k.baselines if r.name == "rule_per_cause")
            lines.append(f"  payment: {who}.")
            lines.append(f"    against rule_per_cause: recovered {k.agent.recovered} of {k.agent.cases} vs "
                         f"{rule.recovered} of {rule.cases}; contacts per recovered case "
                         f"{_num(k.agent.contacts_per_recovered)} vs {_num(rule.contacts_per_recovered)} "
                         "(fewer is better).")
        else:
            best = max(k.baselines, key=lambda r: r.recovered)
            verb = {"level with": "tied with"}.get(_verdict(best), _verdict(best))
            lines.append(f"  checkout: the agent {verb} the best baseline ({best.name}: {best.recovered} of "
                         f"{best.cases}; the agent {k.agent.recovered} of {k.agent.cases}). In full: {who}.")
    return lines


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def per_cause_lines(runs_dir: Path | str, payment_rows: list[dict], stage: str = STAGE,
                    seed: int = full_report.SEED) -> list[str]:
    """Exploratory: the agent against rule_per_cause for each failure cause (payment cases the agent completed)."""
    lines = ["  By failure cause, agent against rule_per_cause [live vs simulated]. EXPLORATORY: added after seeing "
             "the results, and the groups are small, so there is no interval and no conclusion."]
    mine = {r["item"]: r for r in _complete(runs_dir, (stage,)) if r.get("agent") == "payment" and r.get("metrics")}
    chosen = [r for r in payment_rows if r["transaction_id"] in mine]
    if not chosen:
        return lines + ["    no complete payment runs yet"]
    cases = baselines.run_batch("payment", "rule_per_cause", chosen, seed)
    tally: dict[str, dict[str, int]] = {}
    for row, case in zip(chosen, cases, strict=True):
        cause = limits.classify_cause(row.get("gateway_response"))
        t = tally.setdefault(cause, {"n": 0, "a_rec": 0, "b_rec": 0, "a_con": 0, "b_con": 0})
        agent = mine[row["transaction_id"]]["metrics"]
        base = full_report.case_metrics("payment", case)
        t["n"] += 1
        t["a_rec"] += bool(agent["recovered"])
        t["b_rec"] += bool(base["recovered"])
        t["a_con"] += int(agent["contacts"])
        t["b_con"] += int(base["contacts"])
    for cause in (*limits.RETRY_LIMIT_BY_CAUSE, limits.UNKNOWN_CAUSE):
        got = tally.get(cause)
        if got is None:
            continue
        lines.append(f"    {cause}: {got['n']} cases; agent recovered {got['a_rec']} of {got['n']}, rule_per_cause "
                     f"recovered {got['b_rec']} of {got['n']}; contacts: agent {got['a_con']}, "
                     f"rule_per_cause {got['b_con']}")
    return lines

def _cost_of(prompt: int, total: int) -> float:
    return prompt * PRICE_INPUT_PER_M / 1e6 + max(total - prompt, 0) * PRICE_OUTPUT_PER_M / 1e6


def speed_cost_lines(runs_dir: Path | str, stage: str = STAGE) -> list[str]:
    lines = [f"5. Speed [live] (seconds, from the saved replies of {stage})"]
    runs = _complete(runs_dir, (stage,))
    if not runs:
        return lines + ["  no complete runs yet", "", "6. Cost [estimate]", "  no complete runs yet"]
    wanted = {r["unit"]: r["agent"] for r in runs}
    replies: dict[str, dict[str, Any]] = {}
    for row in _read(Path(runs_dir) / "replies.jsonl"):
        key = row.get("key", "")
        if key.rsplit("|t", 1)[0] in wanted:
            replies[key] = row
    cost_lines = [f"6. Cost [estimate] (tokens of the saved replies of {stage}, at the standard paid price of "
                  f"{PRICE_MODEL} on {PRICE_DATE}: ${PRICE_INPUT_PER_M:.2f} per 1M input tokens and "
                  f"${PRICE_OUTPUT_PER_M:.2f} per 1M output tokens, thinking included; {PRICE_SOURCE})"]
    for kind in ("payment", "checkout"):
        units = [u for u, a in wanted.items() if a == kind]
        mine = {k: v for k, v in replies.items() if k.rsplit("|t", 1)[0] in set(units)}
        if not units or not mine:
            lines.append(f"  {kind}: no saved replies")
            continue
        seconds = [float(v.get("seconds") or 0.0) for v in mine.values()]
        per_case_seconds = [sum(float(v.get("seconds") or 0.0) for k, v in mine.items()
                                if k.rsplit("|t", 1)[0] == u) for u in units]
        lines.append(f"  {kind}: {len(units)} cases, {len(mine)} calls. per call: median "
                     f"{stats.percentile(seconds, 50):.1f} s, 95th percentile {stats.percentile(seconds, 95):.1f} s; "
                     f"per case: median {stats.percentile(per_case_seconds, 50):.1f} s, 95th percentile "
                     f"{stats.percentile(per_case_seconds, 95):.1f} s")
        prompt_tokens = [sum(int((v.get("usage") or {}).get("prompt") or 0) for k, v in mine.items()
                             if k.rsplit("|t", 1)[0] == u) for u in units]
        total_tokens = [sum(int((v.get("usage") or {}).get("total") or 0) for k, v in mine.items()
                            if k.rsplit("|t", 1)[0] == u) for u in units]
        costs = [_cost_of(p, t) for p, t in zip(prompt_tokens, total_tokens, strict=True)]
        mean_cost = sum(costs) / len(costs)
        spread = ""
        if len(costs) >= stats.MIN_BATCHES:
            _, low, high = stats.mean_ci(costs)
            spread = f" (95% interval {1000 * low:,.2f} to {1000 * high:,.2f})"
        cost_lines.append(f"  {kind}: {len(units)} cases. tokens per case {sum(total_tokens) / len(units):,.0f} "
                          f"(input {sum(prompt_tokens) / len(units):,.0f}); ${mean_cost:.4f} per case; "
                          f"${1000 * mean_cost:,.2f} per 1,000 cases{spread}")
    return lines + [""] + cost_lines


# ---- 7. engineering ----

def engineering_lines(tests: int | None, coverage: float | None) -> list[str]:
    lines = ["7. Engineering [offline] (given by hand: this command never runs the tests)"]
    lines.append(f"  tests passing: {tests:,}" if tests is not None else
                 "  tests passing: not given (pass --tests N from the pytest summary line)")
    lines.append(f"  line coverage: {coverage:.1f}%" if coverage is not None else
                 "  line coverage: not given (pass --coverage P from `pytest --cov`)")
    return lines


def final_report(runs_dir: Path | str, payment_rows: list[dict], checkout_rows: list[dict], *,
                 stage: str = STAGE, seed: int = full_report.SEED,
                 diagnosis: tuple[live_report.ScoreResult, live_report.ScoreResult, live_report.CompareResult]
                 | None = None,
                 tests: int | None = None, coverage: float | None = None) -> str:
    old, new, compare = diagnosis if diagnosis else (None, None, None)
    outcome = full_report.full_report(runs_dir, payment_rows, checkout_rows, stage=stage, seed=seed)
    parts = ["BharpAI final report (Phase 2). Saved data only: no live call was made.",
             "Marks: [live] model replies, [simulated] scripted baselines, [estimate] token arithmetic, "
             "[offline] code checks. Intervals are 95%.", ""]
    parts += main_finding(outcome) + [""]
    parts += diagnosis_lines(old, new, compare) + [""]
    parts += reliability_lines(runs_dir, stage) + no_action_lines(runs_dir, stage) + [""]
    parts += safety_lines(runs_dir) + [""]
    parts += ["4. Outcome (the full run against every baseline, same cases and seed)",
              full_report.format_full_report(outcome, limits=False, speed=False), "",
              *per_cause_lines(runs_dir, payment_rows, stage, seed), ""]
    parts += speed_cost_lines(runs_dir, stage) + [""]
    parts += engineering_lines(tests, coverage) + [""]
    parts += ["Limits:"] + [f"- {text}" for text in LIMITS]
    return "\n".join(parts)
