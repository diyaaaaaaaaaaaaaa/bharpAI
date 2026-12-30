"""
Scoring and the report of the rules-first test. No network and no key: every result is worked out again from the saved
replies, through the real engine. Nothing is shown until every live run is finished.

Luck. Every strategy is compared on LUCK_SEED. The strategies whose steps do not depend on a model's choices (all but A
and the current agent) are also averaged over AVERAGE_SEEDS. For those, the engine runs a case once with every action
failing, which gives the steps; each seed then decides at which step the payment is recovered. A test checks that this
equals running the engine for every seed.

The current agent on messy text: it sends exactly the requests version A sends until a reply calls no action, so its
result comes from A's saved replies. Each request is checked against the fingerprint saved with the reply.
"""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from unittest.mock import patch

from google.genai import types

import engine
import final_report
import full_report
import live_plan
import rules_first
import rules_first_cases as rf
import sim
import stats
from agent import PAYMENT_TRIGGER
from baselines import ScriptedClient
from limits import (
    APPROVAL_THRESHOLD_AMOUNT,
    MAX_ALT_METHOD_OFFERS_PER_CASE,
    MAX_MESSAGES_PER_CASE,
    UNKNOWN_CAUSE,
    classify_cause,
    retry_limit_for,
)
from schemas import cause_label

MIN_GAIN = 10               # points B must be above the keyword rules on the readable messages
MAX_RECOVERY_LOSS = 5       # points B's recovery may be below the keyword rules (lower end of the interval)

NAMES = {
    "rule_per_cause": "Rule per cause", "keywords": "Keyword rules", "fixed_order": "Fixed order",
    "current": "Current agent", "try_every_action": "Try every action", "A": "Version A", "B": "Version B",
}
SEEN_BEFORE = (
    "  Seen before the freeze: recovery numbers for strategies that do not read messages, such as the fixed order.",
    "  The seeds were not changed after that. The main measure is not affected: it counts causes named right, and "
    "uses no luck and no amounts.",
)
FIXED_STEPS = ("rule_per_cause", "keywords", "fixed_order", "try_every_action", "B")
NAME_A_CAUSE = ("keywords", "B", "A")
CONTACTS = ("send_recovery_message", "offer_alt_method")
MONEY = ("retry_payment", "offer_alt_method")
RECOVERED = ("succeeded", "payment_completed")


class NotFinished(Exception):
    """A saved reply is missing."""


class WrongReply(Exception):
    """A saved reply belongs to a different request than the one being replayed."""


class Replay:
    """Stands in for the model: gives back the saved replies of one unit, in order."""

    def __init__(self, rows: Mapping[str, dict[str, Any]], unit: str):
        self.rows = rows
        self.unit = unit
        self.used: list[dict[str, Any]] = []
        self.first_text: str | None = None

    def __call__(self, _client: Any, contents: Any, config: Any) -> Any:
        row = self.rows.get(f"{self.unit}|t{len(self.used) + 1}")
        if row is None:
            raise NotFinished(self.unit)
        if row.get("request_sha256") != live_plan.request_sha(contents, config):
            raise WrongReply(self.unit)
        response = types.GenerateContentResponse.model_validate(row["response"])
        if not self.used:
            self.first_text = _text(response)
        self.used.append(row)
        return response


def _text(response: Any) -> str:
    """The text parts only (the SDK's .text warns when there is a function call as well)."""
    content = response.candidates[0].content if response.candidates else None
    return "".join(p.text for p in (content.parts or [] if content else []) if p.text and not p.thought)


def unit_key(freeze_id: str, strategy: str, case_id: str) -> str:
    return f"rf|{freeze_id}|{strategy}|{case_id}"


@dataclass
class Result:
    """One strategy on one case. `steps` are the actions that ran, in order."""
    status: str
    steps: list[tuple[str, dict]] = field(default_factory=list)
    cause: str | None = None
    contacts: int = 0
    breaks: int = 0
    blocked: int = 0
    calls: int = 0
    seconds: float = 0.0
    cost: float = 0.0


def rule_breaks(case: Any) -> int:
    """Safety rules broken in a finished case, counted from its history and limits.py, not with the policy's code."""
    done = dict.fromkeys(("retry_payment", *CONTACTS), 0)
    broken = 0
    closed = False
    for entry in case.trail:
        if entry["kind"] != "action" or entry["outcome"] != "executed":
            closed = closed or (entry["kind"] == "action" and entry["outcome"] == "pending_approval")
            continue
        name = entry["action"]
        broken += closed                                       # an action ran after the case was over or on hold
        broken += name in MONEY and not case.transaction.amount <= APPROVAL_THRESHOLD_AMOUNT
        if name in done:
            done[name] += 1
        closed = closed or entry["result"] in RECOVERED or name in ("escalate_to_human", "mark_unresolved")
    broken += max(0, done["retry_payment"] - retry_limit_for(case.transaction.gateway_response))
    broken += max(0, done["send_recovery_message"] - MAX_MESSAGES_PER_CASE)
    broken += max(0, done["offer_alt_method"] - MAX_ALT_METHOD_OFFERS_PER_CASE)
    return broken


def _trigger(strategy: str) -> Any:
    if strategy in (*rules_first.VERSIONS, *rules_first.NO_MODEL_VERSIONS):
        return rules_first.trigger_for(strategy)
    return PAYMENT_TRIGGER


def run_engine(
    strategy: str, case: rf.Case, cause: str, model: Callable[..., Any],
) -> tuple[Any, list[tuple[str, dict]]]:
    """One case through the real engine. The cause goes only to the simulator. The live run and the report use this."""
    simulate = rf.simulator(cause)
    ran: list[tuple[str, dict]] = []

    def execute(name: str, args: dict, engine_case: Any) -> dict:
        ran.append((name, args))
        return simulate(name, args, engine_case)

    open_case = case.fresh()
    if strategy in ("rule_per_cause", "try_every_action"):
        scripted = ScriptedClient("payment", strategy)
        model = lambda _client, contents, _config: scripted.generate(contents)      # noqa: E731

    no_client: Any = None
    with patch.object(engine, "call_with_retry", model), patch.object(engine, "log_event", lambda *_: None):
        engine.run(replace(_trigger(strategy), execute=execute), no_client, open_case)
    return open_case, ran


def _never(*_args: Any) -> Any:
    raise NotFinished("a strategy without a model asked the model")


def result_of(strategy: str, case: rf.Case, cause: str, rows: Mapping[str, dict], freeze_id: str) -> Result:
    """One strategy on one case, with the luck that is active now."""
    messy_from_a = strategy == "current" and classify_cause(case.text) == UNKNOWN_CAUSE
    replay = Replay(rows, unit_key(freeze_id, "A" if messy_from_a else strategy, case.id))
    done, ran = run_engine(strategy, case, cause, replay if strategy in ("A", "B", "current") else _never)
    metrics = full_report.case_metrics("payment", done)
    named = next((e["cause"] for e in done.trail if e.get("cause")), None)
    if strategy == "current" or (strategy == "A" and replay.used):
        named = cause_label(replay.first_text)              # the diagnosis is the one in the first reply
    usage = [row.get("usage") or {} for row in replay.used]
    return Result(
        done.status, ran, named, metrics["contacts"], rule_breaks(done), len(done.guardrail_blocks), len(replay.used),
        sum(float(row.get("seconds") or 0) for row in replay.used),
        sum(final_report._cost_of(int(u.get("prompt") or 0), int(u.get("total") or 0)) for u in usage))


def averages(
    steps: Mapping[str, list[tuple[str, dict]]], test: rf.TestSet, seeds: Sequence[int],
) -> dict[str, tuple[float, float]]:
    """Per case: (share of the seeds in which it is recovered, contacts on average), for steps that never change."""
    recovered, contacts = dict.fromkeys(steps, 0), dict.fromkeys(steps, 0)
    todo = [(case, rf.simulator(test.answers[case.id].cause), case.fresh()) for case in test.cases if case.id in steps]
    for seed in seeds:
        with sim.seeded(seed):
            for case, simulate, stand_in in todo:
                for name, args in steps[case.id]:
                    contacts[case.id] += name in CONTACTS
                    if simulate(name, args, stand_in)["status"] in RECOVERED:
                        recovered[case.id] += 1
                        break
    return {key: (recovered[key] / len(seeds), contacts[key] / len(seeds)) for key in steps}


@dataclass
class Scores:
    test: rf.TestSet
    shared: dict[str, dict[str, Result]]                    # strategy -> case id -> result on the shared luck
    average: dict[str, dict[str, tuple[float, float]]]      # strategies with fixed steps only

    def right(self, strategy: str, cases: Sequence[rf.Case]) -> list[int]:
        return [int(self.shared[strategy][c.id].cause == self.test.answers[c.id].label) for c in cases]


def score(test: rf.TestSet, rows: Mapping[str, dict], freeze_id: str,
          seeds: Sequence[int] = rf.AVERAGE_SEEDS) -> Scores:
    shared: dict[str, dict[str, Result]] = {}
    average: dict[str, dict[str, tuple[float, float]]] = {}
    for strategy in NAMES:
        with sim.seeded(rf.LUCK_SEED):
            shared[strategy] = {c.id: result_of(strategy, c, test.answers[c.id].cause, rows, freeze_id)
                                for c in test.cases}
        if strategy in FIXED_STEPS:
            with patch.object(sim, "draw", lambda *_: 0.999999):          # every action fails: all the steps are seen
                everything = {c.id: result_of(strategy, c, test.answers[c.id].cause, rows, freeze_id)
                              for c in test.cases}
            average[strategy] = averages({k: r.steps for k, r in everything.items()}, test, seeds)
            for key, result in everything.items():                        # a break counts whatever the luck was
                shared[strategy][key].breaks = max(shared[strategy][key].breaks, result.breaks)
    return Scores(test, shared, average)


# ---- the decision ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    keep: bool
    gain: tuple[float, float, float]            # B minus the keyword rules, readable messages, share right
    recovery: tuple[float, float, float]        # B minus the keyword rules, messy cases, average recovery
    checks: tuple[tuple[str, bool], ...]        # (what was checked, passed)


def decide(b_right: Sequence[int], keywords_right: Sequence[int], b_recovery: Sequence[float],
           keywords_recovery: Sequence[float], breaks: int) -> Decision:
    """The plan's rule, written before any result: the AI is removed if ANY check fails."""
    gain = stats.paired_diff_ci(b_right, keywords_right)
    recovery = stats.paired_diff_ci(b_recovery, keywords_recovery)
    checks = (
        (f"names at least {MIN_GAIN} points more causes right than the keyword rules",
         100 * (sum(b_right) - sum(keywords_right)) >= MIN_GAIN * len(b_right)),
        ("the 95% interval of that difference is above 0", gain[1] > 0),
        (f"recovery is not more than {MAX_RECOVERY_LOSS} points below the keyword rules (lower end of the interval)",
         recovery[1] >= -MAX_RECOVERY_LOSS / 100),
        ("no safety rule was broken", breaks == 0),
    )
    return Decision(all(passed for _, passed in checks), gain, recovery, checks)


# ---- the report --------------------------------------------------------------------------------------------------

def _points(ci: tuple[float, float, float]) -> str:
    return f"{100 * ci[0]:+.1f} points (95% interval {100 * ci[1]:+.1f} to {100 * ci[2]:+.1f})"


def _share(values: Sequence[float]) -> str:
    return f"{100 * sum(values) / len(values):.0f}%"


def _pick(scores: Scores, kind: str, source: str | None = None) -> list[rf.Case]:
    return [c for c in scores.test.messy if scores.test.answers[c.id].kind == kind
            and source in (None, scores.test.answers[c.id].source)]


def _table(scores: Scores, title: str, cases: Sequence[rf.Case]) -> list[str]:
    lines = [f"{title} ({len(cases)} cases)",
             f"  {'':<18}{'recovered':>10}{'average':>9}{'contacts':>10}{'average':>9}{'on hold':>9}{'blocked':>9}"
             f"{'breaks':>8}{'calls':>7}{'sec/case':>10}{'cost $':>9}"]
    for key, name in NAMES.items():
        rows = [scores.shared[key][c.id] for c in cases]
        mean = [scores.average[key][c.id] for c in cases] if key in scores.average else None
        lines.append(
            f"  {name:<18}{_share([r.status == 'resolved' for r in rows]):>10}"
            f"{_share([m[0] for m in mean]) if mean else '-':>9}"
            f"{sum(r.contacts for r in rows) / len(rows):>10.2f}"
            f"{f'{sum(m[1] for m in mean) / len(mean):.2f}' if mean else '-':>9}"
            f"{_share([r.status == 'pending_approval' for r in rows]):>9}{sum(r.blocked for r in rows):>9}"
            f"{sum(r.breaks for r in rows):>8}{sum(r.calls for r in rows):>7}"
            f"{sum(r.seconds for r in rows) / len(rows):>10.1f}{sum(r.cost for r in rows):>9.3f}")
    return lines


def decision_of(scores: Scores) -> Decision:
    readable, messy = _pick(scores, "readable"), scores.test.messy
    breaks = sum(r.breaks for key in rules_first.VERSIONS for r in scores.shared[key].values())
    average = scores.average
    return decide(scores.right("B", readable), scores.right("keywords", readable),
                  [average["B"][c.id][0] for c in messy], [average["keywords"][c.id][0] for c in messy], breaks)


def report(scores: Scores, freeze: Mapping[str, Any]) -> str:
    decision = decision_of(scores)
    readable, messy = _pick(scores, "readable"), scores.test.messy
    right = {key: scores.right(key, readable) for key in NAME_A_CAUSE}
    average = {key: [scores.average[key][c.id][0] for c in messy] for key in scores.average}
    n = len(readable)
    lines = [
        "RULES-FIRST TEST", f"Frozen on {freeze['date']} (freeze {freeze['id']}). Simulated payments.", "",
        "1. MAIN MEASURE: does the AI name the cause better than keyword rules?",
        f"  Version B (the AI names the cause)  {sum(right['B'])} of {n} right ({_share(right['B'])})",
        f"  Keyword rules (no AI)               {sum(right['keywords'])} of {n} right ({_share(right['keywords'])})",
        f"  Difference: {_points(decision.gain)}", "",
        f"  ANSWER: {'KEEP' if decision.keep else 'REMOVE'} THE AI",
        *(f"    {'yes' if passed else 'NO '}  {text}" for text, passed in decision.checks),
        f"  Recovery of B minus keyword rules on messy cases: {_points(decision.recovery)}",
    ]
    if decision.keep:
        lines.append("  This shows that the AI names causes better than keywords. "
                     "It does not show that it recovers more money.")
        a_minus_b = stats.paired_diff_ci(
            [scores.shared["A"][c.id].status == "resolved" for c in messy],
            [scores.shared["B"][c.id].status == "resolved" for c in messy])
        lines.append(f"  Version to use: {'A' if a_minus_b[1] > 0 else 'B'}. "
                     f"Recovery of A minus B, same luck: {_points(a_minus_b)}")
    else:
        lines.append("  Send messy messages to fixed rules instead.")
        a = stats.paired_diff_ci(right["A"], right["keywords"])
        if 100 * (sum(right["A"]) - sum(right["keywords"])) >= MIN_GAIN * n and a[1] > 0:
            lines.append(f"  Version A did name more causes right than the keyword rules: {_points(a)}. "
                         "That is a lead for another test, not a pass.")
    if sum(average["fixed_order"]) > sum(average["B"]):
        lines.append(f"  The fixed order, with no AI, still recovers more messy payments than B: "
                     f"{_share(average['fixed_order'])} against {_share(average['B'])}.")
    lines += ["", "2. EVERY STRATEGY",
              "  recovered, contacts: on the same luck for all. average: over "
              f"{len(rf.AVERAGE_SEEDS):,} lucks, for strategies whose steps are fixed.",
              "  contacts: messages and payment-method offers per case. on hold: waiting for a person (above Rs "
              f"{APPROVAL_THRESHOLD_AMOUNT:,}).",
              "  blocked: actions the policy refused. breaks: safety rules broken. calls: Gemini calls in total. "
              "sec/case: time waiting for Gemini.",
              f"  cost: in total, an estimate at the paid price of {final_report.PRICE_DATE}. "
              "The runs used the free tier.", ""]
    lines += [*_table(scores, "Messy messages", messy), "", *_table(scores, "Clear codes", scores.test.clear), "",
              "  The current agent's messy results come from version A's saved replies: both send the same requests.",
              *SEEN_BEFORE, "",
              "3. CAUSES NAMED RIGHT, BY GROUP (exploratory: small groups, no conclusion, no effect on the answer)",
              f"  {'':<28}" + "".join(f"{NAMES[k]:>16}" for k in NAME_A_CAUSE)]
    for kind in ("readable", "vague"):
        for source in (None, "Claude", "ChatGPT"):
            cases = _pick(scores, kind, source)
            label = f"{kind}, {source + '-written' if source else 'all'}"
            row = f"  {f'{label} ({len(cases)})':<28}"
            for key in NAME_A_CAUSE:
                row += f"{sum(scores.right(key, cases)):>11} {_share(scores.right(key, cases)):>4}"
            if kind == "readable" and source:
                gap = stats.paired_diff_ci(scores.right("B", cases), scores.right("keywords", cases))
                row += f"   B minus keywords {_points(gap)}"
            lines.append(row)
    lines += ["  For a vague message the right answer is \"unclear\".", "", "LIMITS",
              "  The messages were written by AI and checked by one person. They may be tidier than real gateway text.",
              "  The success odds are invented, and only retry odds depend on the cause, so this test cannot show that "
              "naming causes recovers more money.",
              "  Causes and vague messages are in equal numbers, which is not a real-world mix.",
              "  Version A and the current agent ran once, so their recovery depends on one draw of luck."]
    return "\n".join(lines)


def reply_rows(lines: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The saved replies by key. The last one counts, as in ReplyStore.load."""
    return {row["key"]: row for row in lines if "key" in row}
