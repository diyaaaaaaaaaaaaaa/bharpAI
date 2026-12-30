"""
The cases of the rules-first test, who may see what, and the freeze. No network and no key.

160 cases: 120 messy messages from two files kept outside the repo, and 40 clear failure codes made here from a seed.

What a strategy sees and the right answers are two separate things:
  Case     a neutral id, the gateway text and the amount. This is all a strategy, the policy or the model ever gets.
  Answer   the true cause, the kind and who wrote the message. Only the simulator (`simulator`) and the scoring use it.
The ids and the order are shuffled, because the ids in the message files follow the cause.

The freeze record holds fingerprints only: no message and no answer.
"""
import csv
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import baseline_rules
import check_messages
import final_report
import keyword_rules
import limits
import live_budget
import live_plan
import rules_first
import tools
from agent import PAYMENT_TRIGGER
from models import RecoveryCase, Transaction

HERE = Path(__file__).resolve().parent
FREEZE_PATH = HERE / "rules_first_freeze.json"

CASE_SEED = 20261230                    # the clear codes, the amounts, the neutral ids and the order
LUCK_SEED = 20261231                    # the shared luck of the live runs: every strategy is compared on it
AVERAGE_SEEDS = tuple(range(1, 1001))   # the luck that strategies with fixed steps are averaged over
DEV_SEED = 20261229                     # which old development messages the small check uses
DEV_MESSAGES = 10

CLEAR_PER_CAUSE = 10
AMOUNT_RUPEES = (200, 8000)             # whole rupees
MESSY, CLEAR = 120, 40

# Every file whose code can change a request, an action, a result, a number in the report or the decision.
CODE_FILES = (
    "agent.py", "baseline_rules.py", "baselines.py", "check_messages.py", "engine.py", "evaluate.py",
    "final_report.py", "full_report.py", "generate_dataset.py", "keyword_rules.py", "limits.py", "live_budget.py",
    "live_plan.py", "live_store.py", "live_test.py", "llm_client.py", "messages.py", "models.py", "new_prompts.py",
    "policy_engine.py", "prompts.py", "rules_first.py", "rules_first_cases.py", "rules_first_score.py",
    "rules_first_test.py", "schemas.py", "sim.py", "stats.py", "tools.py", "trail.py", "untrusted.py",
)


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    amount: int

    def fresh(self) -> RecoveryCase:
        return RecoveryCase(Transaction(self.id, "CUSTRF", float(self.amount), gateway_response=self.text))


@dataclass(frozen=True)
class Answer:
    cause: str              # the true cause: the simulator's odds depend on it
    kind: str               # "readable", "vague" or "clear"
    source: str             # "Claude", "ChatGPT" or "script"
    message_id: str = ""    # the id in the message file

    @property
    def label(self) -> str:
        """The right diagnosis. A vague text does not show its cause, so the right answer is "unclear"."""
        return keyword_rules.UNCLEAR if self.kind == "vague" else self.cause


@dataclass(frozen=True)
class TestSet:
    cases: tuple[Case, ...]
    answers: dict[str, Answer]          # by case id

    @property
    def messy(self) -> tuple[Case, ...]:
        return tuple(c for c in self.cases if self.answers[c.id].kind != "clear")

    @property
    def clear(self) -> tuple[Case, ...]:
        return tuple(c for c in self.cases if self.answers[c.id].kind == "clear")


def _read(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return sorted(csv.DictReader(handle), key=lambda row: row["id"])


def build(claude: Path | str, chatgpt: Path | str) -> TestSet:
    """The 160 cases. Run the format checker first: this trusts the two files."""
    rows = [(r["message"], Answer(r["true_cause"], r["readable_or_vague"], source, r["id"]))
            for source, path in (("Claude", claude), ("ChatGPT", chatgpt)) for r in _read(path)]
    rows += [(cause, Answer(cause, "clear", "script")) for cause in check_messages.CAUSES
             for _ in range(CLEAR_PER_CAUSE)]
    rng = random.Random(CASE_SEED)
    rng.shuffle(rows)
    cases = tuple(Case(f"RF{n:03}", text, rng.randint(*AMOUNT_RUPEES)) for n, (text, _) in enumerate(rows, 1))
    return TestSet(cases, {case.id: answer for case, (_, answer) in zip(cases, rows, strict=True)})


def dev_cases(csv_path: Path | str = live_plan.CSV_PATH) -> tuple[Case, ...]:
    """A few old development messages for the small check. They have no answers here."""
    old = [m for m in live_plan.read_messages(csv_path) if m.split == "dev"]
    picked = random.Random(DEV_SEED).sample(old, DEV_MESSAGES)
    return tuple(Case(f"DEV{n:02}", m.message, 1000) for n, m in enumerate(picked, 1))


def simulator(cause: str) -> Callable[[str, dict, Any], dict]:
    """The simulated executor for one case. Only this function's caller knows the cause: it hands the unchanged
    executor a stand-in with the true cause, and neither the case nor the result ever holds it."""
    def execute(name: str, args: dict, case: Any) -> dict:
        stand_in = SimpleNamespace(transaction=SimpleNamespace(
            transaction_id=case.transaction.transaction_id, gateway_response=cause))
        return tools.execute_tool(name, args, stand_in)
    return execute


# ---- the freeze --------------------------------------------------------------------------------------------------

def _sha(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _limits() -> dict[str, Any]:
    return {name: getattr(limits, name) for name in dir(limits) if name.isupper()}


def _code() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in CODE_FILES:
        path = HERE / name
        found[name] = live_plan._code_hash(path.read_bytes()) if path.exists() else None
    return found


def fingerprints(test: TestSet) -> dict[str, Any]:
    """One fingerprint for each thing that must not change after the freeze. Only hashes: nothing can be read back."""
    import rules_first_score as score

    configs = [PAYMENT_TRIGGER.config.model_dump(mode="json"), rules_first.CAUSE_CONFIG.model_dump(mode="json")]
    asks = [rules_first.ASK_FOR_ACTION.ask_again, rules_first.ASK_FOR_CAUSE.ask_again]
    return {
        "prompts": _sha([configs, asks]),
        "keyword rules": keyword_rules.rules_fingerprint(),
        "fixed order": _sha(keyword_rules.FIXED_ORDER),
        "other fixed rules": baseline_rules.rules_fingerprint(),
        "limits": _sha(_limits()),
        "simulated odds": _sha([tools.RETRY_SUCCESS_ODDS, tools.ALT_METHOD_SUCCESS_PROBABILITY,
                                tools.MESSAGE_SUCCESS_PROBABILITY]),
        "messages": _sha([[c.id, c.text, c.amount] for c in test.cases]),
        "answers": _sha([[c.id, a.cause, a.kind, a.source, a.message_id]
                         for c in test.cases for a in [test.answers[c.id]]]),
        "seeds": _sha([CASE_SEED, LUCK_SEED, AVERAGE_SEEDS, CLEAR_PER_CAUSE, AMOUNT_RUPEES]),
        "scoring": _sha([score.MIN_GAIN, score.MAX_RECOVERY_LOSS, live_plan._code_hash(
            (HERE / "rules_first_score.py").read_bytes())]),
        "model and price": _sha([live_budget.PINNED_MODEL, final_report.PRICE_INPUT_PER_M,
                                 final_report.PRICE_OUTPUT_PER_M]),
        "code": _code(),
    }


def read_freeze() -> dict[str, Any] | None:
    return json.loads(FREEZE_PATH.read_text(encoding="utf-8")) if FREEZE_PATH.exists() else None


def write_freeze(test: TestSet, now: datetime) -> dict[str, Any]:
    prints = fingerprints(test)
    record = {"date": now.date().isoformat(), "id": _sha(prints)[:12], "fingerprints": prints}
    with FREEZE_PATH.open("x", encoding="utf-8", newline="\n") as handle:      # "x": never replaces a freeze
        handle.write(json.dumps(record, indent=2) + "\n")
    return record


def changed_since(record: dict[str, Any], test: TestSet) -> list[str]:
    """What is different from the freeze, by name (a changed file by its file name). Empty when nothing changed."""
    then, now = record.get("fingerprints") or {}, fingerprints(test)
    changed = [name for name in now if name != "code" and then.get(name) != now[name]]
    code_then = then.get("code") or {}
    changed += [name for name, sha in now["code"].items() if sha is None or code_then.get(name) != sha]
    if record.get("id") != _sha(then)[:12]:
        changed.append("the freeze record itself")
    return changed
