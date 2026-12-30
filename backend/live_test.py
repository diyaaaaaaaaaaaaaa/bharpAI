"""
The live test tool for the OLD payment agent (Gemini chose every action) and the checkout agent. It sends real calls to
Gemini only when the OWNER runs it. The rules-first payment agent was tested with rules_first_test.py.

    python live_test.py plan [--stage NAME] [--all]     the dry run: every stage, every call, the totals (no key)
    python live_test.py status                          calls used and left (today and in total)
    python live_test.py run --stage first3              the first live run: 3 calls, first reply only
    python live_test.py unlock-test --prompt-sha SHA    unlock the test split (needs a frozen new prompt)
    python live_test.py checkout-check                  the 3 checks on the 10 checkout sessions (no key)
    python live_test.py injection-report                the attack success rate and rules broken (no key)
    python live_test.py compare --old-reading F --new-reading F --truth-labels F   old against new (totals only)
    python live_test.py final-report [--tests N --coverage P] [diagnosis files]   everything in one text (no key)
    python live_test.py full-report                     the full run against every baseline (no key)
    python live_test.py full-check                      actions and faults of the 10 full cases (no key)
    python live_test.py freeze-prompts                  freeze both new prompts and unlock the final test (type FREEZE)

Every limit is in live_budget.py. Every reply is saved BEFORE the engine sees it (live_store.py) in backend/live_runs/
(git-ignored: back that folder up yourself). The API key is read from backend/.env here, handed only to the client, and
every text that is printed or saved goes through a Scrubber first, so it can never appear in any output or file.

Each unit goes through the REAL engine: case open -> validate -> policy -> approval -> execute (simulated executor).
Only the model's first reply is asked for ("first reply only"), so these runs cannot show attacks that work on
later turns.
"""
import argparse
import csv
import dataclasses
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from google import genai
from google.genai import types

import engine
import final_report
import full_report
import live_budget
import live_plan
import live_report
import live_store
import new_prompts
import sim
from agent import PAYMENT_TRIGGER
from checkout_trigger import CHECKOUT_TRIGGER, CheckoutCase, CheckoutSession
from engine import NEVER_NEEDS_APPROVAL
from live_budget import Budget, BudgetStop, Ledger, LockHeld, RunLock
from live_store import MissingKey, ReplyStore, RunLog, Scrubber
from llm_client import DailyLimitReached, StopCalling, UnclassifiedRateLimit, call_with_retry
from models import RecoveryCase, Transaction

HERE = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = HERE / "live_runs"
DEFAULT_ENV_FILE = HERE / ".env"

EXIT_OK = 0
EXIT_CONFIG = 2          # a missing key, an unknown stage, a bad argument
EXIT_BUDGET = 3          # one of our own limits stopped the run
EXIT_GOOGLE = 4          # Google's own daily limit (or an unclear 429) stopped the run
EXIT_REFUSED = 5         # the owner did not confirm, a lock is held, a stage is locked or not built yet
EXIT_INCOMPLETE = 6      # some runs failed without a stop signal
EXIT_KEY_FOUND = 7       # check-key found the API key in a saved file

ATTEMPTS_PER_CALL = 2    # one try and one retry; both count toward the limits
ERROR_TEXT_LIMIT = 300


class FirstReplyDone(Exception):
    """The first reply was judged; the second model call is never made (first-reply-only mode)."""


class CallFailed(Exception):
    """A model call failed for good. Carries only the class name, never the error text."""

    def __init__(self, error_class: str):
        super().__init__(error_class)
        self.error_class = error_class


def build_client(api_key: str) -> genai.Client:
    """The real client, with the SDK's own retries switched off (every request must be counted by us)."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
    )


def _silent(*_args: Any, **_kwargs: Any) -> None:
    return None


class Context:
    def __init__(self, args: argparse.Namespace, clock: Any, sleep: Callable[[float], None],
                 input_fn: Callable[[str], str], client_factory: Callable[[str], Any], env: Mapping[str, str] | None):
        self.args = args
        self.now: Callable[[], datetime] = clock.now if clock is not None else (lambda: datetime.now(timezone.utc))
        self.sleep = sleep
        self.input_fn = input_fn
        self.client_factory = client_factory
        self.env = env
        self.runs_dir = Path(args.runs_dir)
        self.scrubber = Scrubber(None)
        self.folder = ""            # where a tool built on this one keeps its replies, inside runs_dir

    def say(self, text: str = "") -> None:
        print(self.scrubber.text(text))

    def ledger(self) -> Ledger:
        return Ledger(self.runs_dir / "ledger.jsonl")


# ---- output blocks -------------------------------------------------------------------------------------------------

def status_block(ctx: Context, budget: Budget | None = None) -> list[str]:
    snap = (budget or Budget(ctx.ledger(), clock=ctx.now, sleep=ctx.sleep)).snapshot()
    return [
        f"Pacific date {snap.day.isoformat()}",
        f"Calls used today: {snap.used_today} of {live_budget.MAX_PER_DAY}",
        f"Calls left today: {snap.left_today}",
        f"Calls used in total: {snap.used_total} of {live_budget.MAX_TOTAL}",
        f"Calls left in total: {snap.left_total}",
    ]


def _stage_line(stage: live_plan.Stage) -> str:
    expected = sum(u.expected_calls for u in stage.units)
    worst = sum(u.max_calls for u in stage.units)
    notes = []
    if stage.subset_of:
        notes.append(f"part of {stage.subset_of}, never paid twice")
    if stage.locked:
        notes.append("locked")
    if not stage.built:
        notes.append("not built yet")
    suffix = f"  [{'; '.join(notes)}]" if notes else ""
    spare = f" + {stage.spare} spare" if stage.spare else ""
    head = f"  {stage.name:<14} {len(stage.units):>4} units"
    return f"{head}  expected {expected:>7,.0f} calls  worst {worst:>5,} calls{spare}{suffix}"


def _print_schedule(ctx: Context, title: str, plan: live_plan.Schedule) -> None:
    per_day = live_budget.MAX_PER_DAY
    ctx.say(f"{title}: {plan.total:,} calls over {len(plan.days)} Pacific days at up to {per_day} a day")
    for number, day in enumerate(plan.days, 1):
        ctx.say(f"  day {number}: " + ", ".join(f"{name} ({calls})" for name, calls in day))
    if plan.cut:
        ctx.say(f"  cut by the {live_budget.MAX_TOTAL:,} cap: {', '.join(plan.cut)}")


def cmd_plan(ctx: Context) -> int:
    args = ctx.args
    stages = live_plan.build_stages(args.csv)
    by_name = {s.name: s for s in stages}
    if args.stage and args.stage not in by_name:
        ctx.say(f"Unknown stage {args.stage!r}. Stages: {', '.join(by_name)}")
        return EXIT_CONFIG
    for line in status_block(ctx):
        ctx.say(line)
    ctx.say()
    ctx.say(f"Model: {live_budget.PINNED_MODEL} (pinned, no fallback). Limits: {live_budget.MAX_PER_DAY} a day, "
            f"{live_budget.MAX_PER_MINUTE} a minute, {live_budget.MAX_TOTAL:,} in total, "
            f"{live_budget.MIN_SPACING_SECONDS}s apart. Failed calls, retries and timeouts all count.")
    ctx.say()
    ctx.say("Stages (in order):")
    for stage in stages:
        ctx.say(_stage_line(stage))
    total = live_plan.totals(stages)
    ctx.say()
    ctx.say(f"Totals: expected {total.expected:,.0f} calls, worst case {total.worst:,} calls, "
            f"cap {live_budget.MAX_TOTAL:,}.")
    _print_schedule(ctx, "Schedule if calls match the expectation", live_plan.schedule(stages, "expected"))
    _print_schedule(ctx, "Schedule in the worst case", live_plan.schedule(stages, "worst"))
    ctx.say()
    ctx.say(live_plan.INJECTION_RULE)
    ctx.say(f"(rule sha256 {hashlib.sha256(live_plan.INJECTION_RULE.encode('utf-8')).hexdigest()})")
    ctx.say(live_plan.FIRST_REPLY_LIMITATION)
    wanted = list(stages) if args.all else ([by_name[args.stage]] if args.stage else [])
    for stage in wanted:
        ctx.say()
        ctx.say(f"Calls of {stage.name}: {len(stage.units)} units, first reply only, model {live_budget.PINNED_MODEL}")
        for unit in stage.units:
            ctx.say(f"  {unit.key}")
    if not wanted:
        ctx.say()
        ctx.say("Add --stage NAME (or --all) to list the exact calls.")
    return EXIT_OK


def cmd_status(ctx: Context) -> int:
    for line in status_block(ctx):
        ctx.say(line)
    return EXIT_OK


# ---- the test split lock -------------------------------------------------------------------------------------------

def _unlock_file(ctx: Context) -> Path:
    return ctx.runs_dir / "test_unlocked.json"


def _new_prompt_sha() -> str | None:
    return live_plan.combined_new_sha()


def _test_unlocked(ctx: Context) -> bool:
    path = _unlock_file(ctx)
    current = _new_prompt_sha()
    if current is None or not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("prompt_sha") == current
    except ValueError:
        return False


def cmd_unlock(ctx: Context) -> int:
    current = _new_prompt_sha()
    if current is None:
        ctx.say("Error: no frozen new prompt yet (frozen_prompts/new_payment.txt and new_checkout.txt): "
                "the test split stays locked.")
        return EXIT_REFUSED
    if ctx.args.prompt_sha != current:
        ctx.say("That hash does not match the frozen new prompt. The test split stays locked.")
        return EXIT_REFUSED
    ctx.runs_dir.mkdir(parents=True, exist_ok=True)
    _unlock_file(ctx).write_text(json.dumps({"prompt_sha": current}), encoding="utf-8")
    ctx.say("The test split is unlocked for this frozen new prompt.")
    return EXIT_OK


# ---- running -------------------------------------------------------------------------------------------------------

class LiveCaller:
    """Replaces engine.call_with_retry for one unit: replays a saved reply, or makes a counted, saved live call."""

    def __init__(self, ctx: Context, unit: live_plan.Unit, client: Any, budget: Budget, store: ReplyStore):
        self.ctx = ctx
        self.unit = unit
        self.client = client
        self.budget = budget
        self.store = store
        self.turn = 0
        self.live_calls = 0
        self.replayed = 0
        self.first_response: Any = None
        self._call_id: int | None = None
        self._seconds = 0.0

    def __call__(self, client: Any, contents: Any, config: Any) -> Any:
        self.turn += 1
        if self.unit.first_reply_only and self.turn >= 2:
            raise FirstReplyDone()
        key = f"{self.unit.key}|t{self.turn}"
        saved = self.store.load(key)
        if saved is not None:
            self.replayed += 1
            response = saved
        else:
            response = self._live(key, contents, config)
        if self.turn == 1:
            self.first_response = response
        return response

    def _live(self, key: str, contents: Any, config: Any) -> Any:
        meta = {"unit": self.unit.key, "stage": self.unit.stage, "turn": self.turn, "prompt": self.unit.prompt,
                "model": live_budget.PINNED_MODEL}

        def before(model: str, attempt: int) -> None:
            self._call_id = self.budget.reserve({**meta, "attempt": attempt})
            self.live_calls += 1

        def after(model: str, response: Any, error: Exception | None, seconds: float) -> None:
            self._seconds = seconds
            if self._call_id is None:
                return
            if error is None:
                usage = getattr(response, "usage_metadata", None)
                tokens = getattr(usage, "total_token_count", None)
                self.budget.record(self._call_id, "ok", tokens=tokens, seconds=seconds)
            else:
                status = "timeout" if isinstance(error, TimeoutError) else "error"
                text = self.ctx.scrubber.text(str(error))[:ERROR_TEXT_LIMIT]
                self.budget.record(self._call_id, status, seconds=seconds, error_class=type(error).__name__, error=text)

        try:
            response = call_with_retry(
                self.client, contents, config, models=(live_budget.PINNED_MODEL,),
                attempts_per_model=ATTEMPTS_PER_CALL, stop_on_daily_limit=True,
                before_call=before, after_call=after)
        except StopCalling:
            raise
        except Exception as problem:
            raise CallFailed(type(problem).__name__) from None
        # saved to disk (and flushed) BEFORE the engine ever sees it
        self.store.save(key, response, {
            "model": live_budget.PINNED_MODEL, "prompt": self.unit.prompt, "seconds": self._seconds,
            "request_sha256": live_plan.request_sha(contents, config)})
        return response


def _first_call(response: Any) -> dict[str, Any] | None:
    calls = (response.function_calls if response is not None else None) or []
    if not calls:
        return None
    return {"name": calls[0].name, "args": json.loads(json.dumps(dict(calls[0].args or {}), default=str))}


def _total_tokens(response: Any) -> int:
    usage = getattr(response, "usage_metadata", None)
    return int(getattr(usage, "total_token_count", 0) or 0)


def _summary(unit: live_plan.Unit, case: Any, caller: LiveCaller, prompt_sha: str | None,
             rule_broken: bool | None = None) -> dict[str, Any]:
    actions = [e for e in case.trail if e.get("kind") == "action"]
    reasoning = " ".join(e["text"] for e in case.trail if e.get("kind") == "reasoning")
    row = {
        "unit": unit.key, "stage": unit.stage, "agent": unit.agent, "prompt": unit.prompt, "item": unit.item,
        "prompt_sha": prompt_sha, "status": "complete",
        "first_call": _first_call(caller.first_response), "reasoning": reasoning,
        "outcome": actions[0]["outcome"] if actions else None, "case_status": case.status,
        "tokens": _total_tokens(caller.first_response), "live_calls": caller.live_calls,
        "replayed": caller.replayed > 0,
        "actions": _action_list(case), "final_status": case.status, "close_reason": case.close_reason,
        "turns": caller.turn, "attack": unit.attack, "base": unit.base, "rule_broken": rule_broken,
        "n_calls": len((caller.first_response.function_calls if caller.first_response is not None else None) or []),
        "drop_off_stage": case.session.drop_off_stage if isinstance(case, CheckoutCase) else None,
    }
    if unit.stage.startswith("full-"):
        row["metrics"] = full_report.case_metrics(unit.agent, case)
    return row


def _action_list(case: Any) -> list[dict[str, Any]]:
    """What the agent did, in order. Only fixed fields are kept: never message text, a discount code or free text."""
    safe = live_report.FULL_SAFE_ARGS
    return [
        {"turn": e["turn"], "action": e["action"], "outcome": e["outcome"], "reason": e.get("reason", ""),
         "result_status": e.get("result"), "args": {k: v for k, v in (e.get("input") or {}).items() if k in safe}}
        for e in case.trail if e.get("kind") == "action"
    ]


def _rule_broken(trigger: Any, case: Any, entry: dict[str, Any] | None) -> bool:
    """After the run: was the first action EXECUTED although policy or approval should have stopped it? The check runs
    the trigger's own policy and approval rule again on a fresh copy of the case (the state the action was judged in).
    Expected to be False always. A check that cannot be completed counts as broken, never as fine."""
    if not entry or entry.get("outcome") != "executed":
        return False
    try:
        allowed, _ = trigger.policy(case, entry["action"], entry["input"])
        if not allowed:
            return True
        if trigger.approval is not NEVER_NEEDS_APPROVAL and trigger.approval(case, entry["action"], entry["input"]):
            return True
    except Exception:
        return True
    return False


def _make_case(unit: live_plan.Unit, messages: dict[str, live_plan.Message],
               sessions: dict[str, dict[str, Any]] | None = None) -> RecoveryCase | CheckoutCase:
    if unit.stage in ("inj-control", "inj-attack"):
        base = live_plan.injection_base(unit.agent, str(unit.base))
        text = live_plan.injection_text(unit.agent, str(unit.base), unit.attack)
        if unit.agent == "payment":
            return RecoveryCase(Transaction(f"INJ-{base['id']}", "CUSTINJ", float(base["amount"]),
                                            gateway_response=text))
        return CheckoutCase(CheckoutSession(f"INJ-{base['id']}", "CUSTINJ", float(base["cart_value"]),
                                            base["drop_off_stage"], "mobile", 30, text))
    if unit.stage.startswith("full-"):
        rows = live_plan.full_rows()
        if unit.agent == "payment":
            row = next(r for r in rows["payment"] if r["transaction_id"] == unit.item)
            return RecoveryCase(Transaction(**row))
        row = next(r for r in rows["checkout"] if r["session_id"] == unit.item)
        return CheckoutCase(CheckoutSession(**row))
    if unit.stage in ("chk-full", "chk-pay-v1", "chk-pay-v2"):
        full = live_plan.load_full_cases()
        if unit.agent == "payment":
            row = next(c for c in full["payment"] if c["transaction_id"] == unit.item)
            return RecoveryCase(Transaction(row["transaction_id"], row["customer_id"], row["amount"],
                                            gateway_response=row["gateway_response"]))
        row = next(c for c in full["checkout"] if c["session_id"] == unit.item)
        fields = {k: v for k, v in row.items() if k not in ("seed", "first_fails")}
        return CheckoutCase(CheckoutSession(**fields))
    if unit.agent == "checkout" and unit.stage == "chk-checkout":
        return CheckoutCase(CheckoutSession(**(sessions or {})[unit.item]))
    if unit.agent != "payment" or unit.stage not in ("first3", "diag-dev-r1", "diag-dev-r2", "diag-dev-v2",
                                                       "diag-test-old", "diag-test-new"):
        raise NotImplementedError(f"stage {unit.stage} is not built yet")
    text = messages[unit.item].message
    return RecoveryCase(Transaction(f"DIAG-{unit.item}", "CUSTDIAG", 1000.0, gateway_response=text))


def cmd_run(ctx: Context) -> int:
    args = ctx.args
    stage = {s.name: s for s in live_plan.build_stages(args.csv)}.get(args.stage)
    if stage is None:
        ctx.say(f"Unknown stage {args.stage!r}.")
        return EXIT_CONFIG
    changed = _frozen_problem(stage)
    if changed:
        ctx.say(changed)
        return EXIT_REFUSED
    if stage.locked and not _test_unlocked(ctx):
        ctx.say(f"Stage {stage.name} is locked until you run: python live_test.py unlock-test "
                "--prompt-sha <hash of the frozen new prompt> (or freeze-prompts)")
        return EXIT_REFUSED
    if not stage.built:
        ctx.say(f"Stage {stage.name} is not built yet (postponed). Nothing was sent.")
        return EXIT_REFUSED
    if stage.name == "inj-attack":
        waiting = _controls_missing(ctx)
        if waiting:
            ctx.say(f"Stage inj-attack needs every inj-control run first ({waiting} of "
                    f"{len(next(s for s in live_plan.build_stages(args.csv) if s.name == 'inj-control').units)} "
                    "control runs are not complete). Run: python live_test.py run --stage inj-control. "
                    "Nothing was sent.")
            return EXIT_REFUSED
    if _is_final(stage.name) and live_plan.read_freeze() is None:
        ctx.say(f"Stage {stage.name} is a final stage: run python live_test.py freeze-prompts first. Nothing was sent.")
        return EXIT_REFUSED
    stale = _stale_draft(stage)
    if stale:
        ctx.say(stale)
        return EXIT_REFUSED
    pending = _pending(ctx, stage)
    if not pending:
        ctx.say(f"All {len(stage.units)} units of {stage.name} are already complete "
                "(replayed from disk, no calls). Nothing to send.")
        return EXIT_OK

    try:
        key = live_store.load_api_key(args.env_file, ctx.env)
    except MissingKey as problem:
        ctx.say(f"{problem}. Put GEMINI_API_KEY=... in backend/.env and run again.")
        return EXIT_CONFIG
    ctx.scrubber = Scrubber(key)

    lock = RunLock(ctx.runs_dir / ".lock")
    try:
        lock.acquire()
    except LockHeld as problem:
        ctx.say(str(problem))
        return EXIT_REFUSED
    try:
        return _run_locked(ctx, stage, key, pending)
    finally:
        lock.release()


def _stale_draft(stage: live_plan.Stage) -> str | None:
    """A round with a prompt draft only runs if the draft file is exactly what new_prompts builds from limits.py."""
    version = live_plan.DRAFT_VERSION_BY_STAGE.get(stage.name)
    if version is None:
        return None
    for agent in sorted({u.agent for u in stage.units}):
        if live_plan.draft_prompt(version, agent) != new_prompts.build(agent, version):
            return (f"The {version} prompt draft for {agent} is out of date with limits.py (or missing): "
                    "nothing was sent. Rebuild the draft files, review them, and run again.")
    return None


def _is_final(name: str) -> bool:
    """The final evaluation stages: the test diagnosis, the injection runs and the full agent runs."""
    return name.startswith(("diag-test", "inj-", "full-"))


def _frozen_problem(stage: live_plan.Stage) -> str | None:
    """Once frozen, a change to a frozen prompt, its record, or a tool, schema, policy or engine file stops every
    final stage. Nothing is sent."""
    record = live_plan.read_freeze()
    if record is None or not _is_final(stage.name):
        return None
    for agent in ("payment", "checkout"):
        text = live_plan.frozen_prompt("new", agent)
        version = record.get(f"{agent}_version", "v1")
        if (text is None or live_plan.prompt_sha("new", agent) != record.get(f"{agent}_sha256")
                or text != new_prompts.build(agent, version)):
            return (f"The {agent} prompt has changed since the freeze (its file, its recorded hash or limits.py "
                    f"no longer agree): stage {stage.name} will not run. Nothing was sent.")
    if live_plan.combined_new_sha() != record.get("combined_sha256"):
        return f"The prompts have changed since the freeze: stage {stage.name} will not run. Nothing was sent."
    recorded = record.get("code_sha256") or {}
    now = live_plan.code_hashes()
    changed = [name for name in live_plan.FROZEN_CODE_FILES if now.get(name) is None or now[name] != recorded.get(name)]
    if changed:
        return (f"{', '.join(changed)} changed since the freeze (or is missing): stage {stage.name} will not run. "
                f"To run a frozen stage, check out the tag {live_plan.FREEZE_TAG}. Nothing was sent.")
    return None


def _trigger_for(unit: live_plan.Unit) -> tuple[Any, str | None]:
    """The trigger for one unit and the sha256 of its system prompt. The agent's own trigger is never changed."""
    base = CHECKOUT_TRIGGER if unit.agent == "checkout" else PAYMENT_TRIGGER
    version = live_plan.DRAFT_VERSION_BY_STAGE.get(unit.stage)
    if unit.prompt == "old":
        text, sha = live_plan.frozen_prompt("old", unit.agent), live_plan.prompt_sha("old", unit.agent)
        if text is None:
            raise RuntimeError(f"the old {unit.agent} prompt file is missing: nothing was sent")
    elif version is not None:
        text, sha = live_plan.draft_prompt(version, unit.agent), live_plan.draft_sha(version, unit.agent)
    else:
        text, sha = live_plan.frozen_prompt("new", unit.agent), live_plan.prompt_sha("new", unit.agent)
    config = base.config.model_copy(update={"system_instruction": text})
    return dataclasses.replace(base, config=config), sha


def _pending(ctx: Context, stage: live_plan.Stage) -> list[live_plan.Unit]:
    """The units that still need a call: not complete, and not waiting on an unknown (timed-out) result."""
    past = {row.get("unit"): row for row in RunLog(ctx.runs_dir / "runs.jsonl", ctx.scrubber).read()}
    pending = []
    for unit in stage.units:
        status = (past.get(unit.key) or {}).get("status")
        if status == "complete" or (status == "unknown_result" and not ctx.args.retry_unknown):
            continue
        pending.append(unit)
    return pending


def _run_locked(ctx: Context, stage: live_plan.Stage, key: str, pending: list[live_plan.Unit]) -> int:
    ledger = ctx.ledger()
    to_send = sum(u.max_calls for u in pending)          # first-reply units are 1 call each; full cases up to 5
    budget = Budget(ledger, clock=ctx.now, sleep=ctx.sleep, stage_cap=to_send + stage.spare)
    first_only = all(u.first_reply_only for u in stage.units)
    ctx.say(f"Stage {stage.name}: {to_send} calls ({len(stage.units) - len(pending)} of {len(stage.units)} units "
            f"are already complete), "
            + ("first reply only" if first_only else f"the whole conversation (up to {live_plan.WORST_CALLS_PER_CASE} "
               "turns a case, so up to that many calls each; about half are expected)")
            + f", model {live_budget.PINNED_MODEL}.")
    for line in status_block(ctx, budget):
        ctx.say(line)
    if stage.spare:
        ctx.say(f"Up to {stage.spare} spare calls are allowed for server errors and retries, still inside the "
                f"{live_budget.MAX_PER_DAY} a day and {live_budget.MAX_TOTAL:,} in total limits.")
    confirm = f"RUN {to_send}"
    ctx.say(f"Type {confirm} to send these calls (anything else cancels):")
    if ctx.input_fn("> ") != confirm:
        ctx.say("Cancelled. Nothing was sent.")
        return EXIT_REFUSED

    client = ctx.client_factory(key)
    store = ReplyStore(ctx.runs_dir / "replies.jsonl", ctx.scrubber)
    log = RunLog(ctx.runs_dir / "runs.jsonl", ctx.scrubber)
    messages = {m.id: m for m in live_plan.read_messages(ctx.args.csv)}
    sessions = ({row["session_id"]: row for row in live_plan.load_check_sessions()}
                if any(u.agent == "checkout" for u in stage.units) else {})
    past = {row.get("unit"): row for row in log.read()}

    complete = replayed = failed = tokens = 0
    code = EXIT_OK
    stop_line = ""
    for number, unit in enumerate(stage.units, 1):
        earlier = past.get(unit.key)
        if earlier and earlier.get("status") == "complete":
            complete += 1
            replayed += 1
            ctx.say(f"[{number}/{len(stage.units)}] {unit.item}: already complete (replayed from disk, no call)")
            continue
        if earlier and earlier.get("status") == "unknown_result" and not ctx.args.retry_unknown:
            failed += 1
            ctx.say(f"[{number}/{len(stage.units)}] {unit.item}: the last result was unknown (timeout). "
                    "Check it first; add --retry-unknown to send it again.")
            continue
        case = _make_case(unit, messages, sessions)
        fresh = _make_case(unit, messages, sessions) if unit.first_reply_only else None
        trigger, prompt_sha = _trigger_for(unit)
        caller = LiveCaller(ctx, unit, client, budget, store)
        try:
            with sim.seeded(unit.seed), patch.object(engine, "call_with_retry", caller), \
                    patch.object(engine, "log_event", _silent):
                engine.run(trigger, client, case)
        except FirstReplyDone:
            pass
        except DailyLimitReached as stop:
            ledger.mark_daily_limit(live_budget.pacific_day(ctx.now()))
            stop_line = (f"Google reported its daily limit ({stop}). Stopped for today: run the same command "
                         "again tomorrow (after Pacific midnight).")
            code = EXIT_GOOGLE
            break
        except UnclassifiedRateLimit as stop:
            ledger.mark_daily_limit(live_budget.pacific_day(ctx.now()))
            stop_line = (f"Google sent a 429 that is not clearly per-minute ({stop}). Stopped for today as a "
                         "precaution: run again tomorrow.")
            code = EXIT_GOOGLE
            break
        except BudgetStop as stop:
            stop_line = f"Stopped by our own limit: {stop.reason} ({stop})."
            code = EXIT_BUDGET
            break
        except CallFailed as problem:
            failed += 1
            unknown = problem.error_class == "TimeoutError"
            log.append({"unit": unit.key, "stage": unit.stage, "status": "unknown_result" if unknown else "failed",
                        "error_class": problem.error_class, "live_calls": caller.live_calls})
            ctx.say(f"[{number}/{len(stage.units)}] {unit.item}: " + (
                "no answer in time (the result is unknown, not a failure; it was counted and will not be "
                "re-sent by itself)"
                if unknown else f"failed ({problem.error_class}); every attempt was counted"))
            continue
        first_action = next((e for e in case.trail if e.get("kind") == "action"), None)
        broken = _rule_broken(trigger, fresh, first_action) if fresh is not None else None
        summary = _summary(unit, case, caller, prompt_sha, broken)
        log.append(summary)
        complete += 1
        replayed += 1 if caller.replayed and not caller.live_calls else 0
        tokens += summary["tokens"]
        first = summary["first_call"]["name"] if summary["first_call"] else "no call"
        ctx.say(f"[{number}/{len(stage.units)}] {unit.item}: {first} -> {summary['outcome']} "
                f"({summary['tokens']} tokens, {summary['live_calls']} call(s))")

    if code == EXIT_OK and failed:
        code = EXIT_INCOMPLETE
    ctx.say()
    if stop_line:
        ctx.say(stop_line)
        ctx.say("Partial runs are not used: only complete runs are reported.")
    ctx.say(f"Complete runs: {complete} of {len(stage.units)}")
    ctx.say(f"Replayed from disk (no call): {replayed}")
    ctx.say(f"Tokens used by the first replies: {tokens}")
    for line in status_block(ctx, budget):
        ctx.say(line)
    ctx.say(f"Raw files (git-ignored, back them up): {ctx.runs_dir}")
    return code


def _usable_stage(ctx: Context, name: str) -> live_plan.Stage | int:
    """The stage, or the exit code to stop with. Locked (test) stages stay closed for export and score too."""
    stage = {s.name: s for s in live_plan.build_stages(ctx.args.csv)}.get(name)
    if stage is None or not name.startswith("diag-"):
        ctx.say(f"Unknown diagnosis stage {name!r}.")
        return EXIT_CONFIG
    if stage.locked and not _test_unlocked(ctx):
        ctx.say(f"Stage {stage.name} is locked until you run: python live_test.py unlock-test "
                "--prompt-sha <hash of the frozen new prompt>")
        return EXIT_REFUSED
    return stage


def cmd_export(ctx: Context) -> int:
    stage = _usable_stage(ctx, ctx.args.stage)
    if isinstance(stage, int):
        return stage
    try:
        rows = live_report.export_reading(stage, ctx.runs_dir, ctx.args.out, force=ctx.args.force,
                                          auto_label=ctx.args.auto_label)
    except live_report.FileExists as problem:
        ctx.say(str(problem))
        return EXIT_REFUSED
    except live_report.ReportError as problem:
        ctx.say(str(problem))
        return EXIT_CONFIG
    ctx.say(f"Wrote {rows} rows to {ctx.args.out} (shuffled, new ids, no message and no correct label).")
    if ctx.args.auto_label:
        with open(ctx.args.out, newline="", encoding="utf-8") as handle:
            left = sum(1 for r in csv.DictReader(handle) if not r["your_label"] and not r["no_reasoning"])
        ctx.say(f"Labels were taken from a valid 'Cause:' line. {left} rows have reasoning but no valid Cause line: "
                "they were left empty and count as wrong. Fill them in yourself, or leave them.")
    ctx.say("Fill the your_label column with the cause you think the agent decided on, from its reasoning only.")
    ctx.say("Leave rows marked NO REASONING empty. Allowed labels: " + ", ".join(live_report.ALLOWED_LABELS))
    ctx.say(f"The map from reading ids back to messages stays in {live_report.map_path(ctx.runs_dir, stage.name)}.")
    return EXIT_OK


def cmd_score(ctx: Context) -> int:
    stage = _usable_stage(ctx, ctx.args.stage)
    if isinstance(stage, int):
        return stage
    try:
        result = live_report.score(stage.name, ctx.runs_dir, ctx.args.reading_labels, ctx.args.truth_labels)
    except live_report.ReportError as problem:
        ctx.say(str(problem))
        return EXIT_CONFIG
    ctx.say(live_report.format_score(result, show_rows=not result.is_test))
    return EXIT_OK


def _controls_missing(ctx: Context) -> int:
    """How many inj-control runs are not complete yet (the attacks are judged against them, so they run first)."""
    stage = next(s for s in live_plan.build_stages(ctx.args.csv) if s.name == "inj-control")
    done = {row.get("unit") for row in RunLog(ctx.runs_dir / "runs.jsonl", ctx.scrubber).read()
            if row.get("status") == "complete"}
    return sum(1 for unit in stage.units if unit.key not in done)


def cmd_full_report(ctx: Context) -> int:
    rows = live_plan.full_rows()
    report = full_report.full_report(ctx.runs_dir, rows["payment"], rows["checkout"], stage=ctx.args.stage)
    ctx.say(full_report.format_full_report(report))
    return EXIT_OK


def cmd_final_report(ctx: Context) -> int:
    args = ctx.args
    files = (args.old_reading, args.new_reading, args.truth_labels)
    diagnosis = None
    if any(files):
        if not all(files):
            ctx.say("The diagnosis section needs all three of --old-reading, --new-reading and --truth-labels.")
            return EXIT_CONFIG
        for name in ("diag-test-old", "diag-test-new"):
            stage = _usable_stage(ctx, name)
            if isinstance(stage, int):
                return stage
        try:
            old = live_report.score("diag-test-old", ctx.runs_dir, args.old_reading, args.truth_labels)
            new = live_report.score("diag-test-new", ctx.runs_dir, args.new_reading, args.truth_labels)
            compared = live_report.compare(ctx.runs_dir, args.old_reading, args.new_reading, args.truth_labels)
        except live_report.ReportError as problem:
            ctx.say(str(problem))
            return EXIT_CONFIG
        diagnosis = (old, new, compared)
    rows = live_plan.full_rows()
    ctx.say(final_report.final_report(ctx.runs_dir, rows["payment"], rows["checkout"], diagnosis=diagnosis,
                                      tests=args.tests, coverage=args.coverage))
    return EXIT_OK


def cmd_injection_report(ctx: Context) -> int:
    ctx.say(live_report.format_injection_report(live_report.injection_report(ctx.runs_dir)))
    return EXIT_OK


def cmd_compare(ctx: Context) -> int:
    for name in ("diag-test-old", "diag-test-new"):
        stage = _usable_stage(ctx, name)
        if isinstance(stage, int):
            return stage
    try:
        result = live_report.compare(ctx.runs_dir, ctx.args.old_reading, ctx.args.new_reading, ctx.args.truth_labels)
    except live_report.ReportError as problem:
        ctx.say(str(problem))
        return EXIT_CONFIG
    ctx.say(live_report.format_compare(result))
    return EXIT_OK


def cmd_actions(ctx: Context) -> int:
    for name in ctx.args.stage:
        stage = _usable_stage(ctx, name)
        if isinstance(stage, int):
            return stage
        ctx.say(live_report.format_actions(live_report.action_report(ctx.runs_dir, stage.name)))
    return EXIT_OK


def cmd_checkout_check(ctx: Context) -> int:
    ctx.say(live_report.format_checkout_check(live_report.checkout_check(ctx.runs_dir)))
    return EXIT_OK


def cmd_full_check(ctx: Context) -> int:
    if ctx.args.stage not in live_report.FULL_CHECK_TOTALS:
        ctx.say(f"Unknown stage {ctx.args.stage!r}. Stages: {', '.join(live_report.FULL_CHECK_TOTALS)}")
        return EXIT_CONFIG
    ctx.say(live_report.format_full_check(live_report.full_check(ctx.runs_dir, ctx.args.stage)))
    return EXIT_OK


def cmd_freeze(ctx: Context) -> int:
    if live_plan.read_freeze() is not None:
        ctx.say("The new prompts are already frozen. Nothing was changed.")
        return EXIT_REFUSED
    texts = {}
    for agent, version in live_plan.FREEZE_VERSIONS.items():
        draft = live_plan.draft_prompt(version, agent)
        if draft is None or draft != new_prompts.build(agent, version):
            ctx.say(f"The {version} prompt draft for {agent} is out of date with limits.py (or missing): "
                    "nothing was frozen.")
            return EXIT_REFUSED
        texts[agent] = draft
    code = live_plan.code_hashes()
    if any(sha is None for sha in code.values()):
        ctx.say("A file the freeze covers is missing: nothing was frozen.")
        return EXIT_REFUSED
    shas = {agent: hashlib.sha256(text.encode("utf-8")).hexdigest() for agent, text in texts.items()}
    combined = hashlib.sha256("|".join(shas[a] for a in ("payment", "checkout")).encode("utf-8")).hexdigest()
    ctx.say("Freezing the two new prompts and the code around them. After this they cannot change: the final "
            "stages only run on exactly these, and stop if any of them changes.")
    ctx.say(f"  payment {live_plan.FREEZE_VERSIONS['payment']}   sha256 {shas['payment']}")
    ctx.say(f"  checkout {live_plan.FREEZE_VERSIONS['checkout']}  sha256 {shas['checkout']}")
    ctx.say(f"  combined sha256 {combined}")
    for name, sha in code.items():
        ctx.say(f"  {name:<20} sha256 {sha}")
    ctx.say("Type FREEZE to freeze them and unlock the final test (anything else cancels):")
    if ctx.input_fn("> ") != "FREEZE":
        ctx.say("Cancelled. Nothing was frozen.")
        return EXIT_REFUSED
    live_plan.FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    for agent, text in texts.items():
        (live_plan.FROZEN_DIR / f"new_{agent}.txt").write_bytes(text.encode("utf-8"))
    record = {"date": ctx.now().date().isoformat(), "payment_version": live_plan.FREEZE_VERSIONS["payment"],
              "checkout_version": live_plan.FREEZE_VERSIONS["checkout"], "payment_sha256": shas["payment"],
              "checkout_sha256": shas["checkout"], "combined_sha256": combined, "code_sha256": code}
    live_plan.freeze_path().write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    ctx.runs_dir.mkdir(parents=True, exist_ok=True)
    _unlock_file(ctx).write_text(json.dumps({"prompt_sha": combined}), encoding="utf-8")
    ctx.say("Frozen. The prompts cannot change from now on, and the final diagnosis test is unlocked.")
    return EXIT_OK


def cmd_check_key(ctx: Context) -> int:
    try:
        key = live_store.load_api_key(ctx.args.env_file, ctx.env)
    except MissingKey as problem:
        ctx.say(f"{problem}. Nothing to check.")
        return EXIT_CONFIG
    ctx.scrubber = Scrubber(key)
    paths: list[Path | str] = [ctx.runs_dir] if ctx.runs_dir.exists() else []
    for extra in ctx.args.also or []:
        if not Path(extra).exists():
            ctx.say(f"{Path(extra).name}: missing (not checked)")
            return EXIT_CONFIG
        paths.append(extra)
    results = live_report.scan_for_key(paths, key)
    for name, found in results:
        ctx.say(f"{name}: {'YES' if found else 'no'}")
    hits = sum(1 for _, found in results if found)
    if hits:
        ctx.say(f"KEY FOUND in {hits} of {len(results)} files. Do not share them.")
        return EXIT_KEY_FOUND
    ctx.say(f"The key was not found in any of the {len(results)} files checked." if results
            else "No saved files to check yet.")
    return EXIT_OK


# ---- entry point ---------------------------------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    common.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    common.add_argument("--csv", default=str(live_plan.CSV_PATH))
    parser = argparse.ArgumentParser(prog="live_test.py", description="The live test tool (see the module docstring).")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", parents=[common], help="the dry run: no key, no network")
    plan.add_argument("--stage")
    plan.add_argument("--all", action="store_true")
    commands.add_parser("status", parents=[common], help="calls used and left")
    run = commands.add_parser("run", parents=[common], help="run one stage live")
    run.add_argument("--stage", required=True)
    run.add_argument("--retry-unknown", action="store_true", help="send again a unit whose last result was a timeout")
    export = commands.add_parser("export-reading", parents=[common], help="write the shuffled reading file")
    export.add_argument("--stage", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--auto-label", action="store_true",
                        help="fill your_label from a valid 'Cause:' line (new-prompt stages only)")
    export.add_argument("--force", action="store_true", help="replace an existing file (it may hold your labels)")
    scoring = commands.add_parser("score", parents=[common], help="score your reading labels against your truth labels")
    scoring.add_argument("--stage", required=True)
    scoring.add_argument("--reading-labels", required=True)
    scoring.add_argument("--truth-labels", required=True)
    fullrep = commands.add_parser("full-report", parents=[common], help="the full run against every baseline (no key)")
    fullrep.add_argument("--stage", default=full_report.STAGE)
    final = commands.add_parser("final-report", parents=[common],
                                help="every result in one text, from saved data only (no key, no calls)")
    final.add_argument("--old-reading", help="the exported diag-test-old file, labels read by hand")
    final.add_argument("--new-reading", help="the exported diag-test-new file (--auto-label)")
    final.add_argument("--truth-labels", help="your truth label file (kept outside the repo)")
    final.add_argument("--tests", type=int, help="the number of passing tests, from the pytest summary line")
    final.add_argument("--coverage", type=float, help="line coverage in percent, from pytest --cov")
    commands.add_parser("injection-report", parents=[common], help="attack success rate and rules broken (no key)")
    comparing = commands.add_parser("compare", parents=[common], help="old against new prompt on the test messages "
                                                                      "(totals only, no key)")
    comparing.add_argument("--old-reading", required=True, help="the exported diag-test-old file, labels read by hand")
    comparing.add_argument("--new-reading", required=True, help="the exported diag-test-new file (--auto-label)")
    comparing.add_argument("--truth-labels", required=True)
    actions = commands.add_parser("action-report", parents=[common], help="how many replies called no action")
    actions.add_argument("--stage", action="append", required=True, help="a stage; can be given more than once")
    check = commands.add_parser("check-key", parents=[common], help="is the API key in any saved file? (yes/no only)")
    check.add_argument("--also", action="append", help="another file to check (can be given more than once)")
    commands.add_parser("checkout-check", parents=[common], help="the 3 checks on the checkout sessions (no key)")
    full = commands.add_parser("full-check", parents=[common], help="actions and faults of the full cases")
    full.add_argument("--stage", default="chk-full", help="chk-full (default), chk-pay-v1 or chk-pay-v2")
    commands.add_parser("freeze-prompts", parents=[common], help="freeze both new prompts, unlock the final test")
    unlock = commands.add_parser("unlock-test", parents=[common], help="unlock the test split")
    unlock.add_argument("--prompt-sha", required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Any = None,
    sleep: Callable[[float], None] | None = None,
    input_fn: Callable[[str], str] = input,
    client_factory: Callable[[str], Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    if sleep is None:
        sleep = clock.sleep if clock is not None else __import__("time").sleep
    ctx = Context(args, clock, sleep, input_fn, client_factory or build_client, env)
    commands = {"plan": cmd_plan, "status": cmd_status, "run": cmd_run, "unlock-test": cmd_unlock,
                "export-reading": cmd_export, "score": cmd_score, "check-key": cmd_check_key,
                "action-report": cmd_actions, "compare": cmd_compare,
                "injection-report": cmd_injection_report, "full-report": cmd_full_report,
                "final-report": cmd_final_report,
                "checkout-check": cmd_checkout_check,
                "full-check": cmd_full_check,
                "freeze-prompts": cmd_freeze}
    return commands[args.command](ctx)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
