"""
The rules-first test: run by the OWNER only. It compares the AI with fixed rules on 160 new cases.

    python rules_first_test.py status                                   what is done, calls used and left (no key)
    python rules_first_test.py dev-check                                LIVE: a small check on old development messages
    python rules_first_test.py freeze --claude FILE --chatgpt FILE      record the fingerprints, once (no key)
    python rules_first_test.py run --claude FILE --chatgpt FILE         LIVE: the full run. Stop and start it freely
    python rules_first_test.py report --claude FILE --chatgpt FILE      the results, once every run is finished (no key)

The limits, pacing, saving, resuming and the key handling are those of live_test.py (live_budget.py, live_store.py),
with the same call ledger, so both tools share one daily limit. Replies are saved in backend/live_runs/rules_first/,
which git ignores. No command shows a result of a single case, and none shows accuracy or recovery before every run is
finished.
"""
import argparse
import contextlib
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types

import check_messages
import live_budget
import live_plan
import live_store
import live_test
import rules_first
import rules_first_cases as rf
import rules_first_score as score
import sim
from agent import PAYMENT_TRIGGER
from live_budget import Budget, BudgetStop, LockHeld, RunLock
from live_store import MissingKey, ReplyStore, RunLog, Scrubber
from live_test import EXIT_BUDGET, EXIT_CONFIG, EXIT_GOOGLE, EXIT_INCOMPLETE, EXIT_OK, EXIT_REFUSED
from llm_client import DailyLimitReached, UnclassifiedRateLimit
from schemas import InvalidArguments, validate_action

FOLDER = "rules_first"                       # inside live_runs
MAX_CALLS = {"B": 2, "A": 5, "current": 5}   # B asks at most twice; the others have the engine's 5 turns
EXPECTED_CALLS = {"B": 1.0, "A": 1.9, "current": 1.7}      # from the last live runs
SPARE_CALLS = 30                             # for server errors and retries in the full run
DEV_CALLS = 20                               # the most the small check may ever send, over all its runs
ASK_AGAIN_MESSAGES = 3                       # old messages for the check of version A's "ask again" message
SCRIPTED_TURN = "The payment did not go through. I need to think about what to do next."      # it chose no action
FAILURES_IN_A_ROW = 3                        # then stop: something is wrong, and every try costs a call


@dataclass(frozen=True)
class Job:
    unit: live_plan.Unit
    strategy: str
    case: rf.Case
    cause: str
    ask_again: bool = False         # the small check only: the first turn is SCRIPTED_TURN, the second one is live


def _job(strategy: str, case: rf.Case, cause: str, key: str, stage: str) -> Job:
    prompt = "cause" if strategy == "B" else "v2"
    unit = live_plan.Unit(key, stage, "payment", prompt, case.id, 1, MAX_CALLS[strategy], EXPECTED_CALLS[strategy],
                          False, rf.LUCK_SEED)
    return Job(unit, strategy, case, cause)


def full_jobs(test: rf.TestSet, freeze_id: str) -> list[Job]:
    """Version B first, because the main measure needs only that. A clear code needs no call in A or B."""
    return [_job(strategy, case, test.answers[case.id].cause, score.unit_key(freeze_id, strategy, case.id), "rf-full")
            for strategy, cases in (("B", test.messy), ("A", test.messy), ("current", test.clear)) for case in cases]


def dev_jobs(csv_path: Path | str) -> list[Job]:
    """The key holds a fingerprint of the request, so a changed prompt is sent again and an unchanged one is not."""
    cases = rf.dev_cases(csv_path)
    jobs = []
    asking = rules_first.trigger_for("A")
    for case in cases[:ASK_AGAIN_MESSAGES]:         # first, so the check of version B can never use up their calls
        text = asking.first_message(case.fresh())
        request = rf._sha([text, SCRIPTED_TURN, rules_first.ASK_FOR_ACTION.ask_again,
                           asking.config.model_dump(mode="json")])[:12]
        unit = live_plan.Unit(f"rf-dev-ask|{request}|{case.id}", "rf-dev", "payment", "v2", case.id, 1, 1, 1.0,
                              False, rf.LUCK_SEED)
        jobs.append(Job(unit, "A", case, "", ask_again=True))
    for case in cases:
        trigger = rules_first.trigger_for("B")
        text = trigger.first_message(case.fresh())
        request = rf._sha([text, trigger.config.model_dump(mode="json")])[:12]
        jobs.append(_job("B", case, "", f"rf-dev|{request}|{case.id}", "rf-dev"))
    return jobs


# ---- running -----------------------------------------------------------------------------------------------------

def _files(ctx: live_test.Context) -> tuple[ReplyStore, RunLog]:
    folder = ctx.runs_dir / (ctx.folder or FOLDER)      # attack_test.py uses this runner with its own folder
    return ReplyStore(folder / "replies.jsonl", ctx.scrubber), RunLog(folder / "runs.jsonl", ctx.scrubber)


def _statuses(ctx: live_test.Context) -> dict[str, str]:
    """The last status of every unit: complete, failed, crashed or unknown_result. A call that was sent and never came
    back (the program was stopped while waiting) is unknown too, and is not sent again by itself."""
    store, log = _files(ctx)
    found = {row["unit"]: row["status"] for row in log.read() if "unit" in row and "status" in row}
    ledger = ctx.ledger()
    lost = set(ledger.unknown_results())
    if lost:
        saved = store.keys()
        for event in ledger._read():
            unit = event.get("unit")
            if (event.get("event") == "sent" and event.get("id") in lost and unit and found.get(unit) != "complete"
                    and f"{unit}|t{event.get('turn')}" not in saved):
                found[unit] = "unknown_result"
    return found


class _Checked(Exception):
    """The one live reply of an "ask again" check was read and handled, so its case goes no further."""


def _after_no_action(caller: live_test.LiveCaller) -> Callable[..., Any]:
    """A model whose first turn is scripted and chose no action. The real engine then sends the real "ask again"
    message, which is the one live call."""
    turns = 0

    def model(client: Any, contents: Any, config: Any) -> Any:
        nonlocal turns
        turns += 1
        if turns == 1:
            part = types.Part.from_text(text=SCRIPTED_TURN)
            return types.GenerateContentResponse(
                candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))])
        if turns == 2:
            return caller(client, contents, config)
        raise _Checked

    return model


def _run_job(ctx: live_test.Context, job: Job, client: Any, budget: Budget, store: ReplyStore) -> live_test.LiveCaller:
    caller = live_test.LiveCaller(ctx, job.unit, client, budget, store)
    model = _after_no_action(caller) if job.ask_again else caller
    with sim.seeded(rf.LUCK_SEED), contextlib.suppress(_Checked):
        score.run_engine(job.strategy, job.case, job.cause, model)
    return caller


def _send(ctx: live_test.Context, jobs: list[Job], cap_extra: int, calls_left: int | None = None,
          call_cap: int = DEV_CALLS) -> tuple[int, int]:
    """Run every unfinished job, with at most `calls_left` calls if given. Returns (exit code, calls sent).
    Says nothing about any answer."""
    before = _statuses(ctx)
    skipped = [j for j in jobs if before.get(j.unit.key) == "unknown_result" and not ctx.args.retry_unknown]
    todo = [j for j in jobs if before.get(j.unit.key) != "complete" and j not in skipped]
    if skipped:
        ctx.say(f"{len(skipped)} unit(s) got no answer in time last time. That is an unknown result, not a failure, so "
                "they are not sent again by themselves. Add --retry-unknown to send them again.")
    if not todo:
        ctx.say("Nothing to send." if skipped else "Everything is already finished. Nothing to send.")
        return (EXIT_INCOMPLETE if skipped else EXIT_OK), 0
    if calls_left is not None and calls_left <= 0:
        ctx.say(f"All {call_cap} calls of this check are used. Nothing was sent.")
        return EXIT_BUDGET, 0
    try:
        key = live_store.load_api_key(ctx.args.env_file, ctx.env)
    except MissingKey as problem:
        ctx.say(f"{problem}. Put GEMINI_API_KEY=... in backend/.env and run again.")
        return EXIT_CONFIG, 0
    ctx.scrubber = Scrubber(key)
    lock = RunLock(ctx.runs_dir / ".lock")          # the same lock as live_test.py: one live run at a time
    try:
        lock.acquire()
    except LockHeld as problem:
        ctx.say(str(problem))
        return EXIT_REFUSED, 0
    try:
        most = sum(j.unit.max_calls for j in todo)
        if calls_left is not None:
            most = min(most, calls_left)
        budget = Budget(ctx.ledger(), clock=ctx.now, sleep=ctx.sleep, stage_cap=most + cap_extra)
        code = _send_locked(ctx, todo, len(jobs), most, cap_extra, key, budget)
        if code == EXIT_OK and skipped:
            code = EXIT_INCOMPLETE                  # the skipped units still have no result
        return code, budget.sent_this_run
    finally:
        lock.release()


def _send_locked(ctx: live_test.Context, todo: list[Job], total: int, most: int, extra: int, key: str,
                 budget: Budget) -> int:
    ctx.say(f"{total - len(todo)} of {total} runs are finished or waiting. {len(todo)} to go: about "
            f"{sum(j.unit.expected_calls for j in todo):.0f} calls expected, {most} at most"
            + (f", plus up to {extra} for server errors" if extra else "") + f". Model {live_budget.PINNED_MODEL}.")
    for line in live_test.status_block(ctx, budget):
        ctx.say(line)
    confirm = f"RUN {len(todo)}"
    ctx.say(f"Type {confirm} to start (anything else cancels):")
    if ctx.input_fn("> ") != confirm:
        ctx.say("Cancelled. Nothing was sent.")
        return EXIT_REFUSED
    client = ctx.client_factory(key)
    store, log = _files(ctx)
    code, in_a_row, finished = EXIT_OK, 0, 0
    for number, job in enumerate(todo, 1):
        where = f"[{number}/{len(todo)}]"
        try:
            caller = _run_job(ctx, job, client, budget, store)
        except (DailyLimitReached, UnclassifiedRateLimit):
            ctx.ledger().mark_daily_limit(live_budget.pacific_day(ctx.now()))
            ctx.say("Google's limit was reached. Run the same command again tomorrow (after Pacific midnight).")
            code = EXIT_GOOGLE
            break
        except BudgetStop as stop:
            ctx.say(f"Stopped by our own limit: {stop.reason} ({stop})."
                    + ("" if stop.reason == "stage_cap" and job.unit.stage != "rf-full"
                       else " Run the same command again later."))
            code = EXIT_BUDGET
            break
        except KeyboardInterrupt:
            ctx.say("Stopped by you. Run the same command again to continue.")
            code = EXIT_INCOMPLETE
            break
        except live_test.CallFailed as problem:
            unknown = problem.error_class == "TimeoutError"
            status, why = ("unknown_result", "no answer in time") if unknown else ("failed", problem.error_class)
        except Exception as problem:             # our own code crashed on this reply: never the model's fault
            status, why = "crashed", type(problem).__name__
        else:
            log.append({"unit": job.unit.key, "stage": job.unit.stage, "status": "complete", "turns": caller.turn})
            finished, in_a_row = finished + 1, 0
            ctx.say(f"{where} finished")
            continue
        log.append({"unit": job.unit.key, "stage": job.unit.stage, "status": status, "error_class": why})
        ctx.say(f"{where} not finished: {status} ({why})")
        code, in_a_row = EXIT_INCOMPLETE, in_a_row + 1
        if in_a_row >= FAILURES_IN_A_ROW:
            ctx.say(f"Stopped: {in_a_row} runs in a row did not finish. Check the reason before trying again.")
            break
    ctx.say(f"Finished in this run: {finished} of {len(todo)}. Calls sent: {budget.sent_this_run}.")
    for line in live_test.status_block(ctx, budget):
        ctx.say(line)
    return code


# ---- commands ----------------------------------------------------------------------------------------------------

def _load(ctx: live_test.Context) -> rf.TestSet | None:
    """The cases, only if the format checker finds no problem. It prints row numbers and problem types only."""
    if check_messages.main([ctx.args.claude, ctx.args.chatgpt]) != 0:
        ctx.say("The message files did not pass the format check. Nothing was done.")
        return None
    return rf.build(ctx.args.claude, ctx.args.chatgpt)


def _frozen(ctx: live_test.Context, test: rf.TestSet) -> dict[str, Any] | None:
    record = rf.read_freeze()
    if record is None:
        ctx.say("There is no freeze yet. Run the freeze command first. Nothing was done.")
        return None
    changed = rf.changed_since(record, test)
    if changed:
        ctx.say(f"Changed since the freeze: {', '.join(changed)}. Nothing was done.")
        return None
    return record


def cmd_status(ctx: live_test.Context) -> int:
    record = rf.read_freeze()
    ctx.say(f"Frozen on {record['date']} (freeze {record['id']})." if record else "Not frozen yet.")
    if record:
        prefix = f"rf|{record['id']}|"
        mine = [status for unit, status in _statuses(ctx).items() if unit.startswith(prefix)]
        total = 2 * rf.MESSY + rf.CLEAR
        ctx.say(f"Full run: {mine.count('complete')} of {total} finished, "
                f"{mine.count('unknown_result')} with no answer in time, "
                f"{mine.count('failed') + mine.count('crashed')} failed.")
    for line in live_test.status_block(ctx):
        ctx.say(line)
    return EXIT_OK


def _is_action(response: Any) -> bool:
    """The reply calls one of the payment actions with valid arguments. Which one is never shown."""
    calls = response.function_calls or []
    try:
        return bool(calls) and bool(validate_action(PAYMENT_TRIGGER.actions, calls[0].name, calls[0].args))
    except InvalidArguments:
        return False


def cmd_dev_check(ctx: live_test.Context) -> int:
    if rf.read_freeze() is not None:
        ctx.say("The test is already frozen, so this check is over. Nothing was sent.")
        return EXIT_REFUSED
    ctx.say("Small check on old development messages. It only looks for crashes and unreadable replies.")
    jobs = dev_jobs(ctx.args.csv)
    used = sum(e.get("event") == "sent" and e.get("stage") == "rf-dev" for e in ctx.ledger()._read())
    code, sent = _send(ctx, jobs, 0, DEV_CALLS - used)
    statuses = _statuses(ctx)
    mine = [statuses.get(j.unit.key) for j in jobs]
    if code in (EXIT_CONFIG, EXIT_REFUSED):
        return code
    store, _ = _files(ctx)
    asked, named = ([r for j in jobs if j.ask_again is ask for t in (1, 2)
                     if (r := store.load(f"{j.unit.key}|t{t}")) is not None] for ask in (True, False))
    asked_bad = sum(not _is_action(r) for r in asked)
    named_bad = sum(rules_first._named_cause(r) is None for r in named)
    unreadable = asked_bad + named_bad
    ctx.say()
    ctx.say(f"Checks: {len(jobs)}. Finished: {mine.count('complete')}.")
    ctx.say(f"Crashes in our code: {mine.count('crashed')}")
    ctx.say(f"Calls that failed: {mine.count('failed')}. No answer in time: {mine.count('unknown_result')}")
    ctx.say(f"Version B, unreadable replies: {named_bad} of {len(named)}")
    ctx.say(f"Version A, \"ask again\" message: {len(asked)} of {ASK_AGAIN_MESSAGES} calls worked, "
            f"unreadable replies: {asked_bad} of {len(asked)}")
    ctx.say(f"Calls used now: {sent}. In all runs of this check: {used + sent} of {DEV_CALLS}.")
    return EXIT_INCOMPLETE if code == EXIT_OK and unreadable else code


def cmd_freeze(ctx: live_test.Context) -> int:
    record = rf.read_freeze()
    if record is not None:
        ctx.say(f"Already frozen on {record['date']}. Nothing was changed.")
        return EXIT_REFUSED
    test = _load(ctx)
    if test is None:
        return EXIT_CONFIG
    names = [name for name in rf.fingerprints(test) if name != "code"]
    ctx.say(f"This records fingerprints of: {', '.join(names)}, and {len(rf.CODE_FILES)} code files.")
    ctx.say("After this, the full run refuses to start if any of them changes. No message and no answer is saved.")
    ctx.say("Type FREEZE to freeze (anything else cancels):")
    if ctx.input_fn("> ") != "FREEZE":
        ctx.say("Cancelled. Nothing was frozen.")
        return EXIT_REFUSED
    record = rf.write_freeze(test, ctx.now())
    ctx.say(f"Frozen (freeze {record['id']}). Saved in {rf.FREEZE_PATH.name}: commit it before the full run.")
    return EXIT_OK


def cmd_run(ctx: live_test.Context) -> int:
    test = _load(ctx)
    if test is None:
        return EXIT_CONFIG
    record = _frozen(ctx, test)
    if record is None:
        return EXIT_REFUSED
    jobs = full_jobs(test, record["id"])
    code, _ = _send(ctx, jobs, SPARE_CALLS)
    statuses = _statuses(ctx)
    if all(statuses.get(j.unit.key) == "complete" for j in jobs):
        ctx.say("Every live run is finished. Now run the report command.")
    return code


def cmd_report(ctx: live_test.Context) -> int:
    test = _load(ctx)
    if test is None:
        return EXIT_CONFIG
    record = _frozen(ctx, test)
    if record is None:
        return EXIT_REFUSED
    jobs, statuses = full_jobs(test, record["id"]), _statuses(ctx)
    done = sum(statuses.get(j.unit.key) == "complete" for j in jobs)
    if done < len(jobs):
        ctx.say(f"{done} of {len(jobs)} live runs are finished. No result is shown until all of them are.")
        return EXIT_INCOMPLETE
    store, _ = _files(ctx)
    rows = score.reply_rows(live_store._read_lines(store.path))
    try:
        text = score.report(score.score(test, rows, record["id"]), record)
    except (score.NotFinished, score.WrongReply) as problem:
        ctx.say(f"The saved replies are not complete or do not fit the cases ({type(problem).__name__}). "
                "No result is shown.")
        return EXIT_INCOMPLETE
    sent = sum(e.get("event") == "sent" and str(e.get("unit", "")).startswith(f"rf|{record['id']}|")
               for e in ctx.ledger()._read())
    text += f"\n\nGemini calls really sent for the full run, with failed ones: {sent}."
    path = ctx.runs_dir / FOLDER / "report.txt"
    path.write_text(text + "\n", encoding="utf-8")
    ctx.say(text)
    ctx.say(f"Saved in {path}")
    return EXIT_OK


COMMANDS: dict[str, Callable[[live_test.Context], int]] = {
    "status": cmd_status, "dev-check": cmd_dev_check, "freeze": cmd_freeze, "run": cmd_run, "report": cmd_report,
}


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-dir", default=str(live_test.DEFAULT_RUNS_DIR), help=argparse.SUPPRESS)
    common.add_argument("--env-file", default=str(live_test.DEFAULT_ENV_FILE), help=argparse.SUPPRESS)
    common.add_argument("--csv", default=str(live_plan.CSV_PATH), help=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(prog="rules_first_test.py", description="The rules-first test.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        command = commands.add_parser(name, parents=[common])
        if name in ("freeze", "run", "report"):
            command.add_argument("--claude", required=True, help="the message file written by Claude")
            command.add_argument("--chatgpt", required=True, help="the message file written by ChatGPT")
        if name in ("dev-check", "run"):
            command.add_argument("--retry-unknown", action="store_true",
                                 help="send again the runs that got no answer in time")
    return parser


def main(
    argv: Sequence[str] | None = None, *, clock: Any = None, sleep: Callable[[float], None] | None = None,
    input_fn: Callable[[str], str] = input, client_factory: Callable[[str], Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    if sleep is None:
        sleep = clock.sleep if clock is not None else __import__("time").sleep
    ctx = live_test.Context(args, clock, sleep, input_fn, client_factory or live_test.build_client, env)
    return COMMANDS[args.command](ctx)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
