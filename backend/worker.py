"""
The worker: a program that takes one job after another from the database and runs it. Start as many as you like.

    python worker.py            stop it with Ctrl+C. It finishes the step it is working on first

A job is a case whose time has come (case_store.py explains how that is saved, and what happens after a crash).
Payment actions are simulated, unless PAYMENT_ACTIONS=razorpay_test is set (razorpay_api.py checks the keys first).
"""
import os
import signal
import sys
import time
from typing import Any

from dotenv import load_dotenv
from google import genai

from case_runner import run_next
from case_store import CaseStore, DatabaseNotSetUp, connect
from gemini_limit import LimitedGemini
from razorpay_actions import Razorpay
from razorpay_api import SIMULATED, WAIT_AFTER_CONTACT, RazorpayApi, SettingsRefused, settings

IDLE_SECONDS = 1.0              # how often to look for a job when there is none
PROBLEM_SECONDS = 5.0           # how long to wait after a problem with the database


class Stop:
    """Asks the worker to stop. A plain flag: a signal can come at any moment, also while the worker prints or waits.
    A print or a threading.Event in a signal handler can then break the running step, or hang for ever."""

    def __init__(self) -> None:
        self._asked = False

    def set(self) -> None:
        self._asked = True

    def is_set(self) -> bool:
        return self._asked

    def wait(self, seconds: float) -> None:
        """Up to this many seconds. Short sleeps, because a signal does not end a sleep."""
        end = time.monotonic() + seconds
        while not self._asked and (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.1))


def work(store: CaseStore, client: Any, stop: Stop) -> None:
    """Run jobs until `stop` is set. It is only looked at between two jobs, so a step is never cut off."""
    while not stop.is_set():
        try:
            done = run_next(store, client)
        except Exception as problem:
            # Nothing more ran on that case. Its claim runs out, and then the rules for a crash apply to it.
            print(f"[WORKER] a job stopped ({type(problem).__name__}). Going on in {PROBLEM_SECONDS:.0f} seconds.")
            stop.wait(PROBLEM_SECONDS)
            continue
        if done is None:
            stop.wait(IDLE_SECONDS)
        else:
            print(f"[WORKER] {'event' if done.case_id is None else f'case {done.case_id}'}: {done.said}")


def main() -> int:
    load_dotenv()
    try:
        chosen = settings()
        razorpay = None if chosen.mode == SIMULATED else Razorpay(
            RazorpayApi(chosen.key, chosen.secret), chosen.minutes_after_contact)
        store = CaseStore(connect())
        store.razorpay = razorpay
        store.check()
    except (DatabaseNotSetUp, SettingsRefused) as problem:
        print(problem)
        return 1
    if razorpay is not None:
        print("Payment actions: Razorpay TEST MODE. Messages are only saved in the outbox table. Nothing is sent.")
        minutes = chosen.minutes_after_contact
        print(f"After a message, a case waits {minutes} minutes."
              + ("" if minutes == WAIT_AFTER_CONTACT else f" ONLY FOR A TEST: normal is {WAIT_AFTER_CONTACT}."))
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("No GEMINI_API_KEY found. Clear failure codes still run. Messy messages and checkouts go to a person.")
    client = LimitedGemini(genai.Client(api_key=key), store) if key else None

    stop = Stop()

    def ask_to_stop(*_: Any) -> None:
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):         # SIGBREAK is Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ask_to_stop)
    print("[WORKER] started. Press Ctrl+C to stop. It finishes its step first.", flush=True)
    work(store, client, stop)
    print("[WORKER] stopped.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
