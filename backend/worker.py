"""
The worker: a program that takes one job after another from the database and runs it. Start as many as you like.

    python worker.py            stop it with Ctrl+C. It finishes the step it is working on first

A job is a case whose time has come (case_store.py explains how that is saved, and what happens after a crash).
"""
import os
import signal
import sys
import threading
from typing import Any

from dotenv import load_dotenv
from google import genai

from case_runner import run_next
from case_store import CaseStore, DatabaseNotSetUp, connect
from gemini_limit import LimitedGemini

IDLE_SECONDS = 1.0              # how often to look for a job when there is none
PROBLEM_SECONDS = 5.0           # how long to wait after a problem with the database


def work(store: CaseStore, client: Any, stop: threading.Event) -> None:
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
            print(f"[WORKER] case {done.case_id}: {done.said}")


def main() -> int:
    load_dotenv()
    try:
        store = CaseStore(connect())
        store.check()
    except DatabaseNotSetUp as problem:
        print(problem)
        return 1
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("No GEMINI_API_KEY found. Clear failure codes still run. Messy messages and checkouts go to a person.")
    client = LimitedGemini(genai.Client(api_key=key), store) if key else None

    stop = threading.Event()

    def ask_to_stop(*_: Any) -> None:
        print("[WORKER] stopping after this step...")
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):         # SIGBREAK is Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ask_to_stop)
    print("[WORKER] started. Press Ctrl+C to stop.", flush=True)
    work(store, client, stop)
    print("[WORKER] stopped.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
