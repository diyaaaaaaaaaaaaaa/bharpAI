"""
Lists the cases that wait for a person, oldest first, with the reason. It only reads.

    python waiting.py
"""
import sys

from dotenv import load_dotenv

from case_store import CaseStore, DatabaseNotSetUp, connect

MEANING = {"pending_approval": "needs approval", "needs_check": "needs a check", "escalated": "handed to a person"}


def lines(store: CaseStore) -> list[str]:
    found = store.waiting()
    said = [f"{len(found)} case{'' if len(found) == 1 else 's'} waiting for a person"]
    for row in found:
        amount = "no usable amount" if row["amount"] is None else f"Rs {row['amount']:,.2f}"
        said.append(f"  case {row['id']}  {row['kind']} {row['reference']}  {amount}  "
                    f"{MEANING[row['status']]}: {row['reason']}")
    open_cases, next_at = store.still_open()
    if open_cases:
        said.append(f"{open_cases} more not finished yet. The next step is due at "
                    f"{next_at.astimezone():%d %b %H:%M:%S}." if next_at else f"{open_cases} more not finished yet.")
    if in_razorpay_mode := store.waiting_for_razorpay_mode():
        said.append(f"{in_razorpay_mode} of them only go on in a worker with PAYMENT_ACTIONS=razorpay_test.")
    return said


def main() -> int:
    load_dotenv()
    try:
        store = CaseStore(connect())
        store.check()
    except DatabaseNotSetUp as problem:
        print(problem)
        return 1
    print("\n".join(lines(store)))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
