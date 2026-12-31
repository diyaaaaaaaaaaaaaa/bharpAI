"""
Decide about the cases that wait for a person. It talks to admin_api.py, which must be running in another window.

    python admin.py list                                the cases that wait for you
    python admin.py show 74                             the story of one case
    python admin.py approve 74 --note "why"             allow the held action, once. The worker then runs it
    python admin.py reject 74 --note "why"              do not allow it. Nothing runs, and the case is closed
    python admin.py close 76 paid                       close a case that was handed to you: paid, not_paid or outside
    python admin.py new-key                             make a strong admin key for backend/.env

The note is optional. Before a decision is sent, it shows the case and asks. The key is read from BHARPAI_ADMIN_KEY, and
is sent only to this computer, in a header.
"""
import argparse
import secrets
import sys
from datetime import datetime
from typing import Any

import httpx
from dotenv import load_dotenv

from admin_api import HEADER, KEY_NAME, KEY_START, PORT, KeyRefused, read_admin_key
from case_story import ACTIONS
from decisions import FOUND
from this_computer import HOST
from waiting import MEANING

ADDRESS = f"http://{HOST}:{PORT}"


class Failed(Exception):
    """What to tell the person."""


def _ask(client: httpx.Client, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        answer = client.request(method, path, json=body)
        found = answer.json()
    except httpx.ConnectError:
        raise Failed("The admin API does not answer. Start it in another window: python admin_api.py") from None
    except (httpx.HTTPError, ValueError):
        raise Failed("No clear answer came. " + ("Nobody knows if the decision was saved, so read the case first."
                                                 if body is not None else "Try again.")) from None
    if answer.status_code != 200 or not isinstance(found, dict):
        said = str(found.get("said", "")) if isinstance(found, dict) else ""
        wait = answer.headers.get("retry-after")
        raise Failed(f"Not done: {said or answer.status_code}" + (f" ({wait} seconds)" if wait else ""))
    return found


def held_in_words(held: dict[str, Any]) -> str:
    values = ", ".join(f"{name} {value}" for name, value in held["input"].items())
    text = f"{ACTIONS.get(held['action'], held['action'].replace('_', ' '))} ({held['action']}: {values})"
    if not held["can_be_approved"]:
        return f"{text}. It is too old to be approved. You can reject it"
    return f"{text}. It can be approved until {datetime.fromisoformat(held['approve_until']).astimezone():%d %b %H:%M}"


def _list(client: httpx.Client) -> None:
    found = _ask(client, "GET", "/admin/cases")["cases"]
    print(f"{len(found)} case{'' if len(found) == 1 else 's'} waiting for you")
    for row in found:
        amount = "no usable amount" if row["amount"] is None else f"Rs {row['amount']:,.2f}"
        why = held_in_words(row["held"]) if row["held"] else row["reason"]
        print(f"  case {row['id']}  {row['kind']} {row['reference']}  {amount}  {MEANING[row['status']]}: {why}")


def _decide(client: httpx.Client, args: argparse.Namespace) -> None:
    path = f"/admin/cases/{args.case}"
    case = _ask(client, "GET", path)
    print("\n".join(case["story"]) + "\n")
    body: dict[str, Any] = {"note": args.note}
    if args.command == "close":
        body["found"] = args.found
        question = f"Close case {args.case} as: {args.found.replace('_', ' ')}. Nothing will run."
    else:
        if case["held"] is None:
            raise Failed("Not done: no action of this case is held.")
        body["held_step"] = case["held"]["held_step"]       # exactly the action that is shown here, and no other
        question = f"{args.command.capitalize()} this action of case {args.case}: {held_in_words(case['held'])}."
    print(question)
    if not args.yes:
        try:
            sure = input("Type yes to go on: ").strip().lower() == "yes"
        except EOFError:
            sure = False
        if not sure:
            raise Failed("Nothing was sent.")
    print(_ask(client, "POST", f"{path}/{args.command}", body)["said"])


def _arguments(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decide about the cases that wait for a person.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the cases that wait for you")
    commands.add_parser("new-key", help="make a strong admin key")
    for name, text in (("show", "the story of one case"), ("approve", "allow the held action, once"),
                       ("reject", "do not allow it, and close the case"), ("close", "close a case handed to you")):
        one = commands.add_parser(name, help=text)
        one.add_argument("case", type=int)
        if name == "close":
            one.add_argument("found", choices=tuple(FOUND))
        if name != "show":
            one.add_argument("--note", default="", help="optional. No contact or card details")
            one.add_argument("--yes", action="store_true", help="do not ask again")
    return parser.parse_args(args)


def main(args: list[str], transport: httpx.BaseTransport | None = None) -> int:
    """`transport` is for the tests."""
    chosen = _arguments(args)
    if chosen.command == "new-key":
        print(f"{KEY_NAME}={KEY_START}{secrets.token_urlsafe(32)}")
        print("Put this line in backend/.env and nowhere else. Then start admin_api.py again.", file=sys.stderr)
        return 0
    load_dotenv()
    try:
        key = read_admin_key()
        # trust_env=False: no proxy from the settings of this computer ever sees the key.
        with httpx.Client(base_url=ADDRESS, headers={HEADER: key}, timeout=30, trust_env=False,
                          transport=transport) as client:
            if chosen.command == "list":
                _list(client)
            elif chosen.command == "show":
                print("\n".join(_ask(client, "GET", f"/admin/cases/{chosen.case}")["story"]))
            else:
                _decide(client, chosen)
    except (KeyRefused, Failed) as problem:
        print(problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main(sys.argv[1:]))
