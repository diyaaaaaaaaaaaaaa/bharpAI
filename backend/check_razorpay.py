"""
A small check against the real Razorpay, in TEST MODE only. Nothing else in this project's tests calls Razorpay.

    python check_razorpay.py

It checks the key, makes one payment link for Rs 1, reads its status, cancels it, and says how many test links are left.
The link counts: Razorpay allows 30 per test account, and we stop at 25. Nobody is contacted and nothing can be paid.
"""
import sys
import uuid

from dotenv import load_dotenv

from case_store import CaseStore, DatabaseNotSetUp, connect
from case_tables import payment_links
from razorpay_actions import MAX_TEST_LINKS, link_news, links_made, make_link, reserve_link, save_link
from razorpay_api import NoAnswer, RazorpayApi, Refused, SettingsRefused, read_keys
from razorpay_events import clean_text

ONE_RUPEE = 100         # paise


def check(store: CaseStore, api: RazorpayApi) -> int:
    reference = f"{uuid.uuid4().hex}-1"
    doing = "The key"
    try:
        api.find_link(reference)            # only reads. A wrong key is refused here, before a link is counted
        print("1. The key works, and it is a test key.")
        with store.database.begin() as db:
            if not reserve_link(db, store, reference, ONE_RUPEE, None):
                print(f"2. No link was made: {MAX_TEST_LINKS} were made already, and that is our limit.")
                return 1
            row = db.execute(payment_links.select().where(payment_links.c.reference == reference)).mappings().one()
        doing = "Making the link"
        try:
            link = make_link(api, reference, ONE_RUPEE)
        except Refused:
            with store.database.begin() as db:
                save_link(db, store, row, state="refused")
            raise
        with store.database.begin() as db:
            save_link(db, store, row, **link_news(link))
        print("2. One link for Rs 1 was made.")
        doing = "Reading the link"
        print(f"3. Its status is: {api.link(link.id).status}.")
        doing = "Cancelling the link"
        link = api.cancel_link(link.id)
        with store.database.begin() as db:
            save_link(db, store, row, **link_news(link))
        print(f"4. It was cancelled. Its status is: {link.status}.")
    except Refused as problem:
        print(f"{doing} did not work: {problem}. {clean_text(problem.said, {}) or ''}".rstrip())
        if problem.status == 401:
            print("The key or its secret is wrong. Copy both again from the Razorpay dashboard, in Test Mode.")
        return 1
    except NoAnswer as problem:
        print(f"{doing} did not work: {problem}. If a link was made, the worker cancels it later, in Razorpay mode.")
        return 1
    finally:
        with store.database.begin() as db:
            print(f"Test links left: {MAX_TEST_LINKS - links_made(db)} of {MAX_TEST_LINKS}.")
    return 0 if link.status == "cancelled" else 1


def main() -> int:
    load_dotenv()
    try:
        api = RazorpayApi(*read_keys())
        store = CaseStore(connect())
        store.check()
    except (DatabaseNotSetUp, SettingsRefused) as problem:
        print(problem)
        return 1
    return check(store, api)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
