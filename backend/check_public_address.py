"""
Checks a temporary public address, from the outside: only the webhook may answer there, and nothing else.

    python check_public_address.py https://the-public-address             while the tunnel is open
    python check_public_address.py https://the-public-address --closed    after it was shut down

Use the address that `zrok2 share public 8001` shows. A Cloudflare quick tunnel (trycloudflare.com) is no use here: on
2026-12-31 it passed no event from Razorpay on. This check cannot see that, because it does not come from Razorpay.

It sends no secret and no event. The one request to the webhook has no signature, so it must be refused.
"""
import re
import sys

import httpx

WEBHOOK = "/webhooks/razorpay"
REFUSED = {"status": "refused: no signature"}
# Every address of the dashboard API, the admin API and the test shop, and the usual places for documentation and
# for secrets.
NOT_THERE = ("/", "/docs", "/redoc", "/openapi.json", "/summary", "/cases", "/cases/T1", "/guardrails",
             "/checkout/summary", "/checkout/cases", "/pay/order_1", "/orders/small",
             "/admin/cases", "/admin/cases/1", "/admin/cases/1/approve", "/admin/cases/1/reject",
             "/admin/cases/1/close", "/admin/limit", "/.env", "/backend/.env",
             "/webhooks", "/webhooks/")
POSTS = ("/orders/small", "/", "/admin/cases/1/approve", "/admin/cases/1/reject", "/admin/cases/1/close",
         "/admin/limit")


def _open(client: httpx.Client, address: str) -> int:
    answer = client.post(address + WEBHOOK, content=b"{}")
    try:
        said = answer.json()
    except ValueError:
        said = None
    if answer.status_code == 503 and isinstance(said, dict) and "secret" in str(said.get("status")):
        print("NOT READY: webhooks.py answers, but its secret is not set in backend/.env.")
        return 1
    if answer.status_code != 401 or said != REFUSED:
        print(f"NOT READY: webhooks.py does not answer there (the answer was {answer.status_code}). Is it running on "
              "port 8001? A new address can take a minute.")
        return 1
    print("1. The webhook answers, and it refuses a request without a signature.")
    wrong = [f"{method} {path} ({status})" for method, path in
             [*(("GET", path) for path in (*NOT_THERE, WEBHOOK)), *(("POST", path) for path in POSTS)]
             if (status := client.request(method, address + path).status_code) not in (404, 405)]
    if wrong:
        print("STOP. Something else can be reached. Close the tunnel now (Ctrl+C in its window):")
        print("\n".join(f"   {one}" for one in wrong))
        return 1
    print(f"2. Nothing else answers there ({len(NOT_THERE) + 1 + len(POSTS)} other requests were tried).")
    print(f"OK. The address for Razorpay is: {address}{WEBHOOK}")
    return 0


def _closed(client: httpx.Client, address: str) -> int:
    try:
        answer = client.post(address + WEBHOOK, content=b"{}")
    except httpx.TransportError as problem:
        print(f"OK. Nothing answers there any more ({type(problem).__name__}).")
        return 0
    if answer.status_code == 502:
        print("NOT CLOSED: webhooks.py was stopped, but the tunnel is still open. Press Ctrl+C in its window.")
        return 1
    if answer.status_code in (530, 404) and "refused" not in answer.text:
        print(f"OK. The tunnel is closed: only the tunnel service answers there ({answer.status_code}).")
        return 0
    print(f"NOT CLOSED: something still answers there ({answer.status_code}). Press Ctrl+C in the tunnel's window.")
    return 1


def main(args: list[str], transport: httpx.BaseTransport | None = None) -> int:
    closed = "--closed" in args
    rest = [one for one in args if one != "--closed"]
    address = rest[0].rstrip("/").removesuffix(WEBHOOK) if len(rest) == 1 else ""
    if not re.fullmatch(r"https://[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+", address):
        print("Give the public address, such as the https address that zrok shows.")
        return 2
    with httpx.Client(timeout=15, transport=transport) as client:
        try:
            return _closed(client, address) if closed else _open(client, address)
        except httpx.TransportError as problem:
            print(f"NOT READY: no answer ({type(problem).__name__}). A new address can take a minute. Try again.")
            return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main(sys.argv[1:]))
