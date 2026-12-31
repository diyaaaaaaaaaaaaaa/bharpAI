"""
A very small test shop, on this computer only. It makes one order in Razorpay's TEST MODE and opens Razorpay's payment
window, so that a payment can fail or succeed with Razorpay's test cards. It is not a part of BharpAI.

    python local_shop.py            then open http://127.0.0.1:8002

It never contacts BharpAI. BharpAI only hears of the payment from Razorpay, as it would from a real shop.

  only here     it listens on 127.0.0.1, and there is no setting for that. It also refuses every request that came
                through a tunnel or a proxy, or that names another address. So it stays closed if a tunnel is started
                to the wrong port
  only test     razorpay_api.read_keys accepts only keys that start with rzp_test_
  no secret     the page gets the key id, which Razorpay's window needs. The key secret never leaves this program

The number (receipt) of each order is written to live_runs/shop_orders.jsonl before the order is made. If Razorpay does
not answer, the order is looked up by it, and nothing is made twice. An order that nobody pays does nothing.
"""
import html
import json
import re
import sys
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from razorpay_api import NoAnswer, RazorpayApi, Refused, SettingsRefused, read_keys

HOST, PORT = "127.0.0.1", 8002
ADDRESS = f"{HOST}:{PORT}"
ORDERS_FILE = Path(__file__).resolve().parent / "live_runs" / "shop_orders.jsonl"
AMOUNTS = {"small": 50_000, "large": 600_000}           # paise: Rs 500, and Rs 6,000 (above the approval limit)
# Headers that a tunnel or a proxy adds. A browser on this computer sends none of them.
_FORWARDED = re.compile(r"(?i)forwarded|via|x-forwarded-.*|x-real-ip|cf-.*|cdn-loop|.*zrok.*")

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>BharpAI test shop</title>
<style>body{{font:16px/1.6 system-ui;max-width:42rem;margin:3rem auto;padding:0 1rem}}
button{{font:inherit;padding:.5rem 1rem;margin:0 .5rem .5rem 0;cursor:pointer}}code{{font-size:1.05em}}</style></head>
<body><h1>BharpAI test shop</h1><p>Razorpay <b>test mode</b>. No real money.</p>{body}</body></html>"""

_CHOOSE = """<form method="post"><button formaction="/orders/small">New order for Rs 500</button>
<button formaction="/orders/large">New order for Rs 6,000</button></form>"""

_PAY = """<p>Order <code>{order}</code> for <b>{amount}</b></p>
<p><button id="pay">Open Razorpay's payment window</button></p><p id="said" role="status"></p>
<p>The button can be used again for the same order.</p><p><a href="/">New order</a></p>
<script src="https://checkout.razorpay.com/v1/checkout.js"></script>
<script>
const options = {options};
const say = (text) => {{ document.getElementById("said").textContent = text; }};
options.handler = () => say("Paid. BharpAI now has to hear it from Razorpay.");
document.getElementById("pay").onclick = () => {{
  if (typeof Razorpay === "undefined") {{ say("Razorpay's window did not load. Is the internet there?"); return; }}
  const checkout = new Razorpay(options);
  checkout.on("payment.failed", (answer) => say("Failed. Razorpay's reason: " + answer.error.reason));
  checkout.open();
}};
</script>"""


def rupees(paise: int) -> str:
    return f"Rs {paise // 100:,}.{paise % 100:02d}"


def _page(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(_PAGE.format(body=body), status, headers={
        "Cache-Control": "no-store", "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff"})


def _is_from_this_computer(request: Request) -> bool:
    came_from = request.client.host if request.client else ""
    origin = request.headers.get("origin")
    return (came_from == HOST and request.headers.get("host") == ADDRESS and origin in (None, f"http://{ADDRESS}")
            and not any(_FORWARDED.fullmatch(name) for name in request.headers))


def _write_down(receipt: str, paise: int) -> None:
    ORDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    line = {"receipt": receipt, "amount_paise": paise, "time": datetime.now(timezone.utc).isoformat()}
    with open(ORDERS_FILE, "a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(line) + "\n")


def make_order(api: RazorpayApi, paise: int) -> str:
    """The id of a new order. After an unknown answer it is looked up first. NoAnswer: still unknown."""
    receipt = f"shop-{uuid.uuid4().hex}"
    _write_down(receipt, paise)
    try:
        return api.make_order(receipt, paise)
    except NoAnswer:
        found = api.find_order(receipt, paise)
        if found is None:
            raise NoAnswer("nobody knows if the order was made") from None
        return found


def shop(key: str, api: RazorpayApi) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    orders: dict[str, int] = {}

    @app.middleware("http")
    async def only_this_computer(request: Request, go_on: Callable) -> Response:
        if not _is_from_this_computer(request):
            return Response("This page only works on the computer it runs on.", 403)
        return await go_on(request)

    @app.get("/")
    def choose() -> HTMLResponse:
        return _page(_CHOOSE)

    @app.post("/orders/{size}")
    def new_order(size: str) -> Response:
        if size not in AMOUNTS:
            return _page("<p>There is no such order.</p>" + _CHOOSE, 404)
        try:
            order = make_order(api, AMOUNTS[size])
        except Refused as problem:
            why = "The key or its secret is wrong." if problem.status == 401 else f"Razorpay answered {problem.status}."
            return _page(f"<p>No order was made. {why}</p>" + _CHOOSE, 502)
        except NoAnswer:
            return _page("<p>Razorpay did not answer, so nobody knows if the order was made. An order that nobody pays "
                         "does nothing. You can make a new one.</p>" + _CHOOSE, 502)
        orders[order] = AMOUNTS[size]
        print(f"[SHOP] order {order} for {rupees(AMOUNTS[size])}")
        return RedirectResponse(f"/pay/{order}", 303)

    @app.get("/pay/{order}")
    def pay(order: str) -> HTMLResponse:
        if order not in orders:
            return _page("<p>This shop did not make that order since it was started.</p>" + _CHOOSE, 404)
        options = {"key": key, "order_id": order, "amount": orders[order], "currency": "INR",
                   "name": "BharpAI test shop", "description": "Test order"}
        return _page(_PAY.format(order=html.escape(order), amount=rupees(orders[order]), options=json.dumps(options)))

    return app


def main() -> int:
    load_dotenv()
    try:
        key, secret = read_keys()
    except SettingsRefused as problem:
        print(problem)
        return 1
    print(f"[SHOP] open http://{ADDRESS} on this computer. Stop it with Ctrl+C.")
    # proxy_headers=False: nobody can claim to be this computer with a header.
    uvicorn.run(shop(key, RazorpayApi(key, secret)), host=HOST, port=PORT, proxy_headers=False, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main())
