"""
Minimal API serving BharpAI's results to a dashboard. Deliberately
does NOT call the LLM live -- it reads results.json (payments) and
checkout_results.json (checkouts). The committed files are the saved
evaluation run, written by build_dashboard.py; main.py and
checkout_trigger.py overwrite them after a live batch run. This keeps your dashboard demo fast,
free, and reproducible instead of depending on live API latency (and
quota) while a judge is watching.

Run with:  uvicorn api:app --reload
Then open: http://localhost:8000/docs  (auto-generated API explorer)
"""
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="BharpAI API")

# Allows your React dashboard (running on a different port during
# development, e.g. localhost:5173) to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for a hackathon demo; tighten if this
                          # ever goes further than that
    allow_methods=["*"],
    allow_headers=["*"],
)

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results.json")
CHECKOUT_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "checkout_results.json")


def _load(path: str):
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail=f"{os.path.basename(path)} not found -- run `python build_dashboard.py` to generate it.",
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_results():
    return _load(RESULTS_PATH)


def _summary(data: dict):
    summary = dict(data["summary"])
    # Results saved before approval-first behaviour have no pending count.
    # Derive it from the cases (0 for those files); nothing on disk is changed.
    summary.setdefault(
        "pending_approval",
        sum(1 for case in data["cases"] if case.get("status") == "pending_approval"),
    )
    return summary


def _cases(data: dict, status: str | None):
    return [c for c in data["cases"] if not status or c["status"] == status]


@app.get("/summary")
def get_summary():
    """Headline numbers for the payments view."""
    return _summary(_load_results())


@app.get("/checkout/summary")
def get_checkout_summary():
    """The same for abandoned checkouts. The two are never added together."""
    return _summary(_load(CHECKOUT_RESULTS_PATH))


@app.get("/checkout/cases")
def get_checkout_cases(status: str | None = None):
    """All checkout cases, optionally filtered by status."""
    return _cases(_load(CHECKOUT_RESULTS_PATH), status)


@app.get("/cases")
def get_cases(status: str | None = None):
    """
    All payment cases, optionally filtered by status
    (resolved / escalated / unresolved / pending_approval / error).
    """
    return _cases(_load_results(), status)


@app.get("/cases/{transaction_id}")
def get_case_detail(transaction_id: str):
    """Full reasoning trail for one case -- what the dashboard's case-detail view shows."""
    cases = _load_results()["cases"]
    for c in cases:
        if c["transaction_id"] == transaction_id:
            return c
    raise HTTPException(status_code=404, detail=f"No case found with id {transaction_id}")


@app.get("/guardrails")
def get_guardrail_activations():
    """
    Every blocked action across the whole batch, flattened and tagged
    with the transaction_id it happened on. This is the "trust" proof
    the PRD's guardrail panel (§11) calls for -- a judge should be
    able to open this and see the PolicyEngine actually intervening,
    without digging through 70 nested case objects to find it.
    """
    cases = _load_results()["cases"]
    activations = []
    for c in cases:
        for block in c.get("guardrail_blocks", []):
            activations.append({"transaction_id": c["transaction_id"], **block})
    return activations
