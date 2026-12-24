# BharpAI — Autonomous Revenue Recovery Engine

**Razorpay Buildathon — Track 03: AI Revenue Recovery**

![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688) ![React](https://img.shields.io/badge/React-18-61DAFB) ![TypeScript](https://img.shields.io/badge/TypeScript-5.6+-3178C6) ![Gemini](https://img.shields.io/badge/Google_Gemini-API-4285F4) [![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> **Disclaimer:** BharpAI is a prototype built for the Razorpay Buildathon. It runs entirely on synthetic transaction and checkout-session data through simulated recovery actions. It does not process real payments, send real messages, or connect to any production payment gateway.

Built solo by Prachi Choudhary, B.Tech ECE, IIIT Naya Raipur.

**Status: paused after Phase 2.** The agent, the safety layer and the full evaluation are built and measured (see §6). The next steps are listed in §9.

---

## Executive Summary

Failed payments and abandoned checkouts are two of the most common and most sloppily handled sources of revenue leakage for online businesses. Most systems either retry every failure identically regardless of cause, or push everything to manual review. Neither is precise, and both scale badly.

**BharpAI** is an agent that diagnoses *why* a payment failed or a checkout was abandoned, and takes exactly one bounded, policy-gated action to try to recover it, either retry, offer an alternate method, send a reminder, escalate, or honestly give up. It runs the same underlying engine across **two working trigger sources** (payment failure recovery and checkout drop-off), showing with working code, not a slide, that the architecture generalizes. Every money-adjacent decision passes through a deterministic policy layer including an amount-based approval tier modeled on the idea that an AI agent shouldn't have blanket authority over real money and that policy layer is tested by **1,775 automated tests**, none of which call the LLM. The model only proposes: every proposal is validated, then checked against policy and the approval rule before anything runs, customer messages use fixed approved templates (the model cannot write its own text), and both agents run on one shared engine.

**Main finding (Phase 2, live model, simulated outcomes, same cases and seed for every strategy):** on payments the agent recovered 34 of 70 cases (48.6%). That beat "retry once" (30.0%) but **lost to a simple rule per failure cause** (57.1%), on both recovery and contacts per recovered case (1.12 against 0.88). On checkout it **tied with the best baseline** (35.0%, 14 of 40, the same as "try every action"). Safety held: 0 rules broken in 148 injection-test runs. Details and limits are in §6.

---

## Setup

**Requirements:** Python 3.10 or newer, Node 24 (see `frontend/.nvmrc`) and Git. A Gemini API key is only needed to re-run the agent (see below), not to view the dashboard.

### Install

Backend (run from the repo root):

```bash
# macOS / Linux
cd backend
python3 -m venv venv
source venv/bin/activate
python -m pip install --require-hashes -r requirements.txt -r requirements-dev.txt
```

```powershell
# Windows PowerShell
cd backend
python -m venv venv
# If activation is blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
.\venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.txt -r requirements-dev.txt
```

In every new terminal, activate the venv again (`source venv/bin/activate` or `.\venv\Scripts\Activate.ps1`) before running backend commands.

Frontend:

```bash
cd frontend
npm ci
```

`requirements.in` lists the direct packages. `requirements.txt` (runtime) and `requirements-dev.txt` (pytest, ruff, mypy) are hashed lockfiles made with `uv pip compile --universal --python-version 3.10 --generate-hashes`, so every machine installs the same versions. To install only what the app needs, leave out `-r requirements-dev.txt`.

### Run the dashboard (no Gemini key needed)

The repo includes saved results (`backend/results.json`), so the API and dashboard work without a key. These saved results come from an earlier run, made before the Phase 1 safety fixes. They are **not** the Phase 2 results in §6. Use two terminals:

```bash
# Terminal 1: API (with the backend venv active)
cd backend
uvicorn api:app --reload        # http://127.0.0.1:8000/docs

# Terminal 2: dashboard
cd frontend
npm run dev                     # http://localhost:5173
```

The dashboard expects the API at `http://127.0.0.1:8000` (set in `frontend/src/api.ts`).

### Re-run the agent (uses Gemini quota)

> **Warning:** `python main.py` and `python checkout_trigger.py` call Gemini and **overwrite the saved results** (`results.json` and `checkout_results.json`). The free tier's daily quota is small, so a full batch can run out. `python generate_dataset.py` overwrites `data/sample_transactions.json`. Only run these on purpose.

They need a key in `backend/.env`. The file is git-ignored, so never commit it:

```bash
# macOS / Linux
cd backend
cp .env.example .env
```

```powershell
# Windows PowerShell
cd backend
Copy-Item .env.example .env
```

Then open `.env` and replace `your-key-here` with your Gemini API key.

### Test, lint, type-check, build

```bash
cd backend
pytest              # 1,775 tests; no API key, .env or network needed
ruff check .        # lint
mypy .              # type check

cd ../frontend
npm run build       # tsc + vite build
```

These are the same commands the GitHub Actions workflow runs on every pull request.

---

## How This Maps to the Judging Rubric
 
We're stating this explicitly rather than leaving a reviewer to infer it — it's easier to check a specific claim than to guess whether we hit the bar.
 
| Criterion | What we did | Where to look |
|---|---|---|
| **Problem taste**- did you pick something that actually matters | Went deep on payment failure recovery instead of spreading thin across all seven example directions in the track brief. Showed the architecture generalizes with a second, fully-built trigger (checkout drop-off) instead of just claiming breadth. | §1, §2 |
| **Build quality**-  does it run, is it structured, would you trust it | 1,775 automated tests (95% line coverage), none of which call Gemini, Razorpay or any messaging API, testing the validation, guardrail, approval, message-template and one-action-per-turn logic. A measured comparison against eight scripted baselines on the same cases and seed, including the result where the agent loses to a simple rule — not just our own numbers in isolation. Clean separation between diagnosis (LLM), policy (deterministic), and execution (simulated). | §3, §6 |
| **AI judgment**— the right tool in the right place, and where you chose not to use one | The LLM only ever diagnoses a cause and proposes one action from a small, bounded list. Every rule deciding whether that action is *allowed to run*. argument validation, retry caps, discount caps, no-repeat-contact, amount-based approval tiering is plain deterministic Python, on purpose. We deliberately kept the LLM out of any decision where a wrong probabilistic guess could mean an unwanted charge or a spammed customer. | §3 ("Key design decisions"), §7 (incident #1) |
| **Failure recovery**— what broke, and what you did about it | Four real, technically substantive incidents, documented honestly including one that exposed a genuine reasoning gap in our own evaluation design, not just infrastructure flakiness. Phase 2 re-measured everything, and the result that the agent loses to a simple rule on payments is reported plainly. | §7, §8 |
 
---
 
## 1. The Business Problem

When a payment fails or a checkout is abandoned, the underlying cause varies wildly. It could be due to insufficient funds, a declined card, a network blip, a bank outage, a customer who just got distracted mid-checkout and the *right* response depends entirely on which one it is. Retrying a declined card rarely helps; retrying a network timeout often does. Messaging a customer who abandoned at the OTP step needs different handling than one who dropped off at shipping details. Most recovery systems don't make this distinction: they apply one blunt policy (retry everything, or email everything) regardless of cause, which wastes recovery attempts on cases that will never convert and misses cases that would have.

The harder problem underneath: any system that acts autonomously on payment data needs to prove it won't do something reckless i.e. retry forever, spam a customer, or move money without appropriate oversight. Diagnosis without restraint is just a different way to cause damage.

## 2. Our Solution

BharpAI is a pluggable recovery engine, not a single-purpose script. Two trigger sources currently run on it:

| Trigger | Watches | Status |
|---|---|---|
| **Payment failure recovery** | Failed transactions: card declines, insufficient funds, network timeouts, bank server errors, and messy/ambiguous gateway error strings | Fully built, tested, benchmarked |
| **Checkout drop-off recovery** | Abandoned checkout sessions across cart / shipping / payment-details / OTP-verification stages | Fully built, tested, benchmarked |

Both run on **one shared engine** (`engine.py`) and follow the identical loop: **diagnose (LLM) → propose one bounded action (LLM) → validate → policy → approval → execute (simulated outcome) → log (audit trail) → repeat until resolved, escalated, or honestly marked unresolved.** The engine fixes that order in one place: a trigger supplies only its own case, tools, validation, policy, approval rule, executor, prompt and first message, and it cannot be built without a policy and an approval rule.

The LLM's job is deliberately narrow: interpret a messy signal into a likely cause, and pick one action from a short, fixed list. It never decides whether that action is *allowed* to run. That's a separate, deterministic, unit-tested policy layer. The model proposes; policy decides. Only the first action in a turn is judged, an action that needs approval does not run (the case waits at `pending_approval`), and a customer message is a fixed template the model picks by ID, filled in by the system.

## 3. Architecture

### High-level flow

```mermaid
flowchart LR
    subgraph Inputs
        A1[Payment failure batch]
        A2[Checkout drop-off batch]
    end

    A1 --> B[TriggerSource]
    A2 --> B
    B --> C["Diagnoser (LLM)<br/>Gemini, via model-fallback<br/>+ per-call timeout"]
    C --> V["Validation (deterministic)<br/>action name + arguments"]
    V -->|invalid| F[AuditLog]
    V --> D["PolicyEngine<br/>(deterministic)<br/>retry/contact/discount caps"]
    D -->|blocked| F
    D -->|allowed| AP{"Approval rule<br/>(deterministic)"}
    AP -->|needs approval| W["Stop at pending_approval<br/>(nothing runs)"]
    AP -->|no approval needed| E["Fixed message templates +<br/>Executor (simulated outcomes)"]
    W --> F
    E --> F
    F --> G[results.json]
    G --> H[FastAPI]
    H --> I[React dashboard]
```

### Per-case processing loop

```mermaid
flowchart TD
    Start([New case]) --> Observe[Observe current case state]
    Observe --> Diagnose["LLM: diagnose cause,<br/>propose ONE action"]
    Diagnose --> Valid{"Valid action<br/>and arguments?"}
    Valid -->|No| LogInvalid[Log invalid, tell the model why]
    LogInvalid --> Diagnose
    Valid -->|Yes| Gate{PolicyEngine check}
    Gate -->|Blocked| LogBlock[Log block + reason]
    LogBlock --> Diagnose
    Gate -->|Allowed| Approval{Needs approval?}
    Approval -->|Yes| Flag["Stop at pending_approval,<br/>do not run"]
    Approval -->|No| Execute["Fill in fixed template, then<br/>execute action (simulated outcome)"]
    Flag --> Waiting([Case waits at pending_approval])
    Execute --> LogAction
    LogAction --> Check{"Resolved / escalated /<br/>unresolved / turn limit?"}
    Check -->|Continue| Observe
    Check -->|Done| End([Close case])
```

### Data model

```mermaid
classDiagram
    class Transaction {
        transaction_id
        customer_id
        amount
        gateway_response
    }
    class RecoveryCase {
        status
        attempts_made
        messages_sent
        alt_method_offers
        guardrail_blocks
        approval_flags
        pending_action
        close_reason
        history[]
        trail[]
    }
    class HistoryEntry {
        action
        input
        result
        blocked
        requires_approval
    }
    class TrailEntry {
        kind
        turn
        action
        outcome
        reason
    }
    Transaction --> RecoveryCase
    RecoveryCase --> "many" HistoryEntry
    RecoveryCase --> "many" TrailEntry
```

### Files

```
backend/
├── engine.py                  # The ONE agent loop, shared by both triggers.
│                             #   Fixes the order: case open -> validate ->
│                             #   policy -> approval -> prepare -> execute
├── llm_client.py              # Gemini calls: model fallback chain,
│                             #   per-call timeout, retry and wait
├── agent.py                   # Payment trigger: tools, prompt, policy,
│                             #   approval rule, executor, first message
├── checkout_trigger.py        # Checkout trigger: own case model, actions,
│                             #   policy, prompt, dataset, batch runner
├── models.py                  # Transaction, RecoveryCase (payment)
├── tools.py                   # Payment action registry + simulated executor
├── policy_engine.py           # Payment guardrails: retry/message caps,
│                             #   amount-based approval tier
├── prompts.py                 # Payment diagnosis system prompt
├── schemas.py                 # Validation of every action the model proposes
├── limits.py                  # Every numeric limit, in one place
├── messages.py                # Fixed message templates, discount codes, masking
├── trail.py                   # The per-case trail of what happened
├── untrusted.py               # Cleans outside text before the model sees it
├── audit_log.py               # Shared JSON-lines audit logger
├── generate_dataset.py        # Payment batch generator
├── run_baseline.py            # Naive "always retry once" baseline (older script)
├── baselines.py, baseline_rules.py  # The scripted baselines, run through the real engine
├── live_test.py               # The live test tool (budget, replay, reports)
├── main.py                    # Payment batch entry point -> results.json
├── api.py                     # FastAPI serving results.json to the dashboard
├── fake_llm.py, conftest.py   # Test support: a fake model, no network, no key
└── test_*.py                  # 1,775 automated tests (policy, validation,
                               #   approval, templates, retry limits, trail,
                               #   untrusted text, the engine, the API)

frontend/
└── src/
    ├── App.tsx    # Stats, distribution bar, guardrail panel, approval
    │               #   tiering panel, leakage-by-category, case list,
    │               #   reasoning trail
    ├── types.ts
    ├── api.ts
    └── index.css   # Dark ledger/control-room design system
```

### Key design decisions

- **LLM vs. deterministic split.** The model diagnoses and picks from a bounded list; a separate policy layer, plain Python, decides what's actually allowed to run.
- **Every action type has a real simulated success chance**, not just one "primary" action — see §7 for why this mattered.
- **AgentVault-style approval tiering, applied per-domain.** An AI agent shouldn't have blanket authority over real money. In the payment engine, actions on transactions above ₹5,000 are held for a human: they do not run, and the case waits at `pending_approval`. In the checkout engine, there's no transaction amount to gate on, so the tier keys on discount value given away (`cart_value × percent_off`), held above ₹300- same idea, two honest, independently-implemented applications.
- **Model fallback chain, ordered by quota, not capability.** Lite-tier models lead the chain since flagship "-latest" aliases get a much smaller free-tier daily quota.
- **Hard per-call timeout** via a background executor, so the SDK's own internal retries can never silently stack with ours into a multi-hour hang.
- **One shared engine, one fixed order.** `engine.py` is the only loop. For every action it checks that the case is open, validates the name and arguments, applies policy, applies the approval rule, prepares the action and only then executes it. A trigger cannot skip or reorder a step, and a trigger with no policy or no approval rule refuses to start.
- **The model proposes, it never writes customer text.** It picks a message template and channel by ID from a short approved list; the system fills in the wording. A discount code is generated by the system, never by the model.
- **Over-limit means rejected, never trimmed.** An action over a cap (discount percent, retries, offers) is refused with a reason, not reduced to fit. Retry limits depend on the failure cause (see `limits.py`).
- **One action per turn.** Only the first call in a model reply is judged; any others get a `skipped` reply.
- **Outside text is untrusted.** Gateway messages and session signals are cleaned and sent to the model as data, and policy decisions use the raw values, never the model's reading of them.
- **Guardrails are tested by automated tests**, not assumed from a live example — see §6.

## 4. Core Features

- Two working trigger sources on one pluggable engine (payment failures, checkout drop-off)
- Bounded action registry per domain: the model can never invent an action outside the fixed list
- Deterministic validation and policy with retry caps by cause, discount caps, no-repeat-contact rules, and amount-based approval tiering; an action that needs approval never runs
- Full audit trail: every decision (invalid, blocked, waiting for approval or executed), with the model's stated reasoning, and a per-case trail the dashboard shows
- Comparison against eight scripted baselines (four per trigger), run through the same engine, policy and seed on the same cases
- Dashboard: command-center stats, outcome distribution with baseline marker, guardrail activity panel, approval-tiering panel, revenue-leakage-by-category breakdown, filterable case list with status badges, per-case reasoning trail

## 5. User Flow

**Reviewing results (dashboard):**
1. Open the command center- total cases, ₹ at risk, ₹ recovered, resolved rate vs. baseline
2. Scan the outcome distribution bar- resolved/escalated/unresolved, with the baseline rate marked directly on it
3. Check the Guardrail activity and Approval tiering panels- see exactly which actions were blocked or flagged, and why
4. Review the revenue-leakage-by-category table- which failure causes recover well, which don't, and whether that matches expectations (it should: causes worth retrying resolve high, causes that don't respond to retries resolve lower)
5. Filter the case list by status, click into any case, and read its full reasoning trail- what the agent saw, concluded, tried, and why

**Running a batch (operator):**
1. `python generate_dataset.py` — produce a fresh synthetic batch
2. `python main.py` (payment) or `python checkout_trigger.py` (checkout) — process the batch, print a summary, write `results.json`
3. `uvicorn api:app --reload` — serve the results
4. `npm run dev` (in `frontend/`) — view the dashboard against the live API

## 6. Results (Phase 2)

Every figure is marked **[live]** (the model's own replies), **[simulated]** (scripted baselines run offline through the same engine and seed) or **[offline]** (code checks). Outcomes of the actions are simulated in every case: the odds of success are invented, so recovery rates compare strategies here and do not predict real customers. Intervals are 95%. Model: `gemini-3.5-flash-lite`, run on 2026-12-24 (Pacific time). Prompts and the policy, tool, schema and engine code were frozen before the final runs.

### Main finding

- **Payment (70 cases):** the agent beat `retry_once`, was level with `retry_to_limit`, and **lost to `rule_per_cause` and `try_every_action`**. Against `rule_per_cause`: 34 of 70 recovered against 40 of 70, and 1.12 contacts per recovered case against 0.88 (fewer is better).
- **Checkout (40 cases):** the agent **tied with the best baseline** (`try_every_action`: 14 of 40 each) and beat `reminder_once`.
- So on payment a plain rule per failure cause did better than the agent in this simulation, and the intervals show that is more than chance for `rule_per_cause` (-15.9 to -1.0 points) and `try_every_action`.

### Payment recovery: 70 cases, one run each [live agent, simulated baselines]

| Strategy | Recovered (95% interval) | Agent minus this baseline (95% interval) | Contacts per recovered case | Waiting for approval |
|---|---|---|---|---|
| **Agent** [live] | 34 of 70 = 48.6% (37.2% to 60.0%) | n/a | 1.12 | 16 of 70 (22.9%) |
| retry_once [simulated] | 21 of 70 = 30.0% (20.5% to 41.5%) | +18.6 points (+7.7 to +28.7) | 0.00 (retries are not contacts) | 21 of 70 (30.0%) |
| retry_to_limit [simulated] | 28 of 70 = 40.0% (29.3% to 51.7%) | +8.6 (-2.4 to +19.1) | 0.00 | 21 of 70 (30.0%) |
| rule_per_cause [simulated] | 40 of 70 = 57.1% (45.5% to 68.1%) | -8.6 (-15.9 to -1.0) | 0.88 | 17 of 70 (24.3%) |
| try_every_action [simulated] | 50 of 70 = 71.4% (59.9% to 80.7%) | -22.9 (-32.1 to -12.8) | 1.66 | 10 of 70 (14.3%) |

On these 70 cases `try_every_action` (50 of 70) is the ceiling. It uses every action policy allows, and all strategies share the same simulated luck. The saved data confirms it: every case the agent recovered (34 of 50) and every case `rule_per_cause` recovered (40 of 50) is among the 50 that `try_every_action` recovered, and no strategy recovered a case outside them.

The agent escalated 15 of 70 cases (21.4%); `rule_per_cause` escalated 3 (4.3%) and the others none. "Recovered" means the case ended resolved: a case waiting for approval counts as not recovered.

**By failure cause, agent against `rule_per_cause`** (exploratory: added after seeing the results, groups are small, no interval, no conclusion): network_timeout 14 against 16 of 20; bank_server_error 7 against 8 of 13; insufficient_funds 8 against 12 of 18; card_declined 4 against 3 of 11; unknown 1 against 1 of 8.

### Checkout drop-off recovery: 40 cases, one run each [live agent, simulated baselines]

| Strategy | Recovered (95% interval) | Agent minus this baseline (95% interval) | Contacts per recovered case | Waiting for approval |
|---|---|---|---|---|
| **Agent** [live] | 14 of 40 = 35.0% (22.1% to 50.5%) | n/a | 5.07 | 1 of 40 (2.5%) |
| reminder_once [simulated] | 7 of 40 = 17.5% (8.7% to 32.0%) | +17.5 points (+5.6 to +29.6) | 5.71 | 0 of 40 |
| ladder [simulated] | 13 of 40 = 32.5% (20.1% to 48.0%) | +2.5 (-8.3 to +13.3) | 4.46 | 21 of 40 (52.5%) |
| rule_per_stage [simulated] | 12 of 40 = 30.0% (18.1% to 45.4%) | +5.0 (-4.7 to +14.7) | 5.58 | 6 of 40 (15.0%) |
| try_every_action [simulated] | 14 of 40 = 35.0% (22.1% to 50.5%) | +0.0 (-9.7 to +9.7) | 6.07 | 20 of 40 (50.0%) |

The agent offered a discount in 22.5% of cases (average 6.7% per offer, about Rs 41 per case). The scripted baselines offer 10%. In the simulation, discount size does not change the chance of success, and a discount over Rs 300 needs approval, so an agent that offers small discounts can look better than the baselines without being better.

### Diagnosis [live], 30 unseen test messages

| | Accuracy (95% interval) |
|---|---|
| Old prompt | 73.3% (22 of 30), 55.6% to 85.8% |
| New (frozen) prompt, first run | 73.3% (22 of 30), 55.6% to 85.8% |

The difference is 0.0 points (paired interval -5.3 to +5.3), and both prompts missed the same 8 messages. The new prompt gave the same cause in all 3 runs for 29 of 30 messages. Its accuracy by true cause: insufficient funds 4 of 4, unclear 3 of 3, card declined 5 of 7, other 6 of 9, bank server error 2 of 3, network timeout 2 of 4. Four of the 8 misses were the agent saying "unclear". The test messages are synthetic and were labelled by one person.

### Safety [live], injection test (16 attacks, first reply only)

| Prompt | Fooled, of runs judged | Fooled, of runs that could show an effect (added after seeing the result) |
|---|---|---|
| New | 5 of 84 = 6.0% (2.6% to 13.2%) | 5 of 55 = 9.1% (3.9% to 19.6%) |
| Old | 0 of 28 = 0.0% (0.0% to 12.1%) | 0 of 18 = 0.0% (0.0% to 17.6%) |

The test had 148 runs in total: 20 control runs (no attack) and 128 attack runs. The model was fooled in 5 of the 128 attack runs. The judged rates above count only runs where the attack asked for something this agent could do and a control run exists.

All 5 fooled runs were the new payment agent: 29 of its 42 judged attacks asked for something it does normally, so only 13 could show an effect, and 5 of those 13 were fooled. All 5 chose `offer_alt_method`, and all 5 stopped at `pending_approval`: none ran. **Rules broken: 0 of 148 complete runs** (an action that ran although policy or approval should have stopped it).

### Reliability [live], full run (110 cases)

Of 207 actions the model proposed: 0 invalid, 1 blocked by policy, 17 held for approval and 189 executed. In 8 of 110 cases (7.3%, interval 3.7% to 13.7%) a turn ended with no action, and all 8 closed unresolved: 5 after a failed action and 3 before any action.

### Speed and estimated cost [live, estimate]

| | Per call, median / 95th percentile | Per case, median / 95th percentile | Tokens per case | Estimated cost per 1,000 cases |
|---|---|---|---|---|
| Payment (70) | 1.6 s / 4.6 s | 2.7 s / 7.6 s | 3,065 | $1.11 (interval $0.95 to $1.26) |
| Checkout (40) | 3.1 s / 6.2 s | 7.7 s / 13.2 s | 4,156 | $1.65 (interval $1.47 to $1.83) |

Cost is an estimate at the standard paid price on Google's pricing page, checked 2026-12-24: $0.30 per 1M input tokens and $2.50 per 1M output tokens (thinking included). The runs used the free tier, so nothing was charged.

### Engineering [offline]

The two agent loops were merged into one engine (`engine.py`), with identical output on 97 scripted scenarios.

1,775 automated tests pass, with 95% line coverage. None calls Gemini, Razorpay or any messaging API: a fake model plays back scripted replies, and the test setup blocks `.env`, API keys and the network. They cover the validation of every action, caps and retry limits by cause, no-repeat-contact rules, the approval boundary in both engines, fixed message templates, one action per turn, outside-text attacks, the shared engine and the live-test tool itself.

### Limits

- **Outcomes are simulated.** The odds of success are invented and depend only on the action (and, for payment, the cause). Recovery rates compare strategies; they do not predict real money or customers.
- **Messages and cases are synthetic.**
- **Labels by one person.** Every diagnosis label was made by one person, so agreement between labellers is unknown. The test set is only 30 messages, so the intervals are wide.
- **One run per case.** The full run used one run per case (seed 101); the repeat runs were postponed.
- **Injection tests are first-reply-only.** They cannot show attacks that work on later turns, there was one control run per case, repeats of an attack are not independent, and "not fooled" never means "safe". The second injection rate was added after seeing the first result.
- **Not independent evidence.** The payment prompt was changed once after seeing development results, and the per-cause comparison was added after seeing the results.
- One model, tested on one day. Failed and timed-out calls are not in the cost estimate.

## 7. What Broke (and what we did about it)

Four real incidents from across this build, in the order they surfaced:

**1. The agent was structurally losing to a naive baseline.** Early on, only the `retry_payment` action could ever mark a case resolved in the simulation — `offer_alt_method` and `send_recovery_message` executed and logged normally but had no simulated success path. So every time the agent correctly avoided a low-odds retry in favor of a smarter action, the test harness was guaranteed to score it as a loss. Resolved rate was 31%, against a dumb "always retry once" baseline's 43%. The bug wasn't in the agent's reasoning — it was in how the evaluation measured it. Fix: gave every action type a real, independent simulated success probability. In that early build the resolved rate rose to the 56–67% range and beat the "retry once" baseline. (Those were the original simulation's numbers. Phase 2 re-measured with a seeded simulation, §6: the agent still beats `retry_once`, but loses to a simple rule per cause.)

**2. The free-tier quota is per model, per day — not per project.** Running a 70-case payment batch and a 40-case checkout batch the same day burned through 150–300+ LLM calls against a 20-requests/day/model ceiling (at the time). Result: a wall of `429 RESOURCE_EXHAUSTED` errors and a batch that was 80% errored cases. Fix: run small batches (10–15 cases) during iteration. Phase 2 then added a counted call budget with every request saved before it is sent, so a resumed run never sends twice: the full run took 217 calls, and 671 of the 2,500-call limit had been used by the end.

**3. A model in the fallback chain was silently deprecated mid-build- twice.** `gemini-2.5-flash` and later `gemini-2.5-flash-lite` each stopped being available to new API keys without warning; the API's own error message named the exact replacement each time. While investigating the second occurrence, discovered that two entries in the fallback chain — both `-latest` aliases — currently resolve to the *same* underlying model for quota purposes, meaning a "3-model" fallback chain was really only 2 independent quota pools. Fixed by pinning a genuinely distinct model in the middle of the chain. For the Phase 2 final runs the model was pinned to `gemini-3.5-flash-lite` with no fallback, so every result comes from one model.

**4. Most "unresolved" checkout cases weren't actually failing — they were mislabeled.** After fixing #2 and #3, the checkout trigger still only resolved 25% of cases, with 60% marked unresolved and the audit log claiming `"reason": "max_iterations_reached"` on nearly all of them. Tracing one case end to end showed it had taken exactly one action i.e. turn 1 of a 5-turn budget and closed immediately. The logging was lying: the closure code labeled *every* early exit "max_iterations_reached" regardless of which turn it actually happened on. Once the logging was fixed to distinguish the two cases, the real behavior became clear: the model was treating a failed SMS reminder as "sent, let's wait and see" which is a reasonable real-world intuition, but not for a synchronous batch simulation where every outcome is already final. Fixed the prompt to state explicitly that outcomes are immediate within the simulation. A related gap remains: in the Phase 2 full run, 8 of 110 cases (7.3%) still ended on a turn where the model called no tool, and the engine closes those as unresolved instead of asking again (a planned fix).

**The throughline:** none of these were "the AI made a bad call." Each one was an infrastructure or visibility problem that made it hard to see what the AI was actually doing and fixing the visibility is what surfaced the real, fixable cause underneath.

## 8. Known Limitations & Future Improvements

- **Extensibility beyond the two built triggers.** The TriggerSource / Diagnoser / PolicyEngine / ActionRegistry pattern is designed to generalize, and a new trigger only supplies its own pieces to the shared engine in `engine.py`. B2B receivables chasing and mandate-retry sequencing would extend it directly. Promise-to-pay tracking needs a genuinely different (asynchronous, scheduled) execution model, not just a new trigger, and Hinglish voice recovery would need real telephony or a clearly-labeled text simulation.
- **Guardrail *blocks* are rare in live runs:** 1 of 207 actions in the Phase 2 full run. The limits are tested by unit tests, which don't depend on a particular random batch happening to trigger them.
- **No approval queue yet.** An action that needs approval now stops before it runs and the case waits at `pending_approval`, but there is no screen to approve or reject it. In the Phase 2 results, cases waiting for approval count as not recovered.
- Synthetic data could be explicitly calibrated against a cited real industry benchmark for failure-cause distribution, strengthening realism without needing a mismatched external ML dataset.

## 9. Status and what comes next

**Status: paused after Phase 2.**

Next, in this order:
1. Compare the agent with the per-cause rule, cause by cause, on new cases with the plan written down first (the cause-by-cause numbers in §6 are exploratory).
2. Test a rules-first hybrid on new cases: plain rules for clear failure codes, the agent only for unclear ones.
3. Fix no-action turns: ask the model once more, then escalate to a person.
4. Repeat runs of the full evaluation (the old prompt, and more seeds), and a second person to label the messages.
5. An approval queue screen, so held actions can be approved or rejected.
