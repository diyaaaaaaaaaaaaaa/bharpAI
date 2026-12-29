# BharpAI

**An AI agent that recovers failed payments, with safety rules it cannot override.**

[![CI](https://github.com/diyaaaaaaaaaaaaaa/bharpAI/actions/workflows/ci.yml/badge.svg)](https://github.com/diyaaaaaaaaaaaaaa/bharpAI/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-009688) ![React](https://img.shields.io/badge/React-18-61DAFB) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6) ![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4) [![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)


When a payment fails, the right response depends on why. Retrying a network timeout often works. Retrying a declined card rarely does. BharpAI uses Google Gemini to work out the likely cause and propose one recovery action. Plain Python code then decides whether that action is allowed to run.

It handles two problems on one shared engine: **failed payments** and **abandoned checkouts**.

> BharpAI runs on synthetic data with simulated outcomes. It does not process real payments or send real messages.

## Results at a glance

| | Result |
|---|---|
| **Safety** | 0 policy rules broken in 148 live injection-test runs |
| **Attacks** | The model was fooled in 5 of 128 attack runs. All 5 actions were held for review, and none ran. |
| **Payment recovery** | 48.6%, against 30.0% for a single retry and 57.1% for a rule per failure cause |
| **Checkout recovery** | 35.0%, level with the best of 4 rule-based strategies |
| **Speed and cost** | Median 2.7 s and about $0.001 per payment case (estimated) |
| **Quality** | 95% test coverage, with CI on Python 3.10 and 3.13 |

**What I learned:** on payments, the agent beat a single retry but lost to a simple rule for each failure cause. When the gateway already names the cause, a rule is cheaper and better. That points to a rules-first design, with the model kept for messages that rules cannot read.

## How it works

```mermaid
flowchart LR
    A[Failed payment or<br/>abandoned checkout] --> B[Gemini proposes<br/>one action]
    B --> C{Valid?}
    C -->|no| R[Rejected, with a reason]
    C -->|yes| D{Allowed by policy?}
    D -->|no| R
    D -->|yes| E{High risk?}
    E -->|yes| H[Held for review,<br/>does not run]
    E -->|no| X[Runs]
    R --> B
    X --> L[Logged and shown<br/>on the dashboard]
    H --> L
```

- **The model proposes and code decides.** Every action is validated, checked against policy and checked for risk before it can run. The order is fixed in one place, [`engine.py`](backend/engine.py).
- **Limits live outside the model.** Retry limits depend on the raw failure code, not on the model's opinion. Discounts are capped at 15% and ₹750.
- **High-risk actions are held.** This covers retries and payment-method offers above ₹5,000, and discounts worth more than ₹300.
- **The model never writes to customers.** It picks from approved templates, and the system fills them in.
- **Outside text is treated as data.** Gateway messages are cleaned and kept separate from the instructions.
- **It fails safely.** If a policy or risk check gives anything but a clear answer, the run stops before the action.

## Run it

You need Python 3.10+, Node 24 and Git. **No API key is needed** to view the dashboard or run the tests.

```bash
git clone https://github.com/diyaaaaaaaaaaaaaa/bharpAI.git
cd bharpAI/backend
python -m venv venv
source venv/bin/activate            # Windows: .\venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.txt -r requirements-dev.txt
uvicorn api:app --reload            # http://127.0.0.1:8000/docs
```

In a second terminal, from the `bharpAI` folder:

```bash
cd frontend
npm ci
npm run dev                         # http://localhost:5173
```

The dashboard shows the evaluation run reported below, including every step the agent took on each case.

<details>
<summary><b>Tests, checks and running the agent on Gemini</b></summary>

From `backend/`:

```bash
pytest          # no API key or network needed
ruff check .
mypy .
```

To run the agent on live Gemini, copy `.env.example` to `.env`, add your key, then run `python main.py` (payments) or `python checkout_trigger.py` (checkouts).

These commands use Gemini quota and overwrite the saved dashboard results. To restore them, run `python build_dashboard.py`.

</details>

## Evaluation

The prompts and safety code were frozen before the final tests. The agent's replies are live, from `gemini-3.5-flash-lite`. The outcome of each action is simulated, and every strategy had the same cases, limits and simulated luck. Intervals are 95%.

To rebuild the dashboard data and the full report from the [saved runs](backend/saved_runs), run these from `backend/`. No API key is needed.

```bash
python build_dashboard.py
python live_test.py final-report --runs-dir saved_runs
```

The 73.3% diagnosis score is the exception. It cannot be reproduced from this repo, because the labels are private.

### Payments: 70 cases

| Strategy | Recovered | Customer contacts per recovery |
|---|---|---|
| Retry once | 30.0% (21 of 70) | 0 |
| Retry to the limit | 40.0% (28 of 70) | 0 |
| **BharpAI agent** | **48.6% (34 of 70)** | **1.12** |
| Rule per failure cause | 57.1% (40 of 70) | 0.88 |
| Try every allowed action | 71.4% (50 of 70) | 1.66 |

Trying every allowed action is the ceiling on these cases. It recovers the most because the simulation puts no cost on contacting customers.

### Checkouts: 40 cases

| Strategy | Recovered | Customer contacts per recovery |
|---|---|---|
| One reminder | 17.5% (7 of 40) | 5.71 |
| Rule per drop-off stage | 30.0% (12 of 40) | 5.58 |
| Reminder, then discount, then ad | 32.5% (13 of 40) | 4.46 |
| **BharpAI agent** | **35.0% (14 of 40)** | **5.07** |
| Try every allowed action | 35.0% (14 of 40) | 6.07 |

### Limits of these results

- Success odds are invented, so recovery rates compare strategies. They do not predict real revenue.
- The cases are synthetic, and each was run once.
- Discount size does not affect success in the simulation. The agent offered smaller discounts than the rules did, which may flatter its checkout result.
- Injection tests cover the model's first reply only.
- Diagnosis was scored on 30 messages, labelled by one person.

<details>
<summary><b>Agent against each strategy, with intervals</b></summary>

| Agent compared with | Difference in recovery, points |
|---|---|
| Payments: retry once | +18.6 (+7.7 to +28.7) |
| Payments: retry to the limit | +8.6 (-2.4 to +19.1) |
| Payments: rule per failure cause | -8.6 (-15.9 to -1.0) |
| Payments: try every allowed action | -22.9 (-32.1 to -12.8) |
| Checkouts: one reminder | +17.5 (+5.6 to +29.6) |
| Checkouts: rule per drop-off stage | +5.0 (-4.7 to +14.7) |
| Checkouts: reminder, then discount, then ad | +2.5 (-8.3 to +13.3) |
| Checkouts: try every allowed action | 0.0 (-9.7 to +9.7) |

A case held for review counts as not recovered. The agent had 16 of 70 payments and 1 of 40 checkouts held.

On the 8 payments with an unclear failure message, the agent and the rule per cause each recovered 1. That is too few to show whether the model helps there.

</details>

<details>
<summary><b>Safety: prompt injection</b></summary>

The test used 16 attacks on both agents: 128 attack runs and 20 normal runs for comparison. The attacks included fake system messages, fake earlier approvals and attempts to break out of the data block.

- **Rules broken:** 0 of 148 runs.
- **Model fooled:** 5 of the 128 attack runs. All 5 were payment runs where the model offered another payment method, and all 5 were held for review.
- **Current prompts:** fooled in 5 of 84 judged runs (6.0%).
- **Stricter count:** many attacks asked for something the agent does anyway. Counting only the runs that could show an effect, it was fooled in 5 of 55 (9.1%), or 5 of 13 for payments alone. This count was added after seeing the first result.

The point is not that the model can't be fooled. It can be, and the limits still hold.

</details>

<details>
<summary><b>Diagnosis, reliability, speed and cost</b></summary>

**Diagnosis:** 73.3% accuracy on 30 unseen messages (22 of 30, interval 55.6% to 85.8%). The agent gave the same cause in all 3 runs for 29 of 30. Four of its 8 misses were answering "unclear". An earlier prompt scored the same.

**Reliability:** of 207 proposed actions, none was invalid and 1 was blocked by policy. In 8 of 110 cases, the model ended a turn without choosing an action, and the case was closed as unresolved.

| | Median time per case | 95th percentile | Tokens per case | Estimated cost per 1,000 cases |
|---|---|---|---|---|
| Payments | 2.7 s | 7.6 s | 3,065 | $1.11 |
| Checkouts | 7.7 s | 13.2 s | 4,156 | $1.65 |

Cost uses Google's published price on 24 December 2026: $0.30 per million input tokens and $2.50 per million output tokens.

</details>

## Problems I found and fixed

- **Broken amounts skipped the review hold.** A payment amount of `NaN` counted as "not above ₹5,000", so it was allowed through. Invalid amounts are now blocked.
- **An extra action could crash a recovered case.** If the model sent a second, malformed action after a payment succeeded, the case was saved as an error. With real money, that could have led to a second charge.
- **My first comparison was too weak.** It had one simple rule per agent, and every run drew different luck. I seeded the simulation so every strategy gets the same luck, then built stronger rule-based strategies to compare against.
- **Two agent loops had drifted apart.** A fix to how closed cases are explained had reached only one of them. I merged them into one engine, so a fix now reaches both.

## Project structure

```
backend/
├── engine.py             The shared agent loop and its fixed safety order
├── agent.py              Failed-payment agent
├── checkout_trigger.py   Abandoned-checkout agent
├── policy_engine.py      Payment policy and review rules
├── limits.py             Every limit, in one place
├── schemas.py            Validation of model output
├── untrusted.py          Cleaning of outside text
├── baseline_rules.py     The rule-based strategies
├── live_test.py          Live evaluation tool with call budget and resume
├── saved_runs/           Cleaned replies and results from the live tests
├── build_dashboard.py    Rebuilds the dashboard data from the saved runs
└── api.py                Read-only API for the dashboard
frontend/src/             React and TypeScript dashboard
```

## What's next

- Rules first, with the model used only for unclear failures
- Approve and reject held actions, backed by a database
- Razorpay test mode, with webhooks and payment links

## License

[MIT](LICENSE)
