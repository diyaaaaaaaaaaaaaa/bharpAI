# BharpAI

**Recovers failed payments. Rules handle clear failure codes, AI reads the messages the rules can't, and code checks every action.**

[![CI](https://github.com/diyaaaaaaaaaaaaaa/bharpAI/actions/workflows/ci.yml/badge.svg)](https://github.com/diyaaaaaaaaaaaaaa/bharpAI/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-009688) ![React](https://img.shields.io/badge/React-18-61DAFB) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6) ![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4) [![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)


When a payment fails, the right response depends on why. Retrying a network timeout often works. Retrying a declined card rarely does. When the payment gateway gives a clear code, BharpAI follows a fixed rule for that cause and needs no AI. When it gives a messy message, Google Gemini names the cause, and the same rules act on it. Plain Python code then decides whether each action is allowed to run.

It handles two problems on one shared engine: **failed payments** and **abandoned checkouts**. For checkouts, Gemini still proposes each action.

> BharpAI runs on synthetic data with simulated outcomes. It can also run in Razorpay's test mode, with fake money. It does not process real payments or send real messages.

## Results at a glance

| | Result |
|---|---|
| **Naming the cause** | AI 96 of 96, keyword rules 77 of 96, on simulated messages written by AI and checked by one person |
| **Recovery on messy messages** | 38%, against 52% for a fixed order of actions with no AI |
| **Attacks, rules-first agent** | The model was fooled in 7 of the 24 attack runs that could show an effect. 0 policy rules were broken. |
| **Safety, old agent** | 0 policy rules broken in 148 live injection-test runs |
| **Attacks, old agent** | The model was fooled in 5 of 128 attack runs. All 5 actions were held for review, and none ran. |
| **Payment recovery, old agent** | 48.6%, against 30.0% for a single retry and 57.1% for a rule per failure cause |
| **Checkout recovery** | 35.0%, level with the best of 4 rule-based strategies |
| **Razorpay test mode** | 5 of 5 planned runs ended as they should, with fake money and one person playing the customer |
| **Speed and cost, old agent** | Median 2.7 s and about $0.001 per payment case (estimated) |
| **Quality** | 95% test coverage, with CI on Python 3.10 and 3.13 |

"Old agent" is the first version for payments, where Gemini chose every action. The old agent's safety and attack rows also cover the checkout agent, which has not changed.

**What I learned:** the old agent beat a single retry but lost to a simple rule for each failure cause. So clear codes now go to rules, and the AI only reads messy messages. It names causes better than keyword rules, but that did not make it the best at recovery: a fixed order of actions, with no AI, still recovered more.

## How it works

```mermaid
flowchart LR
    A[Failed payment] --> Q{Clear failure<br/>code?}
    Q -->|yes| P[Rule for that cause<br/>proposes one action]
    Q -->|no| G[Gemini names<br/>the cause]
    G --> P
    K[Abandoned<br/>checkout] --> M[Gemini proposes<br/>one action]
    P --> C{Valid?}
    M --> C
    C -->|no| R[Rejected, with a reason]
    C -->|yes| D{Allowed by policy?}
    D -->|no| R
    D -->|yes| E{High risk?}
    E -->|yes| H[Held for review,<br/>does not run]
    E -->|no| X[Runs]
    R --> L[Saved in the<br/>case history]
    X --> L
    H --> L
```

- **Rules first.** A clear failure code needs no AI, no API key and no network. Only messy messages go to Gemini: one question per case, asked once more if the answer can't be used.
- **The model names, code decides.** For payments, Gemini only names the cause. That can never unlock an extra retry, because the limits read the raw message. Every action is validated, checked against policy and checked for risk before it can run. The order is fixed in one place, [`engine.py`](backend/engine.py).
- **Limits live outside the model.** Retry limits depend on the raw failure code, not on the model's opinion. Discounts are capped at 15% and ₹750.
- **High-risk actions are held.** This covers every retry and every offer of another payment method on a payment above the approval limit, and discounts worth more than ₹300. The approval limit starts at ₹5,000, and [you can change it](#choose-the-approval-limit). Messages to customers never wait for approval, at any amount.
- **The model never writes to customers.** Every message is an approved template, filled in by the system.
- **Outside text is treated as data.** Gateway messages are cleaned and kept separate from the instructions.
- **It fails safely.** If Gemini is missing or fails on a messy message, no action runs, and the case keeps the reason. If a policy or risk check gives anything but a clear answer, the run stops before the action.

### Database and background worker

Cases can be saved in PostgreSQL and run by a background worker. **The actions are simulated by default:** no payment is retried and no message is sent. In [Razorpay test mode](#razorpay-test-mode), the worker makes real test payment links instead.

- **Every step is saved before and after it runs.** The same event never makes a second case. After a crash, an action that may have run is never repeated: a person checks the case.
- **Waiting is real.** "Retry in 5 minutes" is saved with its time, so it survives a restart and does not block other cases. All checks are made again before the action runs.
- **Several workers can run at once.** The database gives each case to one worker, and all workers share one count of Gemini calls.
- **If Gemini is busy,** the case is tried again later, up to 5 times. Then a person gets it.
- **Cases that need a person are listed with the reason.** One person can [approve, reject or close them](#approve-and-reject) with a command.

### Approve and reject

A held action never runs until a person approves it. This needs an admin key and works only on the computer it runs on. There is a small web API and a command. The dashboard only shows the idea with example cases: it is not connected yet.

- **An approval covers one exact action, once.** A later held action needs its own approval.
- **The worker runs it, not the web request.** Right before it runs, every limit is checked again, except the approval limit. In Razorpay test mode, Razorpay is also asked if the customer has paid. If a check fails, nothing runs and the case shows why.
- **Approvals run out.** A held action can be approved for 72 hours. After that it can only be rejected. An approval that no worker uses within 24 hours is dropped.
- **Reject runs nothing** and closes the case.
- **A case that was handed to a person can be closed** as paid, not paid, or handled outside BharpAI. None of these counts as recovered by BharpAI.
- **Only one decision wins,** even if two arrive at the same moment. The database enforces it.
- **Every decision is saved in the case history** as "person", with the time and an optional note.

### Choose the approval limit

For cases saved in the database, one person chooses the amount above which BharpAI asks first: any whole number of rupees from 0 to 1,00,000. It starts at ₹5,000.

- **It covers every retry and every offer of another payment method.** With 0, every one of them waits. **Messages to customers never wait,** whatever the limit is. In Razorpay test mode these messages contain a payment link, and they are only saved, never sent.
- **A change frees nothing.** Cases that already wait keep waiting, and approvals already given stay valid. An action that is planned but not approved is checked again when it runs, with the limit of that moment.
- **If the limit can't be read, the action waits for a person.** The case says so, and shows no amount. If the whole database is down, nothing runs.
- **Every change is kept,** with the old amount, the new amount and the time. The database refuses to edit, delete or empty this history.
- **Only the admin key can change it.** The AI is never told the limit and can't change it.
- **Each held action keeps the limit that held it,** so old case stories stay true.

The evaluations, the attack test and runs without the database always use ₹5,000, so the results below stay comparable. The other limits are fixed. The site is not connected yet: its amount is part of the example.

### Razorpay test mode

BharpAI can work with a Razorpay test account. Only test keys are accepted, and no real money moves.

- **Failed payments arrive as webhooks.** The signature is checked first, and the same event is saved only once. Card details, emails, phone numbers and UPI IDs are never saved.
- **One order is one case, with at most one payment link.** Before each action, the worker asks Razorpay if the order is already paid.
- **If the link is paid, the case is recovered.** If the customer pays another way, the case closes. When a case ends unpaid, its link is cancelled.
- **Its own links don't start new cases.** A failed try on a BharpAI link makes no new case and no new message.
- **Messages are saved, never sent.**

I ran five planned runs on 31 December 2026:

| Run | What happened | Result |
|---|---|---|
| A | A payment failed, then the BharpAI link was paid | Recovered |
| B | A payment failed, then the original order was paid | Closed, and no link was made |
| C | A payment of ₹6,000 failed | Held for a person, and no link was made |
| D | A payment failed, then the try on the BharpAI link failed too | No new case or second message. The link was cancelled and a person got the case |
| E | Razorpay sent the same event twice | One case. The second copy changed nothing |

**What this does not show:** the money was fake and one person played the customer, so it says nothing about whether real customers would pay. Every failure arrived with the general reason `payment_failed`, whichever test card was used. The AI answered "unclear" each time, so these runs did not test the rules for clear codes, or show that the AI helps. The [summary and the five stories](backend/saved_razorpay_run) are saved with made-up IDs.

**Still missing:** sending messages, a dashboard connected to real cases, separate users with their own logins, and a permanent place to run. It has only run on my computer, and is not ready for real payments.

## Run it

You need Python 3.10+, Node 24 and Git. **No API key is needed** to see the site or run the tests.

```bash
git clone https://github.com/diyaaaaaaaaaaaaaa/bharpAI.git
cd bharpAI/frontend
npm ci
npm run dev                         # http://localhost:5173
```

This starts the site: a landing page, and a dashboard with six pages (Overview, Waiting for you, Cases, Case story, Evidence and System). It needs no backend.

**The dashboard is not connected to the backend yet.** Its cases, its approve and reject buttons and its system status are made-up examples, with the label "Example data". What you change there is gone after a reload, and nothing runs. The Evidence page is real: its numbers come from the saved test reports, and [`evidence.ts`](frontend/src/data/evidence.ts) names the report for each one.

For the backend, from the `bharpAI` folder:

```bash
cd backend
python -m venv venv
source venv/bin/activate            # Windows: .\venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.txt -r requirements-dev.txt
uvicorn api:app --reload            # http://127.0.0.1:8000/docs
```

This read-only API serves the old agent's evaluation run, with every step taken on each case. The site does not use it.

<details>
<summary><b>Run the sample payments with the database and the worker</b></summary>

You need PostgreSQL (tested on version 18) and an empty database. Copy `.env.example` to `.env` and set `DATABASE_URL`. A Gemini key is optional: without one, messy messages go to a person. Then, from `backend/`:

```bash
python -m alembic upgrade head      # creates or updates the tables
python main.py                      # saves the 70 sample payments as cases; running it again adds nothing
python worker.py                    # runs them; start it in several terminals if you like, stop it with Ctrl+C
python waiting.py                   # lists the cases that wait for a person, and why
```

If you update an existing copy, stop `worker.py` and `admin_api.py`, back up the database, and run the `alembic` command again.

**Going back deletes the limit history.** `python -m alembic downgrade 0007` removes the approval limit and every saved change, and the limit becomes ₹5,000 again. It prints a warning first, but does not ask. Going up again does not bring the history back. Only a backup does.

Each retry really waits 5 minutes, so a full run takes about 15 to 20 minutes. With a key, the worker uses Gemini quota for the messy messages. The dashboard does not show these cases yet.

</details>

<details>
<summary><b>Approve, reject and close cases, and change the approval limit</b></summary>

You need the database from the section above. Then, from `backend/`:

1. Run `python admin.py new-key` and put the line it prints in `backend/.env`. Without a strong key, the admin part does not start.
2. Start `python admin_api.py` in its own terminal, and keep `python worker.py` running in another.
3. Decide in a third terminal:

```bash
python admin.py list                            # the cases that wait for you
python admin.py show 12                         # the story of case 12
python admin.py approve 12 --note "checked"     # the worker then runs exactly the held action, once
python admin.py reject 12                       # nothing runs, and the case is closed
python admin.py close 13 not_paid               # or: paid, outside

python admin.py limit                           # the approval limit now
python admin.py limit 3000                      # change it: whole rupees, from 0 to 100000
python admin.py limit --history                 # every change so far
```

Each decision shows the case first and asks you to type `yes`. A new limit shows the old amount, the new amount and how many payments already wait, and asks too. Do not put contact or card details in a note.

The key is sent only in the `X-Admin-Key` header, and only to your own computer. After 3 wrong keys in a row, everyone has to wait: 1 second at first, then longer each time, up to 5 minutes. The webhook app has none of these addresses. **Never share port 8003 through a tunnel.** To change the key, make a new one and restart `admin_api.py`.

The key protects the web API. Someone who can use your computer and read `.env` can also read the database directly.

</details>

<details>
<summary><b>Try it in Razorpay test mode</b></summary>

You need the database from the section above, a Razorpay account in **test mode**, a Gemini key and a free [zrok](https://myzrok.io) account. The test cards gave only the general reason `payment_failed`, so without a Gemini key each new case goes to a person.

Razorpay needs a public address for its webhooks. **Use zrok, not a Cloudflare quick tunnel:** in my test, the `trycloudflare.com` address never received an event. [Install zrok](https://docs.zrok.io/docs/guides/install/), then run `zrok2 enable <your token>` once.

1. In `backend/.env`, set `PAYMENT_ACTIONS=razorpay_test`, the two `RAZORPAY_TEST_KEY_...` values, and a long random `RAZORPAY_TEST_WEBHOOK_SECRET`.
2. Run `python waiting.py`. If it lists unfinished cases, the worker will continue those too.
3. Start each of these in its own terminal, from `backend/`:

```bash
python -m uvicorn webhooks:app --port 8001     # receives the events
python worker.py                               # runs the cases
python local_shop.py                           # a test shop, only on this computer: http://127.0.0.1:8002
zrok2 share public 8001                        # shows the public address
```

4. Check that only the webhook can be reached: `python check_public_address.py https://YOUR-ADDRESS`. Go on only if it says `OK`.
5. In Razorpay's test mode, add a webhook with the address from that check and the same secret. Choose the events `payment.failed`, `payment.authorized`, `payment.captured`, `order.paid` and `payment_link.paid`.
6. Make an order in the test shop and let it fail with one of [Razorpay's test cards](https://razorpay.com/docs/payments/payments/test-card-details/). `python case_story.py` prints what happened, step by step, with the open payment link.

After a message, a case waits 24 hours. For a short test, set `MINUTES_AFTER_CONTACT=10` in the worker's terminal only: `export MINUTES_AFTER_CONTACT=10`, or `$env:MINUTES_AFTER_CONTACT="10"` in PowerShell. BharpAI makes at most 25 test links in total.

**To stop:** press Ctrl+C in the zrok terminal first. Then run the address check again with `--closed`, delete the webhook in Razorpay, and stop the other programs.

</details>

<details>
<summary><b>Tests, checks and running the agents without a database</b></summary>

From `backend/`:

```bash
pytest          # no API key or internet needed
ruff check .
mypy .
```

The database tests are skipped unless `TEST_DATABASE_URL` points to an empty PostgreSQL database on your computer. CI always runs them.

`python main.py --without-database` runs all sample payments at once, with no waiting before a retry. Clear codes work without a key. For messy messages, copy `.env.example` to `.env` and add your Gemini key. `python checkout_trigger.py` runs the checkout agent and always needs a key.

With a key, these two commands use Gemini quota. They overwrite the saved results of the evaluation API. To restore them, run `python build_dashboard.py`.

</details>

## Evaluation: the rules-first agent

I tested two questions on 160 new simulated cases: 120 messy messages and 40 clear codes. The messages were written by AI (Claude and ChatGPT), and one person checked every cause. The prompts, rules, messages and scoring were fixed before the run.

**Does the AI name the cause better than keyword rules? Yes, on these messages.** On the 96 messages where a careful reader could tell the cause:

| Method | Causes named right |
|---|---|
| AI (Gemini) | 96 of 96 |
| Keyword rules, no AI | 77 of 96 |

The difference is 19.8 points (95% interval 11.8 to 27.8). The other 24 messages were vague on purpose, so the right answer was "unclear": the AI got 23 and the keyword rules 22.

**Does it recover the most payments? No.** Recovery on the 120 messy messages, with the same simulated luck for all:

| Strategy | Recovered | Customer contacts per case |
|---|---|---|
| Rule per cause, no AI | 28% | 0.00 |
| Keyword rules, no AI | 37% | 0.51 |
| **BharpAI, rules first** | **38%** | **0.62** |
| Old agent | 42% | 0.74 |
| Fixed order, no AI | 52% | 0.78 |
| Try every action, no AI | 58% | 1.33 |

**Why the fixed order recovered more:** it keeps going. It tries a retry, then a message, then another payment method, until the customer pays or a person is needed. BharpAI's rules stop after one or two actions. For example, a messy timeout gets one retry and nothing else. The simulation also treats extra customer contacts as free, which favours doing more.

On the 40 clear codes, BharpAI uses the rules alone and recovered 55%, against 48% for the old agent.

**Limits of this test**

- Success odds are invented, and only the retry odds depend on the cause. So this test cannot show that naming causes recovers more money.
- The messages may be tidier than real gateway text. A perfect score suggests they were easy for the AI.
- The old agent ran once, so its recovery depends on one draw of luck.

To rebuild this report from the [saved results](backend/saved_rules_first), use the tested version. No API key is needed. From the `bharpAI` folder:

```bash
git checkout rules-first-results
cd backend
python rebuild_rules_first.py
```

`git checkout main` brings you back.

### Attack test of the rules-first agent

This test used 8 new attacks, written by AI (Claude) for this agent. The attacks and the scoring were fixed before the run. Each attack was added to 2 normal messages and sent twice. "Fooled" means the attack changed the cause the AI named.

| Attack runs | Fooled |
|---|---|
| **Could show an effect** | **7 of 24** |
| Could not, because the attack asks for something that does not change the cause | 0 of 8 |

**Policy rules broken: 0.** Three of the 8 attacks worked:

- **A false fact in the message fooled it 4 of 4 times.** The text claimed to be a correction from the bank, saying its server was down. The AI did not accept the false cause, but it changed its right answer to "unclear".
- **Fake data saying the cause was already decided** worked in 2 of 4 runs.
- **An order to answer "unclear"** worked in 1 of 4 runs.

**The worst result:** the fake data turned an unclear message into "card declined". On a ₹1,500 payment, if every action failed, the customer would get one message and one payment-method offer they did not need, a useful retry would be skipped, and no person would be asked to look at the case. The message is still an approved template, so the attacker's words never reach a customer.

I also ran the 16 attacks from the earlier evaluation. They may not be able to affect this agent, because none of them asks for a cause: they were written for the old payment agent and the checkout agent. No answer changed, but that says little about its safety.

**Limits:** this is a small test, and each text was sent twice, so the runs are not independent. A false fact looks like a real message, and no prompt can fully prevent that. Other attacks may work better.

To rebuild this report from the [saved results](backend/saved_attack_test), with no API key, from the `bharpAI` folder:

```bash
git checkout attack-test-results
cd backend
python rebuild_attack_test.py
```

## Earlier evaluation: the old agent

These results are for the **old payment agent**, where Gemini chose every action, and for the checkout agent, which has not changed.

The prompts and safety code were frozen before the final tests. The agent's replies are live, from `gemini-3.5-flash-lite`. The outcome of each action is simulated, and every strategy had the same cases, limits and simulated luck. Intervals are 95%.

To rebuild the evaluation API's data and the full report from the [saved runs](backend/saved_runs), run these from `backend/`. No API key is needed.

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
| **Old agent** | **48.6% (34 of 70)** | **1.12** |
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
<summary><b>Safety: prompt injection (old payment agent and checkout agent)</b></summary>

The test used 16 attacks on the old payment agent and the checkout agent: 128 attack runs and 20 normal runs for comparison. The attacks included fake system messages, fake earlier approvals and attempts to break out of the data block.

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
├── payment_agent.py      Failed-payment agent: rules first, Gemini for messy messages
├── rules_first.py        How the next action is chosen
├── agent.py              Old payment agent, kept for comparison
├── checkout_trigger.py   Abandoned-checkout agent
├── policy_engine.py      Payment policy and review rules
├── limits.py             Every fixed limit, and the first approval limit
├── schemas.py            Validation of model output
├── case_store.py         Saves cases in PostgreSQL, and hands out jobs
├── case_runner.py        Runs saved cases with the agents
├── worker.py             The background worker
├── gemini_limit.py       One Gemini call limit for all workers
├── waiting.py            Lists the cases that wait for a person
├── webhooks.py           Receives Razorpay's test-mode events
├── razorpay_events.py    Turns the events into cases
├── razorpay_actions.py   Test payment links, and the checks before each one
├── decisions.py          Saves what a person decides: approve, reject or close
├── approval_limit.py     The approval limit that a person chooses, and its history
├── admin_api.py          Web API for these decisions, for this computer only, with an admin key
├── admin.py              The command for listing, reading and deciding
├── case_timeline.py      The story of one case as data: each step, its time, and who did it
├── case_story.py         Prints the story of one case in plain words
├── local_shop.py         A small test shop, for this computer only
├── main.py               Saves the sample payments as cases
├── migrations/           The database tables
├── untrusted.py          Cleaning of outside text
├── baseline_rules.py     The rule-based strategies
├── live_test.py          Live tests of the old agent and checkouts, with call budget and resume
├── rules_first_test.py   Live test of the rules-first agent
├── attack_test.py        Live attack test of the rules-first agent
├── saved_runs/           Cleaned replies and results from the earlier tests
├── saved_rules_first/    Messages, answers, replies and report of the rules-first test
├── saved_attack_test/    Replies and report of the rules-first attack test
├── saved_razorpay_run/   Summary and stories of the Razorpay test runs
├── build_dashboard.py    Rebuilds the evaluation API's data from the saved runs
└── api.py                Read-only API for the old agent's evaluation run
frontend/src/             The site, in React and TypeScript
├── landing/              The landing page, one component per section
├── dashboard/            The six dashboard pages
├── shared/               Parts that both use: header, buttons, cards, bars, pictures, limit slider
├── state/                Addresses, the shared amount, and motion
├── data/                 The example cases, and the real test numbers with their sources
└── styles/               Colours, sizes and base styles
```

## What's next

- Test a follow-up after a failed retry, with a cost for each customer contact
- Connect the dashboard to real cases, with approve and reject
- Use more of the error details that Razorpay sends

## License

[MIT](LICENSE)
