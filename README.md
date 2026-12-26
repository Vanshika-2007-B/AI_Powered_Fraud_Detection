# 🛡️ FraudShield AI — AI Fraud Anomaly & Detection System

A real-time financial fraud detection system that **learns each customer's
normal behaviour** from historical transactions, scores every new
transaction for fraud risk, and classifies it as **Legitimate**,
**Suspicious**, or **Fraudulent** — with instant alerts and an admin
dashboard showing fraud trends as they happen.

Built with **pure Python standard library** (no pip installs) — the ML
models (logistic regression, Gaussian Naive Bayes) are implemented from
scratch, so it runs anywhere Python 3.9+ does.

## ▶️ Run it

```bash
python3 app.py            # trains the model (~1s), then serves on :8000
# open http://localhost:8000
PORT=9000 python3 app.py  # custom port
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

## 🌍 Live public demo

**https://cdn.jsdelivr.net/gh/Vanshika-2007-B/AI_Powered_Fraud_Detection@arena/393c49c3-ai-powered-fraud-detection/docs/index.html**
(static demo in `docs/`, served globally from this repo via CDN: the same
dashboard, with transactions generated and scored by an in-browser simulation
of this engine, since static hosting cannot run Python. The Model Performance
numbers shown are the real Python results. For the pretty `github.io` URL,
enable Pages once: repo Settings → Pages → Deploy from branch →
`arena/393c49c3-ai-powered-fraud-detection` + `/docs`.)

## 🌍 Deploy globally (free, ~2 minutes)

The app is deployment-ready: it binds `0.0.0.0:$PORT`, has a `/health`
endpoint, needs **zero** pip packages or env vars, and ships with a
`Dockerfile`, `render.yaml` blueprint, and `Procfile`.

**Option A — Render (free `onrender.com` URL):**
1. Create a free account at [render.com](https://render.com) and connect this GitHub repo.
2. **New → Blueprint**, select this repo/branch, click **Apply**.
3. Wait ~2 minutes for the build → you get `https://fraudshield-ai-xxxx.onrender.com` to share with anyone.
   (Free plan sleeps after ~15 min idle and wakes in ~30–60 s on the next visit.)

**Option B — any Docker host (Railway, Fly.io, a VPS):**
```bash
docker build -t fraudshield-ai .
docker run -p 8000:8000 -e PORT=8000 fraudshield-ai
```

**Option C — Heroku-style PaaS:** the `Procfile` (`web: python3 app.py`) is all it needs.

## How it works

```
                        historical ledger (12,831 txns, 48 customers)
                                     │
              ┌──────────────────────┴──────────────────────┐
              │  1. Behaviour profiles (per user, learned   │
              │     from known-legitimate transactions)     │
              │     typical spend · devices · cities ·      │
              │     merchants · active hours · velocity     │
              └──────────────────────┬──────────────────────┘
                                     │ 21 profile-relative features
              ┌──────────────────────┴──────────────────────┐
              │  2. Ensemble: Logistic Regression +         │
              │     Gaussian Naive Bayes  →  P(fraud)       │
              │  3. Unsupervised per-user anomaly score     │
              └──────────────────────┬──────────────────────┘
                                     │ risk = 100·(0.68·P + 0.32·anomaly)
                    ┌────────────────┼────────────────┐
                 0–39            40–69             70–100
              Legitimate       Suspicious        Fraudulent
                                            → instant alert 🚨
```

### 1. Behavioural profiling (`fraud/profile.py`)
For every user the system learns, from their legitimate history: median/mean/std
of spend, trusted devices, cities, merchants and categories, and the hours
they are normally active. Profiles update **online** — but only with
transactions the engine itself clears as Legitimate, so fraudsters can't
slowly "train" the profile to accept their pattern (profile poisoning).

### 2. Profile-relative features (`fraud/features.py`)
Every transaction is described *relative to its owner's history*, not by
global thresholds: amount z-score and ratio vs the user's typical spend,
new device / merchant / category / location, distance from home, foreign
flag, off-hours flag, velocity (1h / 24h), time since last transaction,
and **impossible-travel speed** (haversine distance ÷ time gap).

### 3. Ensemble + anomaly scoring (`fraud/models.py`, `fraud/engine.py`)
- **Logistic regression** (mini-batch SGD, class-weighted for the ~6%
  fraud rate) + **Gaussian Naive Bayes**, combined with an AUC-chosen weight.
- An **unsupervised anomaly score** captures "weird *for this user*" signals
  never labelled in training. It is deliberately sub-additive: one benign
  novelty (new phone on a trip) reaches *Suspicious*, not *Fraudulent*.
- Explanation: every verdict carries the top behavioural reasons
  ("Amount ₹28,000 is 7.5× this user's typical ₹3,714", "Impossible travel:
  Chennai → Dubai in 5 min") plus logistic-regression feature contributions.

### 4. Real-time stream (`fraud/store.py`, `app.py`)
A background simulator generates live transactions (including fraud bursts)
against a simulation clock. Scores are pushed to the dashboard over
**Server-Sent Events** (`/api/stream`, with polling fallback); risk ≥ 70
fires an **instant alert** (toast + alert queue) with one-click acknowledge.

## Measured results (held-out test period)

The last ~28% of the ledger (3,544 transactions, 217 fraud) is never used
for training. Same transactions, two systems:

| Metric | **AI ensemble (this system)** | Rule-based baseline |
|---|---|---|
| Precision | **90.7%** | 24.2% |
| Recall (blocked outright) | **81.1%** | 58.1% |
| Recall incl. Suspicious review queue | **96.8%** | — |
| F1 score | **0.856** | 0.342 |
| False-positive rate | **0.54%** (18 false alarms) | 11.9% (395 false alarms) |
| Accuracy | **98.3%** | 86.3% |
| ROC-AUC | **0.986** | n/a |

→ **~22× fewer false positives** than fixed global rules (the usual
"amount > ₹15,000 OR foreign OR new device" OR-logic), while blocking
*more* fraud. That is the core promise of behavioural ML over rules:
signals are combined probabilistically and personalised per user.

Fraud patterns injected in the test data — *account takeover (30/30
blocked), impossible travel (30/30), oversized purchase (27/27),
card-testing bursts (55/55 flagged), velocity drains (68/75 flagged)*.

The rule baseline is implemented in `RuleBasedSystem` and the comparison
is recomputed on every boot — see the **Model Performance** tab.

## Admin dashboard

- **Overview** — KPIs (monitored, blocked, amount protected ₹, open alerts),
  24-hour fraud-trend chart (stacked bars + avg-risk line), classification
  donut, detection-by-attack-pattern, top risk signals, riskiest users,
  live transaction feed.
- **Live Transactions** — filter by verdict / search / minimum risk;
  click any row for reasons, contributing factors, behavioural context and
  model probabilities.
- **Alerts** — instant high-risk alert queue with analyst acknowledge.
- **Behaviour Profiles** — what the engine learned per customer
  (typical spend, activity-by-hour, devices, cities, merchants).
- **Model Performance** — AI vs rule-based metrics, confusion matrix,
  detection per attack pattern, training provenance.
- **Live Risk Scorer** — score any transaction against any user's profile,
  with presets (normal purchase, account takeover, impossible travel,
  oversized purchase). Sidebar buttons pause the stream or **⚔️ Inject
  attack** to fire a fraud attempt at the engine live.

## API

| Endpoint | Description |
|---|---|
| `GET /api/summary` | KPIs, 24h trends, distributions, top reasons |
| `GET /api/transactions?classification=&q=&min_risk=&since=` | Scored transactions (with explanations) |
| `GET /api/alerts` · `POST /api/alerts/<id>/acknowledge` | Alert queue |
| `GET /api/users` · `GET /api/users/<id>` | Learned behaviour profiles |
| `GET /api/metrics` | AI vs rule-based evaluation |
| `GET /api/stream` | Server-Sent Events live feed |
| `POST /api/score` | Score a transaction (what-if; never mutates profiles) |
| `POST /api/simulate/inject` · `/pause` · `/resume` | Stream controls |
| `GET /api/catalog` | Users, cities, devices, merchants for the scorer form |

## Project structure

```
app.py                  HTTP server (stdlib ThreadingHTTPServer) + REST/SSE API
fraud/
  data.py               Synthetic customers, ledger & 5 fraud patterns, live generator
  profile.py            Per-user behaviour profiles (online learning)
  features.py           21 profile-relative features + human-readable explanations
  models.py             Logistic Regression + Gaussian NB from scratch, metrics/AUC
  engine.py             Training pipeline, risk score, verdicts, rule-based baseline
  store.py              Live store, simulator thread, alerts, dashboard aggregates
static/                 Dashboard (vanilla HTML/CSS/JS, canvas charts, no CDN)
tests/test_fraud.py     16 unit/integration tests (stdlib unittest)
```

## Honest limitations & future scope

- Data is **synthetic but seeded**: patterns are realistic and labelled so
  metrics are reproducible, but a production system would train on a real
  bank ledger (same code path, swap `fraud/data.py`'s generator for a CSV
  loader) and add drift monitoring.
- Thresholds (40/70) and the 0.68/0.32 ensemble↔anomaly blend are validated
  on the held-out period; in production they would be tuned to a bank's
  review capacity and loss costs.
- Card-testing's first micro-transactions are inherently ambiguous — the
  system flags them *Suspicious* and blocks once the burst pattern firms
  up (55/55 flagged for review in the test set).
- Natural next steps: gradient-boosted trees or a sequence model over each
  user's transaction history, SHAP-style explanations, case-management
  workflow, and persisting profiles/alerts in a database.
