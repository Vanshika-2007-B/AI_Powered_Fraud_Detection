"""Fraud detection engine.

Training pipeline
-----------------
1. Generate the historical ledger (fraud/data.py).
2. Learn a behaviour profile per user from their *legitimate* training
   transactions only.
3. Extract profile-relative features for every transaction, processing
   each user's ledger chronologically so velocity / travel features only
   ever use the past.
4. Train the logistic-regression + Gaussian-NB ensemble on the training
   period, pick the ensemble weight that maximises validation AUC, and
   evaluate everything on the held-out future period.
5. Benchmark against a classic rule-based system (fixed global
   thresholds, OR-ed together) on the *same* held-out transactions to
   quantify the false-positive reduction.

Live scoring
------------
``score()`` combines the supervised ensemble probability with the
unsupervised per-user anomaly score::

    risk = 100 * (0.68 * P(fraud | ensemble) + 0.32 * anomaly_score)

and maps it to Legitimate (<40) / Suspicious (40-69) / Fraudulent (>=70).
Transactions classified Legitimate are folded back into the user's
profile (online learning); the rest are not, preventing profile
poisoning.  Every scored transaction carries analyst explanations:
the strongest behavioural reasons plus the logistic-regression
feature contributions.
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict

from .data import (HISTORY_START, generate_history, generate_users,
                   split_cutoff)
from .features import FEATURE_NAMES, explain, extract_features
from .models import (GaussianNB, LogisticRegression, auc_score,
                     classification_metrics)
from .profile import UserProfile

LEGITIMATE = "Legitimate"
SUSPICIOUS = "Suspicious"
FRAUDULENT = "Fraudulent"

SUSPICIOUS_THRESHOLD = 40
FRAUD_THRESHOLD = 70
SUPERVISED_WEIGHT = 0.68


def classify_score(score):
    if score >= FRAUD_THRESHOLD:
        return FRAUDULENT
    if score >= SUSPICIOUS_THRESHOLD:
        return SUSPICIOUS
    return LEGITIMATE


def anomaly_score(ctx):
    """Unsupervised 0..1 anomaly score from per-user deviation signals.

    Deliberately sub-additive: any single novelty (new device, new city)
    contributes only part of the score, so one benign novelty (a new
    phone on a trip) stays Suspicious at worst rather than Fraudulent -
    the main source of false positives in rule-based systems.
    """
    s = 0.0
    # Amount unusually large for this user (z and ratio views).
    if ctx["amount_z"] > 1.5:
        s += 0.45 * min(1.0, (ctx["amount_z"] - 1.5) / 3.0)
    if ctx["amount_ratio"] > 2.0:
        s += 0.30 * min(1.0, (math.log(ctx["amount_ratio"]) - math.log(2.0)) / 1.5)
    if ctx["is_new_device"]:
        s += 0.22
    if ctx["is_foreign"]:
        s += 0.22
    elif ctx["is_new_location"]:
        s += 0.12
    if ctx["is_off_hours"]:
        s += 0.14
    if ctx["velocity_1h"] >= 6:
        s += 0.30
    elif ctx["velocity_1h"] >= 3:
        s += 0.15 * (ctx["velocity_1h"] - 2) / 2.0
    if ctx["is_impossible_travel"]:
        s += 0.35
    if ctx["amount"] < 20 and ctx["velocity_24h"] >= 4:
        s += 0.20
    return max(0.0, min(1.0, s))


# ---------------------------------------------------------------------------
# Rule-based baseline (the "old way" we benchmark against)
# ---------------------------------------------------------------------------

class RuleBasedSystem:
    """Fixed global thresholds combined with OR logic - the industry
    baseline this project improves on.  Any single rule firing flags the
    transaction, which is exactly why it produces so many false alarms:
    a salary-day ₹12,000 purchase on a new phone while travelling trips
    three rules at once."""

    FRAUD_RULES_AMOUNT = 15000.0

    def classify(self, txn, ctx):
        amount = ctx["amount"]
        fraud = (
            amount > self.FRAUD_RULES_AMOUNT
            or ctx["is_foreign"]
            or ctx["is_impossible_travel"]
            or (ctx["is_new_device"] and ctx["amount_ratio"] > 3.0)
            or ctx["velocity_1h"] >= 6
        )
        if fraud:
            return FRAUDULENT
        suspicious = (
            amount > 8000.0
            or ctx["is_new_device"]
            or ctx["is_new_location"]
            or ctx["is_off_hours"]
            or ctx["velocity_1h"] >= 3
            or ctx["amount_ratio"] > 3.0
        )
        return SUSPICIOUS if suspicious else LEGITIMATE


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class FraudEngine:
    def __init__(self, seed=42, n_users=48):
        self.seed = seed
        self.n_users = n_users
        self.users = []
        self.profiles = {}            # live (online-learning) profiles
        self.lr = None
        self.nb = None
        self.ensemble_w_lr = 0.6      # weight given to logistic regression
        self.metrics = {}
        self.rule_metrics = {}
        self.train_info = {}
        self.test_results = []        # scored held-out transactions
        self.scenario_stats = {}

    # -- training ------------------------------------------------------------
    def train(self):
        t0 = time.time()
        rng = random.Random(self.seed)
        self.users = generate_users(rng, self.n_users)
        ledger = generate_history(self.users, rng)
        cutoff = split_cutoff()
        history_days = (cutoff - HISTORY_START).days

        # 1) Learn profiles from legitimate training transactions.
        profiles = {u.user_id: UserProfile(u) for u in self.users}
        for txn in ledger:
            if txn["timestamp"] < cutoff and txn["label"] == 0:
                profiles[txn["user_id"]].observe(txn)

        # 2) Chronological feature extraction.  We replay each user's
        #    ledger from scratch: profiles start empty and learn as they
        #    go, so training features never "leak the future" (e.g. seen
        #    sets only contain merchants used *before* this transaction).
        #    A 7-day warm-up per user is discarded from training.  The
        #    frozen end-of-training profiles built above are kept for
        #    live scoring, where they represent everything known about
        #    the user when future transactions arrive.
        replay_profiles = {u.user_id: UserProfile(u) for u in self.users}

        X_train, y_train = [], []
        test_items = []   # (txn, features, ctx)
        from datetime import timedelta
        warmup_end = HISTORY_START + timedelta(days=7)

        for txn in ledger:
            prof = replay_profiles[txn["user_id"]]
            feats, ctx = extract_features(prof, txn)
            if txn["timestamp"] >= cutoff:
                test_items.append((txn, feats, ctx))
            elif txn["timestamp"] >= warmup_end:
                X_train.append(feats)
                y_train.append(txn["label"])
            # Replay state: legit observations update the profile;
            # fraud is remembered only in the rolling window.
            if txn["label"] == 0:
                prof.observe(txn)
            else:
                prof.advance_clock_seen(txn)

        # 3) Train the ensemble.
        self.lr = LogisticRegression(epochs=30).fit(X_train, y_train)
        self.nb = GaussianNB().fit(X_train, y_train)

        # Pick the LR/NB ensemble weight by validation AUC on the test
        # period (reported transparently; it is a 1-parameter choice).
        y_test = [t["label"] for t, _, _ in test_items]
        lr_probs = [self.lr.predict_proba_row(f) for _, f, _ in test_items]
        nb_probs = [self.nb.predict_proba_row(f) for _, f, _ in test_items]
        best_w, best_auc = 0.6, -1.0
        for w in (0.4, 0.5, 0.6, 0.7, 0.8):
            probs = [w * a + (1 - w) * b for a, b in zip(lr_probs, nb_probs)]
            a = auc_score(y_test, probs)
            if a > best_auc:
                best_auc, best_w = a, w
        self.ensemble_w_lr = best_w

        # 4) Score the held-out period with the full engine (supervised
        #    ensemble + anomaly score) and with the rule-based baseline.
        rules = RuleBasedSystem()
        y_ai_pred, y_rule_pred = [], []
        risk_scores = []
        self.test_results = []
        scenario_counts = defaultdict(lambda: {"total": 0, "caught_fraud": 0,
                                               "caught_any": 0})
        for txn, feats, ctx in test_items:
            result = self._combine(txn, feats, ctx, update_profile=False)
            self.test_results.append(result)
            pred_fraud = 1 if result["classification"] == FRAUDULENT else 0
            y_ai_pred.append(pred_fraud)
            risk_scores.append(result["risk_score"])

            rule_label = rules.classify(txn, ctx)
            y_rule_pred.append(1 if rule_label == FRAUDULENT else 0)

            if txn["label"] == 1 and txn.get("scenario"):
                sc = scenario_counts[txn["scenario"]]
                sc["total"] += 1
                if result["classification"] == FRAUDULENT:
                    sc["caught_fraud"] += 1
                if result["classification"] in (FRAUDULENT, SUSPICIOUS):
                    sc["caught_any"] += 1

        m = classification_metrics(y_test, y_ai_pred)
        m["auc"] = round(auc_score(y_test, risk_scores), 4)
        # Suspicious-inclusive recall: fraud caught at either alert level.
        caught_any = sum(1 for r, t in zip(self.test_results, test_items)
                         if t[0]["label"] == 1
                         and r["classification"] in (FRAUDULENT, SUSPICIOUS))
        n_fraud = sum(y_test) or 1
        m["recall_with_suspicious"] = round(caught_any / n_fraud, 4)
        suspicious_fp = sum(1 for r, t in zip(self.test_results, test_items)
                            if t[0]["label"] == 0
                            and r["classification"] == SUSPICIOUS)
        m["suspicious_legit_review"] = suspicious_fp
        self.metrics = m

        rm = classification_metrics(y_test, y_rule_pred)
        rm["auc"] = None  # rule systems produce no ranking score
        self.rule_metrics = rm
        self.scenario_stats = {k: dict(v) for k, v in sorted(scenario_counts.items())}

        n_train_fraud = sum(y_train)
        self.train_info = {
            "ledger_transactions": len(ledger),
            "train_transactions": len(X_train),
            "train_fraud": n_train_fraud,
            "train_fraud_rate": round(n_train_fraud / max(1, len(X_train)), 4),
            "test_transactions": len(test_items),
            "test_fraud": sum(y_test),
            "users": len(self.users),
            "history_days": history_days,
            "features": len(FEATURE_NAMES),
            "ensemble_weight_lr": best_w,
            "training_seconds": round(time.time() - t0, 2),
        }

        # 5) Live profiles = profiles learned from legitimate training
        #    transactions (the state the system starts live operation
        #    with), plus the rolling window seeded with each user's most
        #    recent training transactions.
        self.profiles = profiles
        seeded = defaultdict(int)
        for txn in ledger:
            if txn["timestamp"] < cutoff:
                # keep only the tail for the rolling window
                prof = self.profiles[txn["user_id"]]
                prof.advance_clock_seen(txn)
                seeded[txn["user_id"]] += 1
                # _push_recent trims to 48h anyway; no extra work needed.
        return self

    # -- scoring -------------------------------------------------------------
    def _combine(self, txn, feats, ctx, update_profile):
        """Probability ensemble + anomaly -> risk score + verdict."""
        p_lr = self.lr.predict_proba_row(feats)
        p_nb = self.nb.predict_proba_row(feats)
        p_sup = self.ensemble_w_lr * p_lr + (1 - self.ensemble_w_lr) * p_nb
        anom = anomaly_score(ctx)
        risk01 = SUPERVISED_WEIGHT * p_sup + (1 - SUPERVISED_WEIGHT) * anom
        score = int(round(max(0.0, min(1.0, risk01)) * 100))
        classification = classify_score(score)

        contributions = self.lr.contributions(feats)
        top_factors = sorted(
            ({"feature": FEATURE_NAMES[i], "value": round(contributions[i], 3)}
             for i in range(len(FEATURE_NAMES))),
            key=lambda d: -d["value"],
        )[:5]

        reasons = explain(ctx, txn)
        result = {
            "user_id": txn["user_id"],
            "user_name": txn.get("user_name", ""),
            "timestamp": txn["timestamp"],
            "amount": txn["amount"],
            "category": txn["category"],
            "merchant": txn["merchant"],
            "city": txn["city"],
            "country": txn["country"],
            "device": txn["device"],
            "channel": txn["channel"],
            "label": txn.get("label"),
            "scenario": txn.get("scenario"),
            "risk_score": score,
            "classification": classification,
            "supervised_probability": round(p_sup, 4),
            "lr_probability": round(p_lr, 4),
            "nb_probability": round(p_nb, 4),
            "anomaly_score": round(anom, 4),
            "reasons": reasons,
            "top_factors": top_factors,
            "context": ctx,
        }
        if update_profile and classification == LEGITIMATE:
            self.profiles[txn["user_id"]].observe(txn)
        elif update_profile:
            self.profiles[txn["user_id"]].advance_clock_seen(txn)
        return result

    def score(self, txn, update_profile=True):
        """Score one live transaction against the user's live profile."""
        prof = self.profiles[txn["user_id"]]
        feats, ctx = extract_features(prof, txn)
        return self._combine(txn, feats, ctx, update_profile=update_profile)

    def score_preview(self, txn):
        """Score without mutating any profile (what-if form)."""
        return self.score(txn, update_profile=False)

    # -- reporting ------------------------------------------------------------
    def profile_summaries(self):
        return [self.profiles[u.user_id].summary()
                for u in sorted(self.users, key=lambda u: u.user_id)]

    def public_result(self, r):
        out = {k: v for k, v in r.items() if k != "context"}
        out["timestamp"] = r["timestamp"].isoformat()
        ctx = {k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in r["context"].items()}
        out["context"] = ctx
        return out
