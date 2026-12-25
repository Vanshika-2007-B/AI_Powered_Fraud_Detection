"""In-memory live store + real-time transaction simulator.

Holds every scored transaction the dashboard displays (the held-out
evaluation period, re-based onto the last 24 hours so trends look live,
followed by genuinely live scored events), the alert queue for
high-risk activity, and a background thread that keeps generating and
scoring transactions.  Subscribers (the SSE endpoint) are notified of
each new transaction so the dashboard updates the instant it is scored.
"""

from __future__ import annotations

import queue
import random
import threading
import time
from datetime import timedelta

from .data import LiveGenerator
from .engine import FRAUDULENT, SUSPICIOUS

MAX_STORED = 4000
ALERT_THRESHOLD = 70  # risk_score >= 70 -> instant alert


class LiveStore:
    def __init__(self, engine, seed=123):
        self.engine = engine
        self.lock = threading.Lock()
        self.transactions = []   # scored result dicts, oldest -> newest
        self.alerts = []
        self.seq = 0
        self._alert_seq = 0
        self.subscribers = []
        self.running = True
        self.paused = False
        self._force_fraud_next = False
        self.generator = LiveGenerator(engine.users, random.Random(seed))
        self._thread = None

    # ------------------------------------------------------------------
    def seed_from_evaluation(self, sim_now):
        """Populate the store with the held-out evaluation transactions.

        Their timestamps are linearly re-based into the 24 hours ending
        at `sim_now` (the simulator clock) so the trend charts have a
        full day of history the moment the dashboard opens.  Only the
        timestamps change - scores/classifications are the model's real
        outputs on those transactions."""
        results = self.engine.test_results
        if not results:
            return
        t_min = min(r["timestamp"] for r in results)
        t_max = max(r["timestamp"] for r in results)
        span = max(1.0, (t_max - t_min).total_seconds())
        window_start = sim_now - timedelta(hours=23, minutes=59)
        window_span = 23 * 3600 + 59 * 60
        # Raise alerts for the 25 most recent blocked transactions so the
        # dashboard's alert queue is populated on first load; live fraud
        # creates alerts as it is scored.
        fraud_idx = {i for i, r in enumerate(results)
                     if r["risk_score"] >= ALERT_THRESHOLD}
        alert_idx = set(sorted(fraud_idx)[-25:])
        with self.lock:
            for i, r in enumerate(results):
                frac = (r["timestamp"] - t_min).total_seconds() / span
                r = dict(r)
                r["timestamp"] = window_start + timedelta(
                    seconds=frac * window_span)
                self._append_locked(r, alert=i in alert_idx)

    def _append_locked(self, result, alert=True):
        self.seq += 1
        result["seq"] = self.seq
        self.transactions.append(result)
        if len(self.transactions) > MAX_STORED:
            del self.transactions[:1024]
        if alert and result["risk_score"] >= ALERT_THRESHOLD:
            self._alert_seq += 1
            self.alerts.insert(0, {
                "id": self._alert_seq,
                "seq": result["seq"],
                "timestamp": result["timestamp"],
                "user_id": result["user_id"],
                "user_name": result["user_name"],
                "risk_score": result["risk_score"],
                "classification": result["classification"],
                "amount": result["amount"],
                "merchant": result["merchant"],
                "city": result["city"],
                "scenario": result.get("scenario"),
                "reasons": result["reasons"][:3],
                "status": "open",
            })
        payload = self.engine.public_result(result)
        for q in list(self.subscribers):
            q.put_nowait(payload)

    def add_result(self, result):
        with self.lock:
            self._append_locked(result)

    # ------------------------------------------------------------------
    def subscribe(self):
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    # ------------------------------------------------------------------
    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="fraud-simulator")
        self._thread.start()

    def _loop(self):
        while self.running:
            if self.paused:
                time.sleep(0.3)
                continue
            force = self._force_fraud_next
            self._force_fraud_next = False
            try:
                txn = self.generator.next_txn(force_fraud=force)
                result = self.engine.score(txn, update_profile=True)
                self.add_result(result)
            except Exception as exc:  # never let the stream die silently
                print(f"[simulator] error: {exc!r}", flush=True)
            time.sleep(1.4)

    def inject_fraud(self):
        self._force_fraud_next = True

    def stop(self):
        self.running = False

    # ------------------------------------------------------------------
    def recent(self, since_seq=0, limit=100):
        with self.lock:
            items = [r for r in self.transactions if r["seq"] > since_seq]
            items = items[-limit:]
            return [self.engine.public_result(r) for r in items]

    def filtered(self, classification=None, query=None, min_risk=0, limit=200):
        q = (query or "").lower()
        with self.lock:
            out = []
            for r in reversed(self.transactions):
                if classification and r["classification"] != classification:
                    continue
                if r["risk_score"] < min_risk:
                    continue
                if q and q not in (r["user_name"].lower(), r["merchant"].lower(),
                                   r["city"].lower(), r["user_id"].lower(),
                                   r["category"].lower()):
                    continue
                out.append(self.engine.public_result(r))
                if len(out) >= limit:
                    break
            return out

    def get_alerts(self, status=None):
        with self.lock:
            items = [dict(a) for a in self.alerts
                     if status is None or a["status"] == status]
            for a in items:
                a["timestamp"] = a["timestamp"].isoformat()
            return items

    def acknowledge(self, alert_id):
        with self.lock:
            for a in self.alerts:
                if a["id"] == alert_id:
                    a["status"] = "acknowledged"
                    return dict(a)
        return None

    # ------------------------------------------------------------------
    def summary(self):
        """KPIs + 24h trend buckets + distributions for the dashboard."""
        with self.lock:
            txns = list(self.transactions)
            alerts = list(self.alerts)
        now = self.generator.clock
        window_start = now - timedelta(hours=24)

        buckets = []
        for h in range(24):
            start = window_start + timedelta(hours=h)
            end = start + timedelta(hours=1)
            in_bucket = [r for r in txns if start <= r["timestamp"] < end]
            buckets.append({
                "hour_start": start.isoformat(),
                "label": start.strftime("%H:00"),
                "total": len(in_bucket),
                "legitimate": sum(1 for r in in_bucket
                                  if r["classification"] == "Legitimate"),
                "suspicious": sum(1 for r in in_bucket
                                  if r["classification"] == "Suspicious"),
                "fraudulent": sum(1 for r in in_bucket
                                  if r["classification"] == "Fraudulent"),
                "avg_risk": round(sum(r["risk_score"] for r in in_bucket)
                                  / len(in_bucket), 1) if in_bucket else 0,
                "amount_blocked": round(sum(r["amount"] for r in in_bucket
                                            if r["classification"]
                                            == "Fraudulent"), 2),
            })

        dist = {"Legitimate": 0, "Suspicious": 0, "Fraudulent": 0}
        for r in txns:
            dist[r["classification"]] = dist.get(r["classification"], 0) + 1

        scenario_blocked = {}
        for r in txns:
            if r.get("label") == 1 and r.get("scenario"):
                s = scenario_blocked.setdefault(
                    r["scenario"], {"total": 0, "blocked": 0})
                s["total"] += 1
                if r["classification"] == FRAUDULENT:
                    s["blocked"] += 1
                elif r["classification"] == SUSPICIOUS:
                    s["blocked"] += 0  # flagged for review, not blocked

        reasons_agg = {}
        for r in txns:
            if r["classification"] in (SUSPICIOUS, FRAUDULENT):
                for reason in r["reasons"]:
                    key = reason["text"].split(":")[0].split(" is ")[0]
                    reasons_agg[key] = reasons_agg.get(key, 0) + 1
        top_reasons = [
            {"reason": k, "count": v}
            for k, v in sorted(reasons_agg.items(), key=lambda kv: -kv[1])[:6]
        ]

        per_user_risk = {}
        for r in txns:
            u = per_user_risk.setdefault(r["user_id"], {
                "user_id": r["user_id"], "user_name": r["user_name"],
                "count": 0, "fraud": 0, "max_risk": 0,
                "amount_blocked": 0.0})
            u["count"] += 1
            u["max_risk"] = max(u["max_risk"], r["risk_score"])
            if r["classification"] == FRAUDULENT:
                u["fraud"] += 1
                u["amount_blocked"] += r["amount"]
        risky_users = sorted(per_user_risk.values(),
                             key=lambda u: -u["max_risk"])[:6]

        return {
            "now": now.isoformat(),
            "paused": self.paused,
            "total_monitored": len(txns),
            "fraud_blocked": dist.get(FRAUDULENT, 0),
            "suspicious_review": dist.get(SUSPICIOUS, 0),
            "legitimate": dist.get("Legitimate", 0),
            "open_alerts": sum(1 for a in alerts if a["status"] == "open"),
            "total_alerts": len(alerts),
            "amount_blocked": round(sum(r["amount"] for r in txns
                                        if r["classification"] == FRAUDULENT), 2),
            "avg_risk": round(sum(r["risk_score"] for r in txns)
                              / len(txns), 1) if txns else 0,
            "distribution": dist,
            "trends": buckets,
            "scenario_detection": scenario_blocked,
            "top_reasons": top_reasons,
            "riskiest_users": risky_users,
            "latest_seq": self.seq,
        }
