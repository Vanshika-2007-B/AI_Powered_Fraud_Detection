#!/usr/bin/env python3
"""AI Fraud Anomaly and Detection System - web server.

Pure Python standard library (no pip installs needed):

    python3 app.py            # http://0.0.0.0:8000

API
---
GET  /api/summary                 KPIs, 24h trends, distributions
GET  /api/transactions            scored transactions (filters, paging)
GET  /api/alerts                  high-risk alert queue
POST /api/alerts/<id>/acknowledge
GET  /api/users                   learned per-user behaviour profiles
GET  /api/users/<id>              one profile
GET  /api/metrics                 AI vs rule-based evaluation
GET  /api/stream                  Server-Sent Events live feed
POST /api/score                   score a transaction (what-if form)
POST /api/simulate/inject         inject a fraud attack into the stream
POST /api/simulate/pause|resume
"""

import json
import mimetypes
import os
import queue
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from fraud.data import (CITIES, DEVICE_POOL, MERCHANTS_BY_CATEGORY,
                        city_country)
from fraud.engine import FraudEngine
from fraud.store import LiveStore

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT, "static")

engine = FraudEngine(seed=42)
store = None  # initialised in main()


def _json(handler, obj, status=200):
    body = json.dumps(obj).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # keep console clean

    # ------------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)

        def q(name, default=None):
            v = qs.get(name)
            return v[0] if v else default

        try:
            if path == "/health":
                _json(self, {"status": "ok", "service": "fraudshield-ai"})
            elif path == "/api/summary":
                _json(self, store.summary())
            elif path == "/api/transactions":
                if q("since"):
                    try:
                        since = int(q("since"))
                    except ValueError:
                        since = 0
                    _json(self, {"transactions": store.recent(
                        since_seq=since, limit=int(q("limit", "100"))),
                        "latest_seq": store.seq})
                else:
                    _json(self, {"transactions": store.filtered(
                        classification=q("classification"),
                        query=q("q"),
                        min_risk=int(q("min_risk", "0")),
                        limit=int(q("limit", "200"))),
                        "latest_seq": store.seq})
            elif path == "/api/alerts":
                _json(self, {"alerts": store.get_alerts(q("status"))})
            elif path == "/api/users":
                _json(self, {"users": engine.profile_summaries()})
            elif path.startswith("/api/users/"):
                uid = path.split("/")[-1]
                prof = engine.profiles.get(uid)
                if prof is None:
                    _json(self, {"error": "user not found"}, 404)
                else:
                    _json(self, prof.summary())
            elif path == "/api/metrics":
                _json(self, {
                    "ai": engine.metrics,
                    "rule_based": engine.rule_metrics,
                    "scenario_stats": engine.scenario_stats,
                    "training": engine.train_info,
                    "thresholds": {"suspicious": 40, "fraudulent": 70},
                })
            elif path == "/api/catalog":
                _json(self, {
                    "cities": sorted(CITIES.keys()),
                    "devices": DEVICE_POOL,
                    "categories": sorted(MERCHANTS_BY_CATEGORY.keys()),
                    "merchants_by_category": MERCHANTS_BY_CATEGORY,
                    "users": [{"user_id": u.user_id, "user_name": u.name,
                               "home_city": u.home_city}
                              for u in engine.users],
                })
            elif path == "/api/stream":
                self._stream()
            elif path.startswith("/api/"):
                _json(self, {"error": "not found"}, 404)
            else:
                self._static(path)
        except BrokenPipeError:
            pass
        except Exception as exc:
            try:
                _json(self, {"error": repr(exc)}, 500)
            except Exception:
                pass

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode() or "{}") if raw else {}
        except ValueError:
            body = {}
        try:
            if path == "/api/score":
                self._score(body)
            elif path.startswith("/api/alerts/") and path.endswith("/acknowledge"):
                parts = path.split("/")
                alert_id = parts[parts.index("alerts") + 1]
                try:
                    alert_id = int(alert_id)
                except ValueError:
                    _json(self, {"error": "bad alert id"}, 400)
                    return
                ack = store.acknowledge(alert_id)
                if ack is None:
                    _json(self, {"error": "alert not found"}, 404)
                else:
                    ack["timestamp"] = ack["timestamp"].isoformat()
                    _json(self, {"alert": ack})
            elif path == "/api/simulate/inject":
                store.inject_fraud()
                _json(self, {"ok": True, "message": "fraud attack injected"})
            elif path == "/api/simulate/pause":
                store.paused = True
                _json(self, {"ok": True, "paused": True})
            elif path == "/api/simulate/resume":
                store.paused = False
                _json(self, {"ok": True, "paused": False})
            else:
                _json(self, {"error": "not found"}, 404)
        except Exception as exc:
            try:
                _json(self, {"error": repr(exc)}, 500)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _score(self, body):
        user_id = body.get("user_id")
        if user_id not in engine.profiles:
            _json(self, {"error": "unknown user_id"}, 400)
            return
        user = next(u for u in engine.users if u.user_id == user_id)
        try:
            amount = float(body.get("amount", 0))
            ts_raw = body.get("timestamp")
            if ts_raw:
                ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if ts.tzinfo is not None:
                    ts = ts.replace(tzinfo=None)
            else:
                ts = store.generator.clock
        except (TypeError, ValueError) as exc:
            _json(self, {"error": f"bad amount/timestamp: {exc}"}, 400)
            return
        city = body.get("city") or user.home_city
        if city not in CITIES:
            _json(self, {"error": f"unknown city {city!r}"}, 400)
            return
        txn = {
            "user_id": user_id,
            "user_name": user.name,
            "timestamp": ts,
            "amount": amount,
            "category": body.get("category") or "shopping",
            "merchant": body.get("merchant") or "Unknown Merchant",
            "city": city,
            "country": city_country(city),
            "device": body.get("device") or user.devices[0],
            "channel": body.get("channel") or "online",
            "label": None,
            "scenario": None,
        }
        result = engine.score_preview(txn)
        _json(self, engine.public_result(result))

    def _stream(self):
        q = store.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            # Initial snapshot of the most recent transactions.
            hello = {"type": "snapshot",
                     "transactions": store.recent(limit=30)}
            self.wfile.write(b"data: " + json.dumps(hello).encode() + b"\n\n")
            self.wfile.flush()
            while True:
                try:
                    item = q.get(timeout=15)
                    msg = {"type": "transaction", "transaction": item}
                    self.wfile.write(
                        b"data: " + json.dumps(msg).encode() + b"\n\n")
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            store.unsubscribe(q)

    def _static(self, path):
        if path == "/":
            path = "/index.html"
        rel = os.path.normpath(path.lstrip("/"))
        full = os.path.join(STATIC_DIR, rel)
        if not full.startswith(STATIC_DIR) or not os.path.isfile(full):
            _json(self, {"error": "not found"}, 404)
            return
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        with open(full, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global store
    port = int(os.environ.get("PORT", "8000"))
    print("Training fraud-detection ensemble on historical ledger...",
          flush=True)
    t0 = time.time()
    engine.train()
    print(f"  trained in {time.time() - t0:.1f}s | "
          f"AI precision={engine.metrics['precision']:.3f} "
          f"recall={engine.metrics['recall']:.3f} "
          f"AUC={engine.metrics['auc']:.3f} | "
          f"rule FP rate={engine.rule_metrics['false_positive_rate']:.3f} "
          f"vs AI {engine.metrics['false_positive_rate']:.3f}", flush=True)

    store = LiveStore(engine)
    store.seed_from_evaluation(store.generator.clock)
    store.start()
    print(f"  seeded {len(store.transactions)} historical transactions; "
          f"live stream running", flush=True)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"AI Fraud Detection System listening on 0.0.0.0:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        store.stop()
        server.shutdown()


if __name__ == "__main__":
    main()
