"""FastAPI scoring service with a background Kafka consumer.

Environment:
  MODEL_BUNDLE      path to a .joblib bundle written by cats.experiments
  KAFKA_BOOTSTRAP   e.g. kafka:9092 (unset = HTTP only, no consumer)
  IN_TOPIC          default cats.telemetry
  OUT_TOPIC         default cats.scores ("" to disable)
  TORCH_THREADS     default 1

Endpoints: GET /health, GET /stats, GET /recent?n=600, POST /score, POST /reset
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from .core import StreamScorer, load_bundle


class Stats:
    def __init__(self, maxlen: int = 50_000):
        self.lock = threading.Lock()
        self.recent = deque(maxlen=5_000)
        self.e2e_ms = deque(maxlen=maxlen)
        self.model_ms = deque(maxlen=maxlen)
        self.reset()

    def reset(self):
        with self.lock:
            self.n = 0
            self.alerts = 0
            self.tp = self.fp = self.fn = 0
            self.first_ns = self.last_ns = None
            self.recent.clear(); self.e2e_ms.clear(); self.model_ms.clear()

    def add(self, rec: dict, e2e_ms: float | None):
        now = time.time_ns()
        with self.lock:
            self.n += 1
            self.first_ns = self.first_ns or now
            self.last_ns = now
            self.recent.append(rec)
            self.model_ms.append(rec["model_ms"])
            if e2e_ms is not None:
                self.e2e_ms.append(e2e_ms)
            if rec["alert"]:
                self.alerts += 1
            y = rec.get("y")
            if y is not None and not rec.get("warming_up"):
                a, t = bool(rec["alert"]), bool(y)
                self.tp += a and t; self.fp += a and not t; self.fn += (not a) and t

    def summary(self) -> dict:
        # copy under the lock, compute outside it, so a dashboard poll never stalls the consumer thread
        with self.lock:
            e2e, mdl = np.fromiter(self.e2e_ms, float), np.fromiter(self.model_ms, float)
            n, alerts, tp, fp, fn = self.n, self.alerts, self.tp, self.fp, self.fn
            dur = (self.last_ns - self.first_ns) / 1e9 if self.n > 1 else None

        def pct(a, q):
            return float(np.percentile(a, q)) if len(a) else None
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"messages": n, "alerts": alerts,
                "throughput_msg_s": (n - 1) / dur if dur else None,
                "e2e_p50_ms": pct(e2e, 50), "e2e_p95_ms": pct(e2e, 95), "e2e_p99_ms": pct(e2e, 99),
                "model_p50_ms": pct(mdl, 50), "model_p95_ms": pct(mdl, 95),
                "online_precision": p, "online_recall": r,
                "online_f1": 2 * p * r / (p + r) if p + r else 0.0}


STATE: dict = {}


def consume_loop(stop: threading.Event):
    from confluent_kafka import Consumer, Producer
    boot = os.environ["KAFKA_BOOTSTRAP"]
    c = Consumer({"bootstrap.servers": boot, "group.id": os.environ.get("GROUP_ID", "cats-scorer"),
                  "auto.offset.reset": "earliest", "enable.auto.commit": True})
    c.subscribe([os.environ.get("IN_TOPIC", "cats.telemetry")])
    out_topic = os.environ.get("OUT_TOPIC", "cats.scores")
    prod = Producer({"bootstrap.servers": boot, "linger.ms": 5}) if out_topic else None
    scorer: StreamScorer = STATE["stream_scorer"]
    stats: Stats = STATE["stats"]
    while not stop.is_set():
        msg = c.poll(0.5)
        if msg is None or msg.error():
            continue
        m = json.loads(msg.value())
        res = scorer.update(m["x"])
        rec = {"i": m.get("i"), "ts": m.get("ts"), "y": m.get("y"), **res}
        e2e = (time.time_ns() - m["sent_ns"]) / 1e6 if "sent_ns" in m else None
        rec["e2e_ms"] = e2e
        stats.add(rec, e2e)
        if prod is not None and not res["warming_up"]:
            prod.produce(out_topic, json.dumps(rec).encode(), key=b"cats")
            prod.poll(0)
    c.close()
    if prod is not None:
        prod.flush(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = load_bundle(os.environ.get("MODEL_BUNDLE", "artifacts/models/model.joblib"))
    STATE.update(bundle=bundle, stream_scorer=StreamScorer(bundle), http_scorer=StreamScorer(bundle), stats=Stats())
    stop = threading.Event()
    th = None
    if os.environ.get("KAFKA_BOOTSTRAP"):
        th = threading.Thread(target=consume_loop, args=(stop,), daemon=True)
        th.start()
    yield
    stop.set()
    if th:
        th.join(timeout=5)


app = FastAPI(title="CATS v2 anomaly scorer", lifespan=lifespan)


class Point(BaseModel):
    x: list[float]


@app.get("/health")
def health():
    s = STATE["stream_scorer"]
    return {"ok": True, "model": s.run, "window": s.window, "threshold": s.threshold, "channels": s.channels}


@app.post("/score")
def score(p: Point):
    """Score one new row with the HTTP scorer's own buffer (separate from the Kafka stream)."""
    return STATE["http_scorer"].update(p.x)


@app.get("/stats")
def stats():
    s = STATE["stream_scorer"]
    return {"model": s.run, "window": s.window, "threshold": s.threshold, **STATE["stats"].summary()}


@app.get("/recent")
def recent(n: int = 600):
    with STATE["stats"].lock:
        return list(STATE["stats"].recent)[-n:]


@app.post("/reset")
def reset():
    STATE["stats"].reset()
    STATE["stream_scorer"].reset()
    return {"ok": True}
