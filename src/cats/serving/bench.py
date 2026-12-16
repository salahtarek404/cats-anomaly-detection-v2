"""Latency / throughput benchmark.

Streaming (against the running Docker Compose stack, after the producer finished):
    python -m cats.serving.bench --api http://localhost:8000 --expect 100000

In-process, no Kafka (model + buffer + scaling cost per message):
    python -m cats.serving.bench --bundle artifacts/models/E4c_lstm_ae_w128_last16.joblib --replay artifacts/replay.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def bench_inprocess(bundle_path: str, replay: str, n: int) -> dict:
    import pandas as pd
    from .core import StreamScorer, load_bundle
    b = load_bundle(bundle_path)
    sc = StreamScorer(b)
    df = pd.read_csv(replay, nrows=n + sc.window)
    X = df[[c for c in df.columns if c not in ("i", "ts", "y")]].to_numpy()
    lat = []
    t0 = time.perf_counter()
    for x in X:
        t = time.perf_counter()
        r = sc.update(x)
        if not r["warming_up"]:
            lat.append((time.perf_counter() - t) * 1e3)
    total = time.perf_counter() - t0
    lat = np.array(lat)
    return {"mode": "in-process", "model": b["run"], "messages": int(len(X)),
            "throughput_msg_s": len(X) / total, "model_p50_ms": float(np.percentile(lat, 50)),
            "model_p95_ms": float(np.percentile(lat, 95)), "model_p99_ms": float(np.percentile(lat, 99))}


def bench_stream(api: str, expect: int, timeout: float) -> dict:
    import requests
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        s = requests.get(f"{api}/stats", timeout=5).json()
        if s["messages"] >= expect or (last is not None and s["messages"] == last and s["messages"] > 0):
            break
        last = s["messages"]
        time.sleep(3)
    s["mode"] = "kafka-stream"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api")
    ap.add_argument("--expect", type=int, default=100_000)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--bundle")
    ap.add_argument("--replay", default="artifacts/replay.csv")
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.api:
        res, name = bench_stream(a.api, a.expect, a.timeout), "streaming_benchmark.json"
    else:
        res, name = bench_inprocess(a.bundle, a.replay, a.n), "inprocess_benchmark.json"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / name).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
