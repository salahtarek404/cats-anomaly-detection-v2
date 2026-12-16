"""Replay the test window into Kafka, one JSON message per row, in time order.

One partition and a constant key keep the order (the original project keyed
messages by label on two partitions, which reordered them).

    python -m cats.serving.producer --replay artifacts/replay.csv --rate 0 --limit 100000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="artifacts/replay.csv")
    ap.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    ap.add_argument("--topic", default=os.environ.get("IN_TOPIC", "cats.telemetry"))
    ap.add_argument("--rate", type=float, default=0, help="messages per second, 0 = as fast as possible")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start-delay", type=float, default=0)
    a = ap.parse_args()
    from confluent_kafka import Producer

    df = pd.read_csv(a.replay)
    if a.limit:
        df = df.head(a.limit)
    feats = [c for c in df.columns if c not in ("i", "ts", "y")]
    X, y, idx, ts = df[feats].to_numpy(), df["y"].to_numpy(), df["i"].to_numpy(), df["ts"].astype(str).to_numpy()
    time.sleep(a.start_delay)
    p = Producer({"bootstrap.servers": a.bootstrap, "linger.ms": 1, "acks": "1"})
    gap = 1.0 / a.rate if a.rate > 0 else 0.0
    t0 = time.perf_counter()
    for k in range(len(df)):
        msg = {"i": int(idx[k]), "ts": ts[k], "x": X[k].tolist(), "y": int(y[k]), "sent_ns": time.time_ns()}
        while True:
            try:
                p.produce(a.topic, json.dumps(msg).encode(), key=b"cats")
                break
            except BufferError:
                p.poll(0.05)
        p.poll(0)
        if gap:
            target = t0 + (k + 1) * gap
            d = target - time.perf_counter()
            if d > 0:
                time.sleep(d)
        if (k + 1) % 10_000 == 0:
            print(f"sent {k + 1:,} messages ({(k + 1) / (time.perf_counter() - t0):,.0f} msg/s)", flush=True)
    p.flush(30)
    print(f"done: {len(df):,} messages in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
