"""Write the first N raw rows of the test window to a CSV the producer replays.

    python -m cats.serving.export_replay --config configs/cats.yaml --rows 200000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..data import load_cats, make_synthetic
from ..experiments import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--out", default="artifacts/replay.csv")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = cfg["data"]
    data = make_synthetic(**d["synthetic"]) if d.get("synthetic") else load_cats(d["path"], d.get("metadata"))
    s, e = cfg["splits"]["test"]
    e = min(e, s + a.rows)
    df = pd.DataFrame(data.X[s:e], columns=data.channels)
    df.insert(0, "i", range(s, e))
    df.insert(1, "ts", data.timestamps[s:e].astype(str) if data.timestamps is not None else range(s, e))
    df["y"] = data.y[s:e]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows ({int(df.y.sum()):,} anomalous) to {a.out}")


if __name__ == "__main__":
    main()
