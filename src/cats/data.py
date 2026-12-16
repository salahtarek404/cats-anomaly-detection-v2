"""Loading, time-ordered splitting, scaling and a CATS-like synthetic generator.

The CATS dataset (Controlled Anomalies Time Series, Solenix) has 5,000,000 rows
sampled at 1 Hz, 17 channels, a binary label ``y`` and a metadata table that
lists every injected anomaly with its start, end and root-cause channel. The
first 1,000,000 rows are anomaly-free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CATS_CHANNELS = [
    "aimp", "amud", "arnd", "asin1", "asin2", "adbr", "adfl",
    "bed1", "bed2", "bfo1", "bfo2", "bso1", "bso2", "bso3",
    "ced1", "cfo1", "cso1",
]


@dataclass
class CatsData:
    X: np.ndarray                      # (n, C) float32, raw (unscaled)
    y: np.ndarray                      # (n,) int8
    channels: list[str]
    timestamps: pd.Index | None = None
    # one row per anomaly: start (row index, inclusive), end (exclusive), root_cause
    anomalies: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["start", "end", "root_cause"]))

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Scaler":
        mean = X.mean(axis=0, dtype=np.float64)
        std = X.std(axis=0, dtype=np.float64)
        std[std < 1e-8] = 1.0
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)


# --------------------------------------------------------------------- loading
def _find_col(cols, *keys):
    for c in cols:
        lc = str(c).lower()
        if all(k in lc for k in keys):
            return c
    return None


def load_cats(path: str | Path, metadata_path: str | Path | None = None) -> CatsData:
    """Load CATS from parquet or csv. Works with the Kaggle/Zenodo ``data.csv`` and
    with the ``data.parquet`` used by the original project."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    ts_col = _find_col(df.columns, "timestamp")
    if ts_col is not None:
        df = df.set_index(pd.to_datetime(df[ts_col])).drop(columns=[ts_col])
    elif not isinstance(df.index, pd.DatetimeIndex) and df.index.dtype == object:
        try:
            df.index = pd.to_datetime(df.index)
        except (ValueError, TypeError):
            pass
    if "y" not in df.columns:
        raise ValueError("expected a label column named 'y'")
    channels = [c for c in CATS_CHANNELS if c in df.columns]
    if len(channels) != len(CATS_CHANNELS):
        channels = [c for c in df.columns if c not in ("y", "category") and pd.api.types.is_numeric_dtype(df[c])]
    X = df[channels].to_numpy(np.float32)
    y = (df["y"].to_numpy() > 0).astype(np.int8)
    ts = df.index if isinstance(df.index, pd.DatetimeIndex) else None
    anomalies = events_frame(y)
    if metadata_path:
        anomalies = load_metadata(metadata_path, ts, y)
    return CatsData(X=X, y=y, channels=channels, timestamps=ts, anomalies=anomalies)


    return CatsData(X=X, y=y, channels=channels, timestamps=ts, anomalies=anomalies)


def _align(meta_start, meta_end, timestamps, y, shift):
    st = timestamps.searchsorted(meta_start + shift, side="left")
    en = timestamps.searchsorted(meta_end + shift, side="right")
    ok = en > st
    if not ok.any():
        return st, en, 0.0
    hit = np.mean([y[s:e].mean() > 0.5 for s, e in zip(st[ok], en[ok])])
    return st, en, float(hit) * float(ok.mean())


def _fft_align(ms, me, y):
    """Find any constant row offset between the metadata intervals and y (1 Hz data)
    by cross-correlating the two indicator series."""
    n = len(y)
    t0 = ms.min()
    a = ((ms - t0).dt.total_seconds().to_numpy()).astype(np.int64)
    b = ((me - t0).dt.total_seconds().to_numpy()).astype(np.int64) + 1
    m = int(b.max()) + 1
    ind = np.zeros(m)
    for u, v in zip(a, b):
        ind[u:v] = 1.0
    size = 1 << int(n + m - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(y.astype(np.float64), size) * np.conj(np.fft.rfft(ind, size)), size)
    ks = np.arange(-(m - 1), n)
    k = int(ks[np.argmax(cc[ks % size])])
    st, en = a + k, b + k
    ok = (en > 0) & (st < n)
    if not ok.any():
        return None
    hit = np.mean([y[max(u, 0):min(v, n)].mean() > 0.5 for u, v in zip(st[ok], en[ok])])
    return st, en, float(hit) * float(ok.mean())


def load_metadata(path, timestamps: pd.Index | None, y: np.ndarray) -> pd.DataFrame:
    """Map the CATS metadata table (start/end time, root cause) onto row indices.

    Prints how well the table lines up with the labels. If the dates are off by
    whole years (the metadata and the data file can come from different CATS
    versions) the best matching shift is used; if nothing lines up the labels'
    own events are returned and root-cause results are skipped.
    """
    n = len(y)
    meta = pd.read_csv(path)
    s_col, e_col = _find_col(meta.columns, "start"), _find_col(meta.columns, "end")
    r_col = _find_col(meta.columns, "root")
    if s_col is None or e_col is None:
        raise ValueError(f"metadata needs start/end columns, got {list(meta.columns)}")
    if timestamps is None:
        st, en = meta[s_col].astype(int).to_numpy(), meta[e_col].astype(int).to_numpy() + 1
    else:
        ms, me = pd.to_datetime(meta[s_col]), pd.to_datetime(meta[e_col])
        best = None
        for days in (0, -365, 365, -730, 730, -366, 366):
            r = _align(ms, me, timestamps, y, pd.Timedelta(days=days))
            if best is None or r[2] > best[1][2]:
                best = (days, r)
        days, (st, en, score) = best
        print(f"metadata: data spans {timestamps[0]} .. {timestamps[-1]}; "
              f"metadata spans {ms.min()} .. {me.max()}; best whole-day shift {days} d, alignment {score:.0%}")
        if score < 0.8:
            r = _fft_align(ms, me, y)
            if r is not None and r[2] > score:
                st, en, score = r
                print(f"metadata: FFT lag search found a constant offset, alignment {score:.0%}")
        if score < 0.8:
            print("WARNING: metadata does not line up with the labels (different CATS version?). "
                  "Using events found in y; root-cause results are skipped.")
            return events_frame(y)
    out = pd.DataFrame({"start": np.clip(st, 0, n), "end": np.clip(en, 0, n)})
    out["root_cause"] = meta[r_col].astype(str).str.strip().to_numpy() if r_col else None
    out = out[out.end > out.start].sort_values("start").reset_index(drop=True)
    print(f"metadata: {len(out)} anomaly records matched to rows")
    return out


def events_frame(y: np.ndarray) -> pd.DataFrame:
    from .metrics import events_from_labels
    ev = events_from_labels(y)
    return pd.DataFrame({"start": [s for s, _ in ev], "end": [e for _, e in ev], "root_cause": None})


def segment_anomalies(data: CatsData, start: int, end: int) -> pd.DataFrame:
    """Anomalies overlapping [start, end), re-indexed relative to ``start``."""
    a = data.anomalies
    a = a[(a.end > start) & (a.start < end)].copy()
    a["start"] = a.start.clip(lower=start) - start
    a["end"] = a.end.clip(upper=end) - start
    return a.reset_index(drop=True)


# ------------------------------------------------------------------- synthetic
def make_synthetic(n: int = 300_000, nominal_rows: int = 180_000, n_anomalies: int = 40,
                   seed: int = 0) -> CatsData:
    """A small CATS-shaped dataset for tests and smoke runs (NOT for reported results).

    Command channels (a*) drive telemetry channels (b*) through simple lagged
    linear dynamics; environment channels (c*) are slow random walks. Anomalies
    are injected after ``nominal_rows`` on one root-cause channel and propagate
    to the telemetry channels that depend on it, as in CATS.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    X = np.zeros((n, 17))
    ch = CATS_CHANNELS
    idx = {c: i for i, c in enumerate(ch)}

    def steps(scale, p):
        jumps = rng.random(n) < p
        return np.cumsum(np.where(jumps, rng.normal(0, scale, n), 0.0))

    X[:, idx["aimp"]] = (rng.random(n) < 0.0005).astype(float) * 3
    X[:, idx["amud"]] = np.sign(np.sin(2 * np.pi * t / 3_600))
    X[:, idx["arnd"]] = steps(0.3, 0.002)
    X[:, idx["asin1"]] = np.sin(2 * np.pi * t / 1_800)
    X[:, idx["asin2"]] = np.sin(2 * np.pi * t / 7_200 + 1)
    X[:, idx["adbr"]] = np.clip(steps(0.5, 0.001), -3, 3)
    X[:, idx["adfl"]] = np.sin(2 * np.pi * t / 600) * 0.5
    for c in ("ced1", "cfo1", "cso1"):
        X[:, idx[c]] = np.cumsum(rng.normal(0, 0.01, n))

    meta = []
    starts = np.sort(rng.choice(np.arange(nominal_rows + 1_000, n - 2_000, 500), n_anomalies, replace=False))
    kinds = ["spike", "level", "drift", "noise", "freq"]
    for s in starts:
        dur = int(rng.integers(30, 600))
        root = ch[int(rng.integers(0, 7))] if rng.random() < 0.8 else ch[int(rng.integers(14, 17))]
        kind = kinds[int(rng.integers(0, len(kinds)))]
        j, e = idx[root], s + dur
        if kind == "spike":
            X[s:e, j] += rng.choice([-1, 1]) * 4.0
        elif kind == "level":
            X[s:e, j] += rng.choice([-1, 1]) * 2.0
        elif kind == "drift":
            X[s:e, j] += np.linspace(0, 3, dur)
        elif kind == "noise":
            X[s:e, j] += rng.normal(0, 1.5, dur)
        else:
            X[s:e, j] = np.sin(2 * np.pi * t[s:e] / 60)
        meta.append((s, e, root, kind))

    # telemetry = lagged mixtures of commands + environment (so anomalies propagate)
    def lag(x, k):
        return np.concatenate([np.full(k, x[0]), x[:-k]])
    mix = {
        "bed1": ("asin1", "ced1"), "bed2": ("asin2", "ced1"), "bfo1": ("amud", "cfo1"),
        "bfo2": ("adbr", "cfo1"), "bso1": ("arnd", "cso1"), "bso2": ("adfl", "cso1"),
        "bso3": ("aimp", "arnd"),
    }
    for k, (a, b) in enumerate(mix.items()):
        name, (c1, c2) = a, b
        X[:, idx[name]] = 0.8 * lag(X[:, idx[c1]], 3 + k) + 0.5 * X[:, idx[c2]] + rng.normal(0, 0.05, n)
    X += rng.normal(0, 0.02, X.shape)

    y = np.zeros(n, dtype=np.int8)
    for s, e, *_ in meta:
        y[s:e] = 1
    anomalies = pd.DataFrame(meta, columns=["start", "end", "root_cause", "kind"])
    ts = pd.date_range("2022-01-12", periods=n, freq="s")
    return CatsData(X=X.astype(np.float32), y=y, channels=list(ch), timestamps=ts, anomalies=anomalies)
