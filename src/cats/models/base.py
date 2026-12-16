"""Common detector interface with causal (streaming-compatible) scoring.

Every detector scores time t from the window that *ends* at t, i.e. rows
[t-W+1, t]. That is exactly what the streaming service can compute when the
message for time t arrives, so offline numbers and live numbers match.
"""
from __future__ import annotations

import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Detector:
    name = "detector"
    window: int = 1
    supports_channels = True       # can return per-channel reconstruction errors

    def __init__(self, window: int = 1, score_reduce: str = "mean", last_k: int = 1,
                 batch_size_infer: int = 4096):
        self.window = int(window)
        self.score_reduce = score_reduce    # "mean" over the window, or "last" k steps
        self.last_k = int(last_k)
        self.batch_size_infer = batch_size_infer

    # ---- to implement ------------------------------------------------------
    def fit(self, X_train: np.ndarray, X_val: np.ndarray | None = None) -> "Detector":
        raise NotImplementedError

    def window_errors(self, W: np.ndarray) -> np.ndarray:
        """(B, window, C) -> per-step per-channel squared error (B, window, C)."""
        raise NotImplementedError

    def window_scores_direct(self, W: np.ndarray) -> np.ndarray:
        """Only for detectors without reconstructions (e.g. Isolation Forest)."""
        raise NotImplementedError

    # ---- shared ------------------------------------------------------------
    def _reduce(self, err: np.ndarray) -> np.ndarray:
        """(B, window, C) -> (B, C)"""
        if self.score_reduce == "last":
            return err[:, -self.last_k:, :].mean(axis=1)
        return err.mean(axis=1)

    def score_windows(self, W: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Score a batch of windows. Returns (scores (B,), channel_err (B, C) or None)."""
        if not self.supports_channels:
            return self.window_scores_direct(W), None
        ce = self._reduce(self.window_errors(W))
        return ce.mean(axis=1), ce

    def _iter_windows(self, X: np.ndarray, stride: int):
        n, C = X.shape
        if n < self.window:
            raise ValueError(f"need at least {self.window} rows, got {n}")
        view = sliding_window_view(X, (self.window, C))[:, 0]          # (n-W+1, W, C)
        ends = np.arange(self.window - 1, n, stride)
        for i in range(0, len(ends), self.batch_size_infer):
            e = ends[i:i + self.batch_size_infer]
            yield e, np.ascontiguousarray(view[e - self.window + 1])

    def score(self, X: np.ndarray, stride: int = 1, return_channels: bool = False):
        """Causal score for every row of X. Rows before the first full window get
        the first window's score. With stride > 1 a score is held until the next
        scored row (still causal)."""
        n, C = X.shape
        ends_all, s_all, c_all = [], [], []
        for ends, Wb in self._iter_windows(X, stride):
            s, c = self.score_windows(Wb)
            ends_all.append(ends); s_all.append(s)
            if return_channels and c is not None:
                c_all.append(c)
        ends = np.concatenate(ends_all); s = np.concatenate(s_all)
        # forward-fill to every row
        pos = np.searchsorted(ends, np.arange(n), side="right") - 1
        pos[pos < 0] = 0
        scores = s[pos].astype(np.float64)
        if return_channels:
            chan = np.concatenate(c_all)[pos] if c_all else None
            return scores, chan
        return scores

    def score_segment(self, X: np.ndarray, start: int, end: int, stride: int = 1,
                      return_channels: bool = False):
        """Score rows [start, end) using up to window-1 rows of history before start."""
        lo = max(0, start - self.window + 1)
        out = self.score(X[lo:end], stride=stride, return_channels=return_channels)
        cut = start - lo
        if return_channels:
            s, c = out
            return s[cut:], (c[cut:] if c is not None else None)
        return out[cut:]

    def latency_benchmark(self, X: np.ndarray, n: int = 300) -> dict:
        """Model-only latency for scoring ONE new message (one window, batch of 1)."""
        rng = np.random.default_rng(0)
        ends = rng.integers(self.window - 1, len(X), n)
        times = []
        for e in ends:
            w = X[e - self.window + 1:e + 1][None]
            t0 = time.perf_counter()
            self.score_windows(w)
            times.append((time.perf_counter() - t0) * 1e3)
        t = np.array(times[10:]) if n > 20 else np.array(times)
        return {"latency_p50_ms": float(np.percentile(t, 50)), "latency_p95_ms": float(np.percentile(t, 95))}

    def to_cpu(self) -> "Detector":
        return self

    def describe(self) -> dict:
        return {"model": self.name, "window": self.window, "score_reduce": self.score_reduce,
                "last_k": self.last_k}
