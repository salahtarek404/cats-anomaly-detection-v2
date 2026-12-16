"""Per-message streaming scorer, shared by the API, the benchmark and the tests.

It keeps the last ``window`` scaled rows in a buffer and scores the window that
ends at the newest row, which is the same causal score the offline evaluation
uses (``Detector.score``), so live and offline numbers agree.
"""
from __future__ import annotations

import os
import time

import joblib
import numpy as np


def load_bundle(path: str) -> dict:
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    except ImportError:
        pass
    bundle = joblib.load(path)
    bundle["detector"].to_cpu()
    return bundle


class StreamScorer:
    def __init__(self, bundle: dict, top_k: int = 3):
        self.det = bundle["detector"]
        self.scaler = bundle["scaler"]
        self.threshold = float(bundle["threshold"])
        self.channels = list(bundle["channels"])
        self.run = bundle.get("run", "model")
        self.window = int(self.det.window)
        self.top_k = top_k
        self.buf = np.zeros((self.window, len(self.channels)), np.float32)
        self.seen = 0

    def reset(self):
        self.buf[:] = 0
        self.seen = 0

    def update(self, x_raw) -> dict:
        t0 = time.perf_counter()
        x = self.scaler.transform(np.asarray(x_raw, np.float32).reshape(1, -1))[0]
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = x
        self.seen += 1
        if self.seen < self.window:
            return {"score": None, "threshold": self.threshold, "alert": False, "warming_up": True,
                    "top_channels": [], "model_ms": (time.perf_counter() - t0) * 1e3}
        s, ce = self.det.score_windows(self.buf[None])
        score = float(s[0])
        top = []
        if ce is not None:
            c = ce[0]
            share = c / max(float(c.sum()), 1e-12)
            top = [(self.channels[i], round(float(share[i]), 4)) for i in np.argsort(-share)[: self.top_k]]
        return {"score": score, "threshold": self.threshold, "alert": score >= self.threshold,
                "warming_up": False, "top_channels": top, "model_ms": (time.perf_counter() - t0) * 1e3}
