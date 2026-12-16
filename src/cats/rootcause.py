"""Root-cause channel ranking from per-channel reconstruction error.

For each anomaly event the 17 channels are ranked by their share of the total
reconstruction error inside the event. The ranking is checked against the
CATS metadata root-cause label (top-1 / top-3 accuracy, mean rank). A random
ranking scores 1/17 = 5.9 % top-1 and 3/17 = 17.6 % top-3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_event(channel_err: np.ndarray, channels: list[str]) -> list[tuple[str, float]]:
    tot = channel_err.sum(axis=0)
    share = tot / max(tot.sum(), 1e-12)
    order = np.argsort(-share)
    return [(channels[i], float(share[i])) for i in order]


def evaluate_root_cause(detector, X_seg: np.ndarray, events: pd.DataFrame, channels: list[str],
                        history: np.ndarray | None = None, detected_mask=None) -> dict:
    """``X_seg`` is the scaled evaluation segment, ``events`` are rows relative to
    it with a ``root_cause`` column, ``history`` is up to window-1 rows before
    the segment (for causal windows at its start)."""
    if not getattr(detector, "supports_channels", False) or events.empty or events.root_cause.isna().all():
        return {}
    ctx = history if history is not None else np.zeros((0, X_seg.shape[1]), np.float32)
    full = np.concatenate([ctx, X_seg])
    off = len(ctx)
    rows = []
    for k, ev in events.reset_index(drop=True).iterrows():
        if not isinstance(ev.root_cause, str) or ev.root_cause not in channels:
            continue
        s, e = int(ev.start) + off, int(ev.end) + off
        lo = max(0, s - detector.window + 1)
        _, ce = detector.score(full[lo:e], return_channels=True)
        ranking = rank_event(ce[s - lo:], channels)
        names = [c for c, _ in ranking]
        rows.append({"event": k, "root_cause": ev.root_cause, "rank": names.index(ev.root_cause) + 1,
                     "top3": names[:3], "detected": bool(detected_mask[k]) if detected_mask is not None else None})
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out = {"rc_events": len(df), "rc_top1": float((df["rank"] == 1).mean()),
           "rc_top3": float((df["rank"] <= 3).mean()), "rc_mean_rank": float(df["rank"].mean()),
           "rc_random_top1": 1 / len(channels), "rc_random_top3": 3 / len(channels)}
    if detected_mask is not None and df.detected.any():
        d = df[df.detected]
        out.update(rc_top1_detected=float((d["rank"] == 1).mean()), rc_top3_detected=float((d["rank"] <= 3).mean()))
    out["_table"] = df
    return out
