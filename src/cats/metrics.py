"""Evaluation metrics for time-series anomaly detection.

Reported together, because each one alone can mislead:

* point-wise precision / recall / F1 at the chosen threshold
* PR-AUC (average precision) and ROC-AUC computed from the continuous score,
  not from binary predictions
* event-level recall: share of anomaly events with at least one alarm inside
* detection delay: seconds (rows, at 1 Hz) from event start to first alarm
* composite F1 (Fc1, Garg et al. 2021): point precision x event recall
* point-adjusted F1, shown only *next to* the plain F1, because marking a whole
  event as detected after one hit inflates scores a lot
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def events_from_labels(y: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of y == 1 as (start, end_exclusive)."""
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = int(np.sum(y & pred)); fp = int(np.sum(~y & pred)); fn = int(np.sum(y & ~pred))
    p, r, f = _prf(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f, "accuracy": float(np.mean(y == pred)),
            "tp": tp, "fp": fp, "fn": fn, "alarm_rate": float(pred.mean())}


def event_metrics(pred: np.ndarray, events: list[tuple[int, int]]) -> dict:
    pred = np.asarray(pred).astype(bool)
    delays, detected = [], []
    for s, e in events:
        hits = np.flatnonzero(pred[s:e])
        detected.append(len(hits) > 0)
        if len(hits):
            delays.append(int(hits[0]))
    n = len(events)
    return {
        "n_events": n,
        "events_detected": int(sum(detected)),
        "event_recall": (sum(detected) / n) if n else 0.0,
        "delay_median_s": float(np.median(delays)) if delays else float("nan"),
        "delay_mean_s": float(np.mean(delays)) if delays else float("nan"),
        "detected_mask": detected,
    }


def point_adjust(pred: np.ndarray, events: list[tuple[int, int]]) -> np.ndarray:
    pa = np.asarray(pred).astype(bool).copy()
    for s, e in events:
        if pa[s:e].any():
            pa[s:e] = True
    return pa


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float,
             events: list[tuple[int, int]] | None = None) -> dict:
    y = np.asarray(y).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    events = events if events is not None else events_from_labels(y)
    pred = scores >= threshold
    out = {"threshold": float(threshold), "n_points": int(len(y)), "anomaly_rate": float(y.mean())}
    out.update(point_metrics(y, pred))
    has_both = 0 < y.sum() < len(y)
    out["pr_auc"] = float(average_precision_score(y, scores)) if has_both else float("nan")
    out["roc_auc"] = float(roc_auc_score(y, scores)) if has_both else float("nan")
    ev = event_metrics(pred, events)
    out.update({k: v for k, v in ev.items() if k != "detected_mask"})
    p, r_ev = out["precision"], out["event_recall"]
    out["fc1"] = 2 * p * r_ev / (p + r_ev) if p + r_ev else 0.0
    out["pa_f1"] = point_metrics(y, point_adjust(pred, events))["f1"]
    out["always_normal_accuracy"] = float(1 - y.mean())
    return out


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises point-wise F1 on the precision-recall curve.
    Use on validation data only."""
    prec, rec, thr = precision_recall_curve(np.asarray(y).astype(np.int8), np.asarray(scores, dtype=np.float64))
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)[:-1]
    return float(thr[int(np.argmax(f1))])


def percentile_threshold(scores: np.ndarray, q: float) -> float:
    return float(np.percentile(np.asarray(scores, dtype=np.float64), q))
