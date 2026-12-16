import numpy as np
import pytest

from cats.metrics import (best_f1_threshold, evaluate, event_metrics, events_from_labels, point_adjust,
                          point_metrics)


def test_events_from_labels():
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    assert events_from_labels(y) == [(1, 3), (5, 6), (7, 8)]
    assert events_from_labels(np.zeros(5)) == []


def test_point_metrics_hand_example():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0, 1, 1, 0, 0, 0])
    m = point_metrics(y, p)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 2)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["f1"] == pytest.approx(0.4)


def test_event_recall_and_delay():
    events = [(2, 6), (10, 14), (20, 22)]
    pred = np.zeros(25, bool)
    pred[4] = True            # event 1 caught 2 steps late
    pred[10] = True           # event 2 caught immediately
    m = event_metrics(pred, events)
    assert m["events_detected"] == 2
    assert m["event_recall"] == pytest.approx(2 / 3)
    assert m["delay_median_s"] == pytest.approx(1.0)


def test_point_adjust_inflates():
    y = np.zeros(100, int); y[10:60] = 1
    pred = np.zeros(100, bool); pred[59] = True
    ev = events_from_labels(y)
    assert point_metrics(y, pred)["f1"] < 0.05
    assert point_metrics(y, point_adjust(pred, ev))["f1"] == pytest.approx(1.0)


def test_evaluate_uses_scores_for_auc_and_flags_accuracy_trap():
    rng = np.random.default_rng(0)
    y = np.zeros(10_000, int); y[5000:5150] = 1
    s = rng.normal(0, 1, len(y)); s[y == 1] += 3
    m = evaluate(y, s, threshold=np.inf)      # never alarms
    assert m["f1"] == 0 and m["accuracy"] == pytest.approx(m["always_normal_accuracy"])
    assert m["pr_auc"] > 0.5 and m["roc_auc"] > 0.95   # ranking metrics come from the score


def test_best_f1_threshold_is_optimal_on_grid():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    s = rng.normal(0, 1, 5000) + 2.0 * y
    t = best_f1_threshold(y, s)
    f_best = point_metrics(y, s >= t)["f1"]
    for q in np.linspace(50, 99.9, 60):
        assert point_metrics(y, s >= np.percentile(s, q))["f1"] <= f_best + 1e-12
