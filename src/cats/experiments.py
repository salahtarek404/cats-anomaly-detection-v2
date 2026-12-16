"""Run the registered experiments in order and log every run.

    python -m cats.experiments --config configs/cats.yaml            # everything
    python -m cats.experiments --config configs/cats.yaml --only E0 E1
    python -m cats.experiments --config configs/synthetic.yaml       # smoke test, no download

Protocol (never tune on test):
  * the scaler is fit on the training rows only (except the reproduction run,
    which copies the original project's full-data fit);
  * models train on nominal rows and early-stop on the nominal rows after them;
  * thresholds come either from a percentile of a nominal window (the original
    method) or from the best-F1 point of the precision-recall curve on the
    labelled ``tune`` window;
  * the ``test`` window is scored once per run with that fixed threshold.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import Scaler, load_cats, make_synthetic, segment_anomalies
from .metrics import best_f1_threshold, evaluate, percentile_threshold
from .models import build_detector
from .rootcause import evaluate_root_cause
from .tracking import Tracker


@contextlib.contextmanager
def single_thread():
    """Measure per-message latency the way the streaming service runs: 1 CPU thread."""
    try:
        import torch
        prev = torch.get_num_threads()
        torch.set_num_threads(1)
    except ImportError:
        torch, prev = None, None
    try:
        yield
    finally:
        if torch is not None:
            torch.set_num_threads(prev)


def _fix_yaml_on(o):
    """YAML 1.1 reads a bare ``on`` key as the boolean True; put the string back."""
    if isinstance(o, dict):
        return {("on" if k is True else k): _fix_yaml_on(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_fix_yaml_on(v) for v in o]
    return o


def load_config(path: str) -> dict:
    with open(path) as f:
        return _fix_yaml_on(yaml.safe_load(f))


def _rng(r):
    return int(r[0]), int(r[1])


def run(cfg: dict, only: list[str] | None = None, test_rows: int | None = None) -> list[dict]:
    dcfg, splits, ecfg, tcfg = cfg["data"], cfg["splits"], cfg.get("eval", {}), cfg.get("tracking", {})
    if dcfg.get("synthetic"):
        data = make_synthetic(**dcfg["synthetic"])
    else:
        data = load_cats(dcfg["path"], dcfg.get("metadata"))
    print(f"data: {len(data):,} rows x {len(data.channels)} channels, "
          f"{int(data.y.sum()):,} anomalous rows, {len(data.anomalies)} anomaly records")
    splits = {k: _rng(v) for k, v in splits.items()}
    if test_rows:
        s, e = splits["test"]
        splits["test"] = (s, min(e, s + test_rows))
    for k, (s, e) in splits.items():
        print(f"  split {k:13s} rows {s:>9,}-{e:>9,}  anomalous rows: {int(data.y[s:e].sum()):,}")
    assert splits["train"][1] <= splits["tune"][0] <= splits["tune"][1] <= splits["test"][0], \
        "splits must be time-ordered: train < tune < test"

    tracker = Tracker(tcfg.get("out_dir", "results"), tcfg.get("mlflow", True), tcfg.get("experiment", "cats-v2"))
    model_dir = Path(tcfg.get("save_models", "artifacts/models")); model_dir.mkdir(parents=True, exist_ok=True)
    score_dir = Path(tcfg.get("save_scores", "artifacts/scores")); score_dir.mkdir(parents=True, exist_ok=True)
    stride = int(ecfg.get("score_stride", 1))

    scaled: dict[tuple, tuple[Scaler, np.ndarray]] = {}
    fitted: dict[str, tuple] = {}
    results = []
    for exp in cfg["experiments"]:
        name = exp["name"]
        if only and not any(name == o or name.split("_")[0].startswith(o) for o in only):
            continue
        print(f"\n=== {name} ({exp.get('step', '')}) ===")
        t_start = time.time()
        if exp.get("reuse"):   # a reused model keeps its own training rows and scaler
            src = next(e for e in cfg["experiments"] if e["name"] == exp["reuse"])
            exp = {**{k: src[k] for k in ("train", "early_stop", "scaler") if k in src}, **exp}
        train = _rng(exp.get("train", splits["train"]))
        early = _rng(exp.get("early_stop", splits["early_stop"]))
        sc_key = ("full",) if exp.get("scaler") == "full" else ("train", *train)
        if sc_key not in scaled:
            sc = Scaler.fit(data.X if sc_key[0] == "full" else data.X[train[0]:train[1]])
            scaled[sc_key] = (sc, sc.transform(data.X))
        scaler, X = scaled[sc_key]

        reuse = exp.get("reuse")
        if reuse and reuse in fitted:
            det, train_secs = copy.copy(fitted[reuse][0]), 0.0
            print(f"  reusing fitted model from {reuse}")
        else:
            if reuse:
                print(f"  {reuse} not fitted in this session; training it now")
                exp_src = next(e for e in cfg["experiments"] if e["name"] == reuse)
                params = dict(exp_src.get("params", {}))
                model_name = exp_src["model"]
            else:
                params, model_name = dict(exp.get("params", {})), exp["model"]
            try:
                det = build_detector(model_name, **params)
            except ImportError as exc:
                print(f"  skipped: {exc}")
                continue
            t0 = time.time()
            det.fit(X[train[0]:train[1]], X[early[0]:early[1]])
            train_secs = time.time() - t0
            fitted[reuse or name] = (det,)
        for k, v in (exp.get("score_override") or {}).items():
            setattr(det, k, v)

        th = exp.get("threshold", {"method": "best_f1", "on": "tune"})
        s0, e0 = splits[th["on"]]
        s_th = det.score_segment(X, s0, e0, stride=stride)
        if th["method"] == "percentile":
            thr = percentile_threshold(s_th, th["q"])
        elif th["method"] == "best_f1":
            thr = best_f1_threshold(data.y[s0:e0], s_th)
        else:
            raise ValueError(th["method"])
        print(f"  threshold ({th['method']} on {th['on']}): {thr:.6g}")

        metrics, artifacts = {}, {}
        for seg in exp.get("eval_on", ["tune", "test"]):
            s, e = splits[seg]
            sc_seg = s_th if (s, e) == (s0, e0) else det.score_segment(X, s, e, stride=stride)
            m = evaluate(data.y[s:e], sc_seg, thr)
            m["threshold_tuned_here"] = bool(th["on"] == seg and th["method"] == "best_f1")
            metrics[seg] = m
            print(f"  {seg:5s} F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"PR-AUC={m['pr_auc']:.3f} event-recall={m['event_recall']:.3f} "
                  f"({m['events_detected']}/{m['n_events']}) PA-F1={m['pa_f1']:.3f} "
                  f"delay={m['delay_median_s']:.0f}s acc={m['accuracy']:.3f}")
            p = score_dir / f"{name}__{seg}.npy"
            np.save(p, sc_seg.astype(np.float32))
            artifacts[f"scores_{seg}"] = p
            if seg == "test" and ecfg.get("root_cause", True) and det.supports_channels:
                anom = segment_anomalies(data, s, e)
                pred = sc_seg >= thr
                detected = [bool(pred[a:b].any()) for a, b in zip(anom.start, anom.end)]
                hist = X[max(0, s - det.window + 1):s]
                rc = evaluate_root_cause(det, X[s:e], anom, data.channels, history=hist, detected_mask=detected)
                if rc:
                    tab = rc.pop("_table")
                    p = score_dir / f"{name}__rootcause.csv"
                    tab.to_csv(p, index=False)
                    artifacts["root_cause_table"] = p
                    metrics["root_cause"] = rc
                    print(f"  root cause: top-1 {rc['rc_top1']:.2f}, top-3 {rc['rc_top3']:.2f} "
                          f"over {rc['rc_events']} events (random: {rc['rc_random_top1']:.2f}/{rc['rc_random_top3']:.2f})")

        det.to_cpu()
        ts, te = splits["test"]
        with single_thread():
            metrics["latency"] = det.latency_benchmark(X[ts:te], n=int(ecfg.get("latency_samples", 300)))
        print(f"  model latency (1 thread, 1 message): p50 {metrics['latency']['latency_p50_ms']:.3f} ms, "
              f"p95 {metrics['latency']['latency_p95_ms']:.3f} ms")
        metrics["train_seconds"] = train_secs
        if getattr(det, "history", None):
            p = score_dir / f"{name}__history.csv"
            pd.DataFrame(det.history).to_csv(p, index=False)
            artifacts["history"] = p

        bundle = {"detector": det, "scaler": scaler, "threshold": thr, "channels": data.channels,
                  "run": name, "experiment": exp}
        import joblib
        p = model_dir / f"{name}.joblib"
        joblib.dump(bundle, p)
        artifacts["model"] = p
        params = {"model": det.describe(), "train_rows": list(train), "early_stop_rows": list(early),
                  "scaler": sc_key[0], "threshold": th, "step": exp.get("step", ""), "reuse": reuse,
                  "score_override": exp.get("score_override"), "splits": {k: list(v) for k, v in splits.items()}}
        tracker.log_run(name, params, metrics, artifacts, tags={"step": exp.get("step", "")})
        results.append({"run": name, "params": params, "metrics": metrics})
        print(f"  done in {time.time() - t_start:.0f}s")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", help="experiment names or prefixes, e.g. E0 E2a")
    ap.add_argument("--test-rows", type=int, help="truncate the test window (quick CPU runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = run(cfg, args.only, args.test_rows)
    print(json.dumps([{"run": r["run"], "test_f1": r["metrics"].get("test", {}).get("f1")} for r in res], indent=1))


if __name__ == "__main__":
    main()
