"""Build the results tables (and PR-curve plot) from logged runs.

    python -m cats.report                       # writes results/RESULTS.md
    python -m cats.report --update-readme       # also refreshes the table in README.md
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .tracking import load_runs

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _f(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{nd}f}"


def latest_runs(runs: list[dict]) -> list[dict]:
    seen = {}
    for r in runs:
        seen[r["run"]] = r                   # later entries win
    return list(seen.values())


def _test_section(runs: list[dict], title: str, with_headline: bool = False, note: bool = False) -> list[str]:
    test_runs = [r for r in runs if "test" in r["metrics"]]
    if not test_runs:
        return []
    best = max(test_runs, key=lambda r: r["metrics"]["test"]["f1"])
    m0 = test_runs[0]["metrics"]["test"]
    tr = test_runs[0]["params"]["splits"]["test"]
    L = [f"### {title}", "",
         f"Rows {tr[0]:,}-{tr[1] - 1:,}; {m0['n_events']} anomaly events, {m0['anomaly_rate']:.2%} anomalous points. "
         "Thresholds fixed before the test window is scored. Latency = model only, one message, one CPU thread.", "",
         "| Run | Model | Window | F1 | PR-AUC | ROC-AUC | Event recall | Fc1 | PA-F1 † | Median delay (s) | Latency p50 (ms) | Root cause top-1 / top-3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in test_runs:
        m, md = r["metrics"]["test"], r["params"]["model"]
        lat = r["metrics"].get("latency", {})
        rc = r["metrics"].get("root_cause", {})
        rcs = f"{rc['rc_top1']:.2f} / {rc['rc_top3']:.2f}" if rc else "—"
        name = f"**{r['run']}**" if r is best else r["run"]
        L.append(f"| {name} | {md['model']} | {md['window']} | {_f(m['f1'])} | {_f(m['pr_auc'])} | {_f(m['roc_auc'])} | "
                 f"{_f(m['event_recall'])} | {_f(m['fc1'])} | {_f(m['pa_f1'])} | {_f(m['delay_median_s'], 0)} | "
                 f"{_f(lat.get('latency_p50_ms'), 2)} | {rcs} |")
    L += ["", "† point-adjusted F1 marks a whole event as detected after a single hit; it inflates scores and is "
          "shown only next to the plain F1. Root-cause random baseline: 0.06 / 0.18 (all events, detected or not)."]
    if with_headline:
        e0 = next((r for r in test_runs if r["run"].startswith("E0")), None)
        if e0 and best is not e0:
            f_base, f_best = e0["metrics"]["test"]["f1"], best["metrics"]["test"]["f1"]
            L += ["", f"**Headline:** the reproduced baseline scores F1 {f_base:.3f}; the best model here "
                  f"({best['run']}) scores F1 {f_best:.3f} ({f_best / f_base:.1f}x)."]
    return L


def build(results_dir: str = "results") -> str:
    rd = Path(results_dir)
    runs = latest_runs(load_runs(rd / "runs.jsonl"))
    base = json.loads((rd / "baseline_published.json").read_text()) if (rd / "baseline_published.json").exists() else None
    stream = json.loads((rd / "streaming_benchmark.json").read_text()) if (rd / "streaming_benchmark.json").exists() else None
    L = []

    # ---- table 1: reproduction on the original test window
    L += ["### 1. Reproduction on the original test window (rows 1,000,000-1,299,999)", "",
          "| Model | Threshold | F1 | Precision | Recall | PR-AUC | ROC-AUC | Event recall | Accuracy |",
          "|---|---|---|---|---|---|---|---|---|"]
    if base:
        r = base["reported"]
        L.append(f"| Published baseline (Model 2, RMSprop, 30 ep) | 95th pct | {_f(r['f1'])} | {_f(r['precision'])} | "
                 f"{_f(r['recall'])} | — (no scores published) | {_f(r['roc_auc_reported'])}* | — (order lost) | {_f(r['accuracy'])} |")
    for r in runs:
        th = r["params"]["threshold"]
        m = r["metrics"].get("tune")
        if not m or m.get("threshold_tuned_here"):
            continue
        L.append(f"| {r['run']} | {th['method']} {th.get('q', '')} on {th['on']} | {_f(m['f1'])} | {_f(m['precision'])} | "
                 f"{_f(m['recall'])} | {_f(m['pr_auc'])} | {_f(m['roc_auc'])} | {_f(m['event_recall'])} | {_f(m['accuracy'])} |")
    if base:
        L += ["", f"\\* computed from 0/1 predictions in the original project. A detector that never alarms scores "
              f"{base['always_normal_accuracy']:.1%} accuracy on this window."]

    # ---- table 2: held-out test (original project's data file)
    L += _test_section(runs, "2. Held-out test window, original project's data file", with_headline=True)

    # ---- table 2b: official CATS release with root-cause labels
    v2 = latest_runs(load_runs(rd / "v2data" / "runs.jsonl"))
    if v2:
        L += [""] + _test_section(v2, "2b. Held-out test window, official CATS release (200 events, root-cause labels)",
                                  with_headline=True, note=True)

    # ---- table 3: streaming
    if stream:
        L += ["", "### 3. Streaming (Kafka -> FastAPI scorer, Docker Compose)", "",
              "| Model | Messages | Throughput (msg/s) | End-to-end p50 / p95 / p99 (ms) | Model p50 / p95 (ms) |",
              "|---|---|---|---|---|",
              f"| {stream.get('model', '?')} | {stream.get('messages', 0):,} | {_f(stream.get('throughput_msg_s'), 0)} | "
              f"{_f(stream.get('e2e_p50_ms'), 1)} / {_f(stream.get('e2e_p95_ms'), 1)} / {_f(stream.get('e2e_p99_ms'), 1)} | "
              f"{_f(stream.get('model_p50_ms'), 2)} / {_f(stream.get('model_p95_ms'), 2)} |"]
    return "\n".join(L) + "\n"


def pr_curves(results_dir="results", scores_dir="artifacts/scores", out="results/pr_curves.png", data_y=None):
    """Optional: PR curves of every run on the test window (needs the labels)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    runs = [r for r in latest_runs(load_runs(Path(results_dir) / "runs.jsonl")) if "test" in r["metrics"]]
    if data_y is None or not runs:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in runs:
        p = Path(scores_dir) / f"{r['run']}__test.npy"
        if not p.exists():
            continue
        s = np.load(p)
        pr, rc, _ = precision_recall_curve(data_y, s)
        ax.plot(rc, pr, lw=1.2, label=f"{r['run']} (AP {r['metrics']['test']['pr_auc']:.2f})")
    ax.axhline(data_y.mean(), color="grey", ls=":", lw=1, label=f"random ({data_y.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall, held-out test window")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out, dpi=130)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--update-readme", action="store_true")
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args()
    md = build(a.results)
    (Path(a.results) / "RESULTS.md").write_text("# Results\n\n" + md)
    print(md)
    if a.update_readme:
        p = Path(a.readme)
        txt = p.read_text()
        if START in txt and END in txt:
            txt = txt.split(START)[0] + START + "\n" + md + END + txt.split(END)[1]
            p.write_text(txt)
            print(f"updated {p}")


if __name__ == "__main__":
    main()
