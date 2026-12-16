"""Run logging: MLflow when installed, plus an always-on JSONL log that the
report generator reads (so results never depend on a tracking server)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


class Tracker:
    def __init__(self, out_dir: str = "results", use_mlflow: bool = True, experiment: str = "cats-v2"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.out_dir / "runs.jsonl"
        self.mlflow = None
        if use_mlflow:
            try:
                import mlflow
                mlflow.set_experiment(experiment)
                self.mlflow = mlflow
            except Exception as exc:  # mlflow missing or misconfigured
                print(f"[tracking] MLflow disabled ({exc}); logging to {self.jsonl} only")

    def log_run(self, name: str, params: dict, metrics: dict, artifacts: dict | None = None,
                tags: dict | None = None) -> None:
        rec = {"run": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "params": params,
               "metrics": metrics, "artifacts": {k: str(v) for k, v in (artifacts or {}).items()},
               "tags": tags or {}}
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        if self.mlflow is None:
            return
        with self.mlflow.start_run(run_name=name):
            self.mlflow.log_params({k: str(v)[:500] for k, v in _flat(params).items()})
            num = {k.replace("/", "."): float(v) for k, v in _flat(metrics).items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}
            self.mlflow.log_metrics(num)
            if tags:
                self.mlflow.set_tags(tags)
            for p in (artifacts or {}).values():
                if Path(p).exists():
                    self.mlflow.log_artifact(str(p))


def load_runs(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
