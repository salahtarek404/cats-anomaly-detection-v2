PY ?= python
CONFIG ?= configs/cats.yaml
MODEL ?= E4c_lstm_ae_w128_last16

.PHONY: install test smoke audit experiments report replay stream bench clean

install:            ## training env
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e . --no-deps
test:               ## unit tests (torch tests are skipped without torch)
	$(PY) -m pytest -q
smoke:              ## whole pipeline on synthetic data, ~2 min on CPU
	$(PY) -m cats.experiments --config configs/synthetic.yaml
audit:              ## re-check the original project's published numbers (needs ../CATS-online-anomaly-detection)
	$(PY) scripts/audit_baseline.py --orig ../CATS-online-anomaly-detection
experiments:        ## all registered runs, logged to MLflow + results/runs.jsonl
	$(PY) -m cats.experiments --config $(CONFIG)
report:             ## results tables -> results/RESULTS.md and README.md
	$(PY) -m cats.report --update-readme
replay:             ## test-window rows for the Kafka producer
	$(PY) -m cats.serving.export_replay --config $(CONFIG) --rows 200000
stream:             ## Kafka + scorer + producer + dashboard
	MODEL=$(MODEL) docker compose up --build
bench:              ## after `make stream` finished replaying
	$(PY) -m cats.serving.bench --api http://localhost:8000 --expect 100000 && $(PY) -m cats.report --update-readme
mlflow-ui:
	mlflow ui --backend-store-uri ./mlruns
clean:
	rm -rf artifacts/synthetic results/synthetic .pytest_cache
