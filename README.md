# CATS anomaly detection v2

Reproducible, honestly evaluated anomaly detection on the
[Controlled Anomalies Time Series (CATS)](https://doi.org/10.5281/zenodo.8338435) dataset, with a
real-time scorer over Kafka.

**Credits:** v2 treats my earlier project
[CATS-online-anomaly-detection](https://github.com/salahtarek404/CATS-online-anomaly-detection)
as a published baseline (best F1 0.172) and rebuilds the evaluation and models from scratch.
Dataset: Patrick Fleith (2023), *Controlled Anomalies Time Series (CATS) Dataset*, Solenix Engineering GmbH, CC BY 4.0.

## Why v2

The original project reported up to 95.5 % accuracy. On its test window a detector that **never raises
an alarm scores 98.5 %**, because only 1.47 % of the points are anomalous. Accuracy says nothing here,
so v2 reports F1, PR-AUC, event recall and detection delay instead. The full audit of the original
outputs is in [`results/baseline_audit.md`](results/baseline_audit.md); in short:

| Issue in v1 | What v2 does |
|---|---|
| Accuracy as headline metric | Point-wise F1 + PR-AUC, event-level recall, detection delay, Fc1 |
| ROC-AUC computed from 0/1 predictions | ROC-AUC and PR-AUC from the continuous anomaly score |
| Label used as Kafka key on 2 partitions, so rows reached the model out of time order | One partition, constant key; order checked in tests |
| Scaler fit on all 5M rows (test included) | Scaler fit on training rows only |
| `tanh` output on standardised inputs | Linear output tested (E1b) |
| Threshold = 95th percentile of normal errors | Threshold chosen on a labelled validation window from the PR curve |
| Single time points | Sliding windows (64–256 steps), LSTM and 1D-CNN autoencoders |
| — | Root-cause channel ranking checked against the CATS labels |

## Results

<!-- RESULTS:START -->
### 1. Reproduction on the original test window (rows 1,000,000-1,299,999)

| Model | Threshold | F1 | Precision | Recall | PR-AUC | ROC-AUC | Event recall | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Published baseline (Model 2, RMSprop, 30 ep) | 95th pct | 0.172 | 0.118 | 0.318 | — (no scores published) | 0.641* | — (order lost) | 0.955 |

\* computed from 0/1 predictions in the original project. A detector that never alarms scores 98.5% accuracy on this window.

_v2 rows are added here by `make experiments && make report` (or the Colab notebook)._
<!-- RESULTS:END -->

Every run is logged to MLflow (`make mlflow-ui`) and to `results/runs.jsonl`; the tables above are
generated from that log, never typed by hand.

## Findings

All numbers are held-out test results (rows 1.3M-5M); the tables above are generated from `results/runs.jsonl`
and `results/v2data/runs.jsonl`. One run and one seed per model, so small gaps are within noise.

1. **The original baseline reproduces.** Model 2 / RMSprop / 30 epochs / 95th percentile scores F1 0.191 on the
   original test window (published: 0.172). On the held-out test it scores F1 0.167. It raises an alarm on about 14 %
   of all points (precision 0.11-0.14), which is why its event recall is 0.99-1.00 while its F1 is low.
2. **The `tanh` output layer was the main problem.** Replacing it with a linear output more than doubles F1 on both
   data versions (0.167 to 0.353 and 0.213 to 0.439) and roughly triples PR-AUC on the original data file.
3. **Tuning the threshold on the precision-recall curve alone changed nothing** for the original model
   (F1 0.167 to 0.168); the model's scores were the limit, not the cut-off.
4. **A simple PCA is a strong baseline.** Per-point PCA reconstruction error needs 0.25 ms per message and no GPU.
   On the original data file it is the best model (F1 0.470, PR-AUC 0.432). On the official release it is within
   0.12 F1 of the best.
5. **The best model depends on the data version.** On the official release the LSTM autoencoder wins
   (F1 0.567, PR-AUC 0.536, 2.7x the reproduced baseline), on the original file PCA wins (F1 0.470, 2.8x).
   Isolation Forest was weak on both, and 64-256 step windows did not help the dense autoencoder.
6. **Root-cause channels can be recovered.** On the official release the LSTM ranks the labelled root-cause channel
   first in 52 % of the 180 test events and in the top three in 85 % (random: 6 % / 18 %). Among the events it
   actually detected: 64 % / 95 %. The windowed PCA has the same top-3 rate (86 % / 95 % when detected).
7. **Better precision costs delay.** The reproduced baseline alarms within about 30 s because it alarms all the time;
   the tuned models reach a median 60-130 s after an event starts.

### Two versions of CATS

The data file the original project used (`data.parquet`, timestamps from 2022-01-01) is not identical to the current
official release (`data.csv` on [Hugging Face](https://huggingface.co/datasets/patrickfleith/controlled-anomalies-time-series-dataset),
timestamps from 2023-01-01): it has 144,736 anomalous rows and 190 label events, against 190,100 rows and 200 events.
The root-cause table only matches the official release (200 of 200 records line up with the labels; no constant
offset aligns it with the older file). So:

* the comparison with the published F1 of 0.172 uses the original file (section 1 and 2 above);
* the root-cause evaluation and the second ranking of models use the official release (section 2b), with
  `configs/cats_v2data.yaml` (generated by the Colab notebook from `configs/cats.yaml`).


## Evaluation protocol

CATS has 5,000,000 rows at 1 Hz, 17 channels and 200 injected anomalies; rows 0–999,999 are anomaly-free.

| Split | Rows | Used for |
|---|---|---|
| train | 0 – 899,999 | fitting (nominal only) |
| early_stop | 900,000 – 999,999 | early stopping (nominal only) |
| tune | 1,000,000 – 1,299,999 | choosing thresholds; this is exactly the original project's test window, so the reproduction can be compared like for like |
| test | 1,300,000 – 4,999,999 | held out; scored once per run with a threshold fixed beforehand |

* **Causal scoring.** The score at time *t* comes from the window that ends at *t*, which is exactly what the
  streaming service can compute when message *t* arrives. Offline and live scores are identical (tested).
* **Metrics.** Point-wise precision / recall / F1; PR-AUC and ROC-AUC from scores; event recall
  (share of anomaly events with ≥ 1 alarm inside); median detection delay in seconds; composite F1
  (point precision × event recall, Garg et al. 2021). Point-adjusted F1 is shown only next to the plain F1,
  because it counts a whole event as found after a single hit.
* **Reproduction run (E0)** copies the original setup on purpose: Model 2 (17-64-32-16-32-64-17, tanh out),
  RMSprop with Keras defaults, 30 epochs, batch 64, trained on rows 0–279,999 (Keras `validation_split=0.3`),
  scaler fit on all rows, threshold = 95th percentile of errors on rows 400,000–499,999.
  The `tune` window should contain 4,400 anomalous rows, as in the original evaluation; the runner prints it.

## Experiments (in `configs/cats.yaml`, cheapest first)

| ID | Step | What changes |
|---|---|---|
| E0 | Reproduce | Original Model 2 + 95th-percentile threshold |
| E1 | 2.1 Threshold | Same trained model, threshold at best F1 on the validation PR curve |
| E1b | 2.1 Threshold | Point autoencoder with linear output, trained on all nominal rows |
| E2a–c | 2.2 Windows | Dense autoencoder on 64 / 128 / 256-step windows |
| E3a–d | 2.3 Simple baselines | PCA reconstruction and Isolation Forest, point and 128-step window |
| E4a–b | 2.4 Sequence models | LSTM autoencoder and 1D-CNN autoencoder, 128-step windows |
| E4c–d | 2.4 Sequence models | Same models, scored on the last 16 steps of each window |
| all | 2.5 Root cause | Channels ranked by share of reconstruction error inside each event, checked against the CATS `root_cause` label (random: 5.9 % top-1, 17.6 % top-3) |

If PCA or Isolation Forest beats the autoencoders, the tables will show it; that is a result too.

## Run it

```bash
make install                         # Python 3.10+, torch (CUDA build on a GPU machine)
make test                            # unit tests
make smoke                           # whole pipeline on synthetic CATS-shaped data, minutes on CPU
# data: data/data.parquet (original project) or data/data.csv, plus data/metadata.csv (root-cause labels)
make experiments                     # or: python -m cats.experiments --config configs/cats.yaml --only E0 E1
make report                          # refreshes results/RESULTS.md and the table above
```

No GPU? Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in Colab (T4): it downloads the
data, runs the tests and all experiments, and gives you a zip with models, results and MLflow runs.

## Streaming system

```text
replay.csv ─► producer ─► Kafka topic cats.telemetry (1 partition) ─► FastAPI scorer ─► cats.scores
                                                                         │  (ring buffer of the last W rows,
                                                                         │   causal window score, top-3 channels)
                                                                         └─► /stats /recent ─► Streamlit dashboard
```

```bash
make replay                                        # first 200k test rows -> artifacts/replay.csv
make stream MODEL=E4c_lstm_ae_w128_last16          # Kafka + scorer + producer + dashboard (localhost:8501)
make bench                                         # writes results/streaming_benchmark.json, updates the table
```

The scorer reports end-to-end latency (producer timestamp → scored) and model-only latency per message
(p50/p95/p99), throughput, and running precision/recall against the replayed labels. Replay as fast as
possible (`REPLAY_RATE=0`) for throughput, or at a fixed rate (`REPLAY_RATE=100`) for latency under load.
`python -m cats.serving.bench --bundle artifacts/models/<run>.joblib` measures the in-process cost without Kafka.

## Layout

```text
src/cats/data.py            loading, time-ordered splits, scaler, synthetic generator
src/cats/metrics.py         point / event / delay / PA metrics, PR-curve threshold
src/cats/models/            causal Detector base, PCA, Isolation Forest, dense / LSTM / 1D-CNN autoencoders
src/cats/rootcause.py       per-channel error ranking vs CATS root-cause labels
src/cats/experiments.py     experiment runner (MLflow + JSONL)
src/cats/report.py          results tables, PR curves
src/cats/serving/           streaming scorer core, FastAPI app, Kafka producer, benchmark
dashboard/app.py            Streamlit live dashboard
scripts/audit_baseline.py   checks the original project's published numbers
configs/                    cats.yaml (real runs), synthetic.yaml (smoke test)
```

## Limitations

* CATS is simulated, and its anomalies are designed to be obvious; numbers here do not transfer to real telemetry.
* One test period and one seed per run; differences of a few F1 points between runs are within noise.
* The neural networks got short training runs (15-20 epochs, subsampled windows) and no hyper-parameter search; a
  stronger setup could change the ranking. "PCA is competitive" is the claim, not "PCA beats neural networks".
* Thresholds are tuned on 10 (original file) or 20 (official release) anomaly events, which is why tune-window F1
  is higher than test F1 for every tuned model.
* Root-cause accuracy is counted over all 180 test events, detected or not.
* The threshold is tuned on 300k rows (one stretch of anomalies); a different tuning window can move it.
