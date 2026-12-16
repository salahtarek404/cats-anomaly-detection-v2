# Results

### 1. Reproduction on the original test window (rows 1,000,000-1,299,999)

| Model | Threshold | F1 | Precision | Recall | PR-AUC | ROC-AUC | Event recall | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Published baseline (Model 2, RMSprop, 30 ep) | 95th pct | 0.172 | 0.118 | 0.318 | — (no scores published) | 0.641* | — (order lost) | 0.955 |
| E0_baseline_repro | percentile 95 on baseline_val | 0.191 | 0.130 | 0.356 | 0.072 | 0.717 | 1.000 | 0.956 |

\* computed from 0/1 predictions in the original project. A detector that never alarms scores 98.5% accuracy on this window.
### 2. Held-out test window, original project's data file

Rows 1,300,000-4,999,999; 180 anomaly events, 3.79% anomalous points. Thresholds fixed before the test window is scored. Latency = model only, one message, one CPU thread.

| Run | Model | Window | F1 | PR-AUC | ROC-AUC | Event recall | Fc1 | PA-F1 † | Median delay (s) | Latency p50 (ms) | Root cause top-1 / top-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0_baseline_repro | dense_ae | 1 | 0.167 | 0.121 | 0.693 | 0.994 | 0.199 | 0.418 | 30 | 0.25 | — |
| E1_baseline_pr_threshold | dense_ae | 1 | 0.168 | 0.121 | 0.693 | 0.994 | 0.209 | 0.468 | 36 | 0.19 | — |
| E1b_dense_linear_out | dense_ae | 1 | 0.353 | 0.366 | 0.786 | 0.756 | 0.510 | 0.702 | 70 | 0.17 | — |
| E2a_dense_window64 | dense_ae | 64 | 0.227 | 0.189 | 0.764 | 0.711 | 0.308 | 0.552 | 108 | 0.59 | — |
| E2b_dense_window128 | dense_ae | 128 | 0.322 | 0.277 | 0.763 | 0.667 | 0.436 | 0.611 | 113 | 0.74 | — |
| E2c_dense_window256 | dense_ae | 256 | 0.316 | 0.248 | 0.774 | 0.689 | 0.380 | 0.525 | 118 | 1.17 | — |
| **E3a_pca_point** | pca | 1 | 0.470 | 0.432 | 0.771 | 0.772 | 0.780 | 0.870 | 73 | 0.28 | — |
| E3b_pca_window128 | pca | 128 | 0.441 | 0.384 | 0.739 | 0.672 | 0.733 | 0.831 | 113 | 0.28 | — |
| E3c_iforest_point | iforest | 1 | 0.121 | 0.066 | 0.659 | 0.978 | 0.139 | 0.338 | 38 | 16.29 | — |
| E3d_iforest_window128 | iforest | 128 | 0.135 | 0.090 | 0.702 | 0.572 | 0.168 | 0.384 | 120 | 12.67 | — |
| E4a_lstm_ae_w128 | lstm_ae | 128 | 0.416 | 0.368 | 0.796 | 0.767 | 0.537 | 0.663 | 60 | 1.36 | — |
| E4b_cnn_ae_w128 | cnn_ae | 128 | 0.363 | 0.374 | 0.831 | 0.861 | 0.413 | 0.534 | 69 | 0.79 | — |
| E4c_lstm_ae_w128_last16 | lstm_ae | 128 | 0.253 | 0.231 | 0.743 | 0.761 | 0.477 | 0.760 | 109 | 1.38 | — |
| E4d_cnn_ae_w128_last16 | cnn_ae | 128 | 0.333 | 0.345 | 0.786 | 0.906 | 0.414 | 0.602 | 56 | 0.51 | — |

† point-adjusted F1 marks a whole event as detected after a single hit; it inflates scores and is shown only next to the plain F1. Root-cause random baseline: 0.06 / 0.18 (all events, detected or not).

**Headline:** the reproduced baseline scores F1 0.167; the best model here (E3a_pca_point) scores F1 0.470 (2.8x).

### 2b. Held-out test window, official CATS release (200 events, root-cause labels)

Rows 1,300,000-4,999,999; 180 anomaly events, 4.62% anomalous points. Thresholds fixed before the test window is scored. Latency = model only, one message, one CPU thread.

| Run | Model | Window | F1 | PR-AUC | ROC-AUC | Event recall | Fc1 | PA-F1 † | Median delay (s) | Latency p50 (ms) | Root cause top-1 / top-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0_baseline_repro | dense_ae | 1 | 0.213 | 0.213 | 0.700 | 1.000 | 0.250 | 0.440 | 29 | 0.19 | 0.59 / 0.77 |
| E1b_dense_linear_out | dense_ae | 1 | 0.439 | 0.439 | 0.778 | 0.933 | 0.698 | 0.860 | 58 | 0.18 | 0.54 / 0.71 |
| E3a_pca_point | pca | 1 | 0.446 | 0.414 | 0.728 | 0.850 | 0.725 | 0.863 | 78 | 0.25 | 0.50 / 0.78 |
| E3b_pca_window128 | pca | 128 | 0.423 | 0.384 | 0.732 | 0.617 | 0.720 | 0.797 | 131 | 0.36 | 0.42 / 0.86 |
| **E4a_lstm_ae_w128** | lstm_ae | 128 | 0.567 | 0.536 | 0.812 | 0.817 | 0.852 | 0.911 | 114 | 1.37 | 0.52 / 0.85 |

† point-adjusted F1 marks a whole event as detected after a single hit; it inflates scores and is shown only next to the plain F1. Root-cause random baseline: 0.06 / 0.18 (all events, detected or not).

**Headline:** the reproduced baseline scores F1 0.213; the best model here (E4a_lstm_ae_w128) scores F1 0.567 (2.7x).

### 3. Streaming (Kafka -> FastAPI scorer, Docker Compose)

| Model | Messages | Throughput (msg/s) | End-to-end p50 / p95 / p99 (ms) | Model p50 / p95 (ms) |
|---|---|---|---|---|
| E4a_lstm_ae_w128 | 20,000 | 50 | 4.5 / 9.1 / 67.5 | 1.68 / 3.67 |
