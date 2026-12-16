# Results

### 1. Reproduction on the original test window (rows 1,000,000-1,299,999)

| Model | Threshold | F1 | Precision | Recall | PR-AUC | ROC-AUC | Event recall | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Published baseline (Model 2, RMSprop, 30 ep) | 95th pct | 0.172 | 0.118 | 0.318 | — (no scores published) | 0.641* | — (order lost) | 0.955 |

\* computed from 0/1 predictions in the original project. A detector that never alarms scores 98.5% accuracy on this window.
