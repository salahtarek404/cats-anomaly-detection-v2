# Why 95% accuracy meant nothing, and how I got anomaly F1 from 0.17 to [X]

> Draft. Every [bracketed] value comes from `results/RESULTS.md` after the experiments run. Do not publish until they are filled in.

A while ago I built an online anomaly detector for the CATS dataset: an autoencoder, Kafka, a Streamlit
dashboard. The README said up to 95.5 % accuracy. I recently went back to it and checked what that number meant.

**On the test window, a model that never raises an alarm scores 98.5 % accuracy.** Only 1.47 % of the
points are anomalies, so "always normal" beats every one of my 16 configurations. The F1 score of the best
one was 0.17.

Auditing the old outputs turned up more:

* The ROC-AUC I reported was computed from 0/1 predictions instead of anomaly scores.
* I used the label as the Kafka message key on a two-partition topic. Key hashing split normal and anomalous
  rows across partitions, so the model did not see the stream in time order.
* The scaler had seen the test data.
* The threshold, the 95th percentile of errors on normal data, flags about 5 % of normal points by design
  when only 1.5 % of points are anomalous.

So I rebuilt it as v2, treating the old project as a published baseline.

**1. Reproduce first.** Same architecture, optimizer, epochs and threshold in the new pipeline: F1 [E0 tune F1]
on the same window, close to the published 0.17. Now improvements are measured against something real.

**2. Fix the evaluation.** Time-ordered splits; thresholds chosen on a validation window, never the test window;
F1 and PR-AUC from scores; event recall (did we catch the incident at all?) and detection delay (how fast?).
Point-adjusted F1 only next to the plain one, because it inflates scores.

**3. Cheapest fixes first.** Choosing the threshold from the validation precision-recall curve alone took F1
from [E0 test] to [E1 test]. Sliding windows instead of single points: [E2 best]. PCA and Isolation Forest
as sanity baselines: [E3 best] ([did / did not] beat the autoencoder). LSTM and 1D-CNN autoencoders: [E4 best].

**4. Where is the fault?** Ranking the 17 channels by their share of reconstruction error put the labelled
root-cause channel first in [top-1]% of events and in the top three in [top-3]% (random: 6% / 18%).

**5. Real streaming.** Docker Compose with Kafka, a producer replaying the test set in order, and a FastAPI
scorer: [p50] ms per event at p50, [p99] ms at p99, [throughput] events/s on one CPU thread.

Result on the held-out test window: F1 [E0 test] → [best test], event recall [best event recall], median
detection delay [delay] s.

Lesson: the metric was the bug. Code: github.com/salahtarek404/cats-anomaly-detection-v2

#MachineLearning #AnomalyDetection #TimeSeries #MLOps
