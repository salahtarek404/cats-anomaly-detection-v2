# Why 95% accuracy meant nothing, and how I got anomaly F1 from 0.17 to 0.47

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

**1. Reproduce first.** Same architecture, optimizer, epochs and threshold in the new pipeline: F1 0.19 (tune window)
on the same window, close to the published 0.17. Now improvements are measured against something real.

**2. Fix the evaluation.** Time-ordered splits; thresholds chosen on a validation window, never the test window;
F1 and PR-AUC from scores; event recall (did we catch the incident at all?) and detection delay (how fast?).
Point-adjusted F1 only next to the plain one, because it inflates scores.

**3. Cheapest fixes first.** Honest result: choosing the threshold from the validation precision-recall curve
alone did nothing (F1 0.167 to 0.168). The real problem was the model's output layer. The original used tanh,
which cannot reproduce standardized sensor values; switching to a linear output doubled F1 to 0.35. Sliding
windows with a dense autoencoder did not help (0.23 to 0.32). PCA, the sanity baseline, was the best model on
the original data file at F1 0.47. Isolation Forest was poor (0.12 to 0.13). LSTM and 1D-CNN autoencoders
reached 0.42 and 0.36 there.

**A twist:** the original data file turned out to be a different version of CATS than the official release.
On the official release (200 labelled events) the ranking changes: the LSTM autoencoder is best at F1 0.57,
against 0.21 for the reproduced baseline (2.7x). Which model wins depends on the data version, and I only
ran one seed each, so treat the ordering among the good models as provisional.

**4. Where is the fault?** On the official release, ranking the 17 channels by their share of reconstruction
error put the labelled root-cause channel first in 52% of events and in the top three in 85% (random: 6% / 18%).
Among events the model actually detected, the root cause was in the top three 95% of the time.

**5. Real streaming.** Docker Compose with Kafka, a producer replaying the test set in order, and a FastAPI
scorer: 4.5 ms end-to-end at p50 (9 ms p95) at a steady 50 messages per second, with the model itself taking
1.7 ms, on a laptop with one scorer thread. Lesson inside the lesson: replaying a backlog at full speed made
latency read 97 seconds, because I was measuring the queue.

Result on the held-out test window: F1 0.17 to 0.47 on the original file with PCA, and 0.21 to 0.57 on the
official release with an LSTM autoencoder. Better precision costs speed: the best LSTM caught 82% of events
with a median delay of about 2 minutes, while the noisy baseline caught every event in about 30 seconds.

Lesson: the metric was the bug. Code: github.com/salahtarek404/cats-anomaly-detection-v2

#MachineLearning #AnomalyDetection #TimeSeries #MLOps
