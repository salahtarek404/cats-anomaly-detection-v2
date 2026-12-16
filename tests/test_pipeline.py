import numpy as np
import pandas as pd
import pytest

from cats.data import Scaler, load_cats, make_synthetic, segment_anomalies
from cats.models import build_detector
from cats.rootcause import evaluate_root_cause
from cats.serving.core import StreamScorer


@pytest.fixture(scope="module")
def data():
    return make_synthetic(n=60_000, nominal_rows=30_000, n_anomalies=12, seed=3)


@pytest.fixture(scope="module")
def scaled(data):
    sc = Scaler.fit(data.X[:25_000])
    return sc, sc.transform(data.X)


def test_synthetic_shape(data):
    assert data.X.shape == (60_000, 17)
    assert data.y[:30_000].sum() == 0 and data.y.sum() > 0
    assert set(data.anomalies.root_cause) <= set(data.channels)


def test_load_cats_csv_with_metadata(tmp_path, data):
    df = pd.DataFrame(data.X[:2000], columns=data.channels)
    df.insert(0, "timestamp", data.timestamps[:2000].astype(str))
    y = np.zeros(2000, int); y[100:150] = 1; y[900:910] = 1
    df["y"] = y
    df.to_csv(tmp_path / "data.csv", index=False)
    meta = pd.DataFrame({"start_time": [str(data.timestamps[100]), str(data.timestamps[900])],
                         "end_time": [str(data.timestamps[149]), str(data.timestamps[909])],
                         "root_cause": ["aimp", "bed1"]})
    meta.to_csv(tmp_path / "metadata.csv", index=False)
    d = load_cats(tmp_path / "data.csv", tmp_path / "metadata.csv")
    assert d.channels == data.channels
    assert d.anomalies[["start", "end"]].values.tolist() == [[100, 150], [900, 910]]
    seg = segment_anomalies(d, 120, 1000)
    assert seg[["start", "end"]].values.tolist() == [[0, 30], [780, 790]]


@pytest.mark.parametrize("model,params", [("pca", {"window": 1}), ("pca", {"window": 32}),
                                          ("iforest", {"window": 1, "n_estimators": 20}),
                                          ("iforest", {"window": 32, "n_estimators": 20})])
def test_detectors_score_every_row(scaled, model, params):
    _, X = scaled
    det = build_detector(model, **params).fit(X[:25_000], X[25_000:30_000])
    s = det.score_segment(X, 30_000, 40_000)
    assert s.shape == (10_000,) and np.isfinite(s).all()


def test_causal_scores_ignore_the_future(scaled):
    _, X = scaled
    det = build_detector("pca", window=16).fit(X[:25_000])
    a = det.score(X[:5000])
    X2 = X[:5000].copy(); X2[3000:] += 50          # change the future only
    b = det.score(X2)
    assert np.allclose(a[:3000], b[:3000])
    assert not np.allclose(a[3000:], b[3000:])


def test_stride_holds_scores(scaled):
    _, X = scaled
    det = build_detector("pca", window=8).fit(X[:25_000])
    full, strided = det.score(X[:1000]), det.score(X[:1000], stride=4)
    ends = np.arange(7, 1000, 4)
    assert np.allclose(full[ends], strided[ends])


def test_streaming_scores_equal_offline(data, scaled):
    sc, X = scaled
    det = build_detector("pca", window=16).fit(X[:25_000])
    offline = det.score(X[30_000:30_500])
    st = StreamScorer({"detector": det, "scaler": sc, "threshold": 1.0, "channels": data.channels})
    live = [st.update(x)["score"] for x in data.X[30_000:30_500]]
    assert live[:15] == [None] * 15
    assert np.allclose(np.array(live[15:], float), offline[15:], rtol=1e-4, atol=1e-6)


def test_root_cause_beats_random_on_synthetic(data, scaled):
    _, X = scaled
    det = build_detector("pca", window=16).fit(X[:25_000])
    anom = segment_anomalies(data, 30_000, 60_000)
    rc = evaluate_root_cause(det, X[30_000:60_000], anom, data.channels, history=X[30_000 - 15:30_000])
    assert rc["rc_events"] == len(anom)
    assert rc["rc_top3"] > 3 / 17


def test_bundle_roundtrip(tmp_path, data, scaled):
    import joblib
    from cats.serving.core import load_bundle
    sc, X = scaled
    det = build_detector("pca", window=4).fit(X[:25_000])
    joblib.dump({"detector": det, "scaler": sc, "threshold": 0.5, "channels": data.channels, "run": "t"}, tmp_path / "b.joblib")
    b = load_bundle(tmp_path / "b.joblib")
    r = [StreamScorer(b).update(x) for x in data.X[:1]]
    assert r[0]["warming_up"]


def test_yaml_on_key_is_a_string(tmp_path):
    from cats.experiments import load_config
    p = tmp_path / "c.yaml"
    p.write_text("a: {threshold: {method: percentile, on: baseline_val}}\nb: [{x: {on: tune}}]\n")
    c = load_config(str(p))
    assert c["a"]["threshold"]["on"] == "baseline_val" and c["b"][0]["x"]["on"] == "tune"
    from cats.experiments import load_config as lc
    real = lc("configs/cats.yaml")
    assert all("on" in e["threshold"] for e in real["experiments"] if "threshold" in e)


def test_metadata_year_shift_is_detected(tmp_path, data):
    df = pd.DataFrame(data.X[:3000], columns=data.channels)
    df.insert(0, "timestamp", data.timestamps[:3000].astype(str))
    y = np.zeros(3000, int); y[500:560] = 1; y[2000:2100] = 1
    df["y"] = y
    df.to_csv(tmp_path / "d.csv", index=False)
    yr = pd.Timedelta(days=365)
    meta = pd.DataFrame({"start_time": [str(data.timestamps[500] + yr), str(data.timestamps[2000] + yr)],
                         "end_time": [str(data.timestamps[559] + yr), str(data.timestamps[2099] + yr)],
                         "root_cause": ["aimp", "bed1"]})
    meta.to_csv(tmp_path / "m.csv", index=False)
    d = load_cats(tmp_path / "d.csv", tmp_path / "m.csv")
    assert d.anomalies[["start", "end"]].values.tolist() == [[500, 560], [2000, 2100]]
    assert d.anomalies.root_cause.tolist() == ["aimp", "bed1"]


def test_metadata_arbitrary_offset_is_found_by_fft(tmp_path, data):
    n = 6000
    df = pd.DataFrame(data.X[:n], columns=data.channels)
    df.insert(0, "timestamp", data.timestamps[:n].astype(str))
    y = np.zeros(n, int)
    spans = [(600, 700), (1500, 1520), (3000, 3400), (5000, 5100)]
    for a, b in spans:
        y[a:b] = 1
    df["y"] = y
    df.to_csv(tmp_path / "d.csv", index=False)
    off = pd.Timedelta(days=365, seconds=777)           # not a whole number of days
    meta = pd.DataFrame({"start_time": [str(data.timestamps[a] + off) for a, b in spans],
                         "end_time": [str(data.timestamps[b - 1] + off) for a, b in spans],
                         "root_cause": ["aimp", "bed1", "cfo1", "amud"]})
    meta.to_csv(tmp_path / "m.csv", index=False)
    d = load_cats(tmp_path / "d.csv", tmp_path / "m.csv")
    assert d.anomalies[["start", "end"]].values.tolist() == [list(s) for s in spans]
    assert d.anomalies.root_cause.tolist() == ["aimp", "bed1", "cfo1", "amud"]
