"""Deep-model tests. Skipped when PyTorch is not installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cats.data import Scaler, make_synthetic  # noqa: E402
from cats.models import build_detector  # noqa: E402
from cats.serving.core import StreamScorer  # noqa: E402


@pytest.fixture(scope="module")
def X():
    d = make_synthetic(n=20_000, nominal_rows=12_000, n_anomalies=5, seed=1)
    return Scaler.fit(d.X[:10_000]).transform(d.X)


@pytest.mark.parametrize("model,params", [
    ("dense_ae", {"window": 1, "out_activation": "tanh", "optimizer": "rmsprop", "keras_compat": True, "batch_size": 64}),
    ("dense_ae", {"window": 32, "hidden": [128, 32, 8]}),
    ("lstm_ae", {"window": 32, "hidden": 16, "latent": 8}),
    ("cnn_ae", {"window": 32}),
])
def test_fit_reduces_loss_and_scores(X, model, params):
    det = build_detector(model, epochs=3, windows_per_epoch=4000, patience=None, device="cpu", **params)
    det.fit(X[:10_000], X[10_000:12_000])
    h = det.history
    assert len(h) == 3 and h[-1]["train_loss"] < h[0]["train_loss"]
    s, ce = det.score(X[12_000:14_000], return_channels=True)
    assert s.shape == (2000,) and ce.shape == (2000, 17) and np.isfinite(s).all()
    assert np.allclose(ce.mean(1), s, rtol=1e-5)


def test_torch_streaming_equals_offline(X):
    det = build_detector("lstm_ae", window=16, hidden=8, latent=4, epochs=1, windows_per_epoch=1000,
                         patience=None, device="cpu").fit(X[:5000])
    det.to_cpu()
    off = det.score(X[5000:5200])
    sc = Scaler(np.zeros(17, np.float32), np.ones(17, np.float32))      # X is already scaled
    st = StreamScorer({"detector": det, "scaler": sc, "threshold": 1.0, "channels": [str(i) for i in range(17)]})
    live = np.array([r["score"] for r in (st.update(x) for x in X[5000:5200])][15:], float)
    assert np.allclose(live, off[15:], rtol=1e-4, atol=1e-6)


def test_early_stopping_restores_best(X):
    det = build_detector("dense_ae", window=1, epochs=6, windows_per_epoch=3000, patience=2, device="cpu")
    det.fit(X[:10_000], X[10_000:12_000])
    best = min(r["val_loss"] for r in det.history)
    assert det._val_loss(torch.from_numpy(X[10_000:12_000]), np.arange(0, 2000)) == pytest.approx(best, rel=1e-3)
