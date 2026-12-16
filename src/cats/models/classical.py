"""Cheap non-deep baselines: PCA reconstruction and Isolation Forest."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from numpy.lib.stride_tricks import sliding_window_view

from .base import Detector


def sample_windows(X: np.ndarray, window: int, max_windows: int, seed: int = 0) -> np.ndarray:
    n, C = X.shape
    view = sliding_window_view(X, (window, C))[:, 0]
    rng = np.random.default_rng(seed)
    # keep the fit matrix under ~200M floats (~800 MB)
    m = min(max_windows, len(view), int(2e8 // (window * C)))
    idx = np.sort(rng.choice(len(view), m, replace=False))
    return np.ascontiguousarray(view[idx])


def _svd_solver() -> str:
    import sklearn
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    return "covariance_eigh" if (major, minor) >= (1, 5) else "full"


class PCADetector(Detector):
    """Reconstruction error after projecting (flattened) windows onto the top
    principal components of nominal training data."""
    name = "pca"

    def __init__(self, window: int = 1, n_components: float | int = 0.95,
                 max_fit_windows: int = 200_000, seed: int = 0, **kw):
        super().__init__(window=window, **kw)
        self.n_components = n_components
        self.max_fit_windows = max_fit_windows
        self.seed = seed

    def fit(self, X_train, X_val=None):
        W = sample_windows(X_train, self.window, self.max_fit_windows, self.seed)
        self.pca = PCA(n_components=self.n_components, svd_solver=_svd_solver(), random_state=self.seed)
        self.pca.fit(W.reshape(len(W), -1))
        return self

    def window_errors(self, W):
        B = len(W)
        flat = W.reshape(B, -1)
        rec = self.pca.inverse_transform(self.pca.transform(flat))
        return ((flat - rec) ** 2).reshape(W.shape).astype(np.float32)

    def describe(self):
        d = super().describe()
        d.update(n_components=self.n_components,
                 n_components_fitted=int(getattr(self, "pca", None).n_components_) if hasattr(self, "pca") else None)
        return d


class IsolationForestDetector(Detector):
    """Isolation Forest on the raw point (window=1) or on window summary
    statistics (mean, std, min, max, last value per channel)."""
    name = "iforest"
    supports_channels = False

    def __init__(self, window: int = 1, n_estimators: int = 200, max_samples: int | str = 4096,
                 max_fit_windows: int = 200_000, seed: int = 0, n_jobs: int = -1, **kw):
        super().__init__(window=window, **kw)
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.max_fit_windows, self.seed, self.n_jobs = max_fit_windows, seed, n_jobs

    def _features(self, W):
        if self.window == 1:
            return W[:, 0, :]
        return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1), W[:, -1, :]], axis=1)

    def fit(self, X_train, X_val=None):
        W = sample_windows(X_train, self.window, self.max_fit_windows, self.seed)
        self.model = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                     random_state=self.seed, n_jobs=self.n_jobs)
        self.model.fit(self._features(W))
        return self

    def window_scores_direct(self, W):
        return -self.model.score_samples(self._features(W))

    def describe(self):
        d = super().describe()
        d.update(n_estimators=self.n_estimators, max_samples=self.max_samples)
        return d
