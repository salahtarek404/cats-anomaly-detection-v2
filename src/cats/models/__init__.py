from .base import Detector
from .classical import IsolationForestDetector, PCADetector


def build_detector(model: str, **params) -> Detector:
    if model == "pca":
        return PCADetector(**params)
    if model == "iforest":
        return IsolationForestDetector(**params)
    from .deep import ConvAEDetector, DenseAEDetector, LSTMAEDetector
    registry = {"dense_ae": DenseAEDetector, "lstm_ae": LSTMAEDetector, "cnn_ae": ConvAEDetector}
    if model not in registry:
        raise ValueError(f"unknown model {model!r}")
    return registry[model](**params)


__all__ = ["Detector", "build_detector", "PCADetector", "IsolationForestDetector"]
