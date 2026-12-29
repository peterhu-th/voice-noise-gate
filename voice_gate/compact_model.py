"""A small nonlinear speech/noise model for the second VAD opinion."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class CompactSpeechModel:
    """Shallow histogram gradient booster, usually 100-250KB on this feature set."""
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray, positive_weight: float = 1.0) -> "CompactSpeechModel":
        self.estimator = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            learning_rate=0.08,
            l2_regularization=1.0,
            random_state=0,
        )
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        sample_weight = np.where(y == 1, float(positive_weight), 1.0)
        self.estimator.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("model is not fitted")
        return self.estimator.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]

    def save(self, path: str | Path) -> None:
        if self.estimator is None:
            raise RuntimeError("model is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "CompactSpeechModel":
        return cls(joblib.load(path))
