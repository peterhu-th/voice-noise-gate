"""A tiny, portable speech/noise classifier.

The model is deliberately small. It uses standardized frame features and a
logistic regression with at most ten coefficients. It is a second opinion for
WebRTC VAD, not a replacement for it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import frame_features


class TinySpeechModel:
    def __init__(self, estimator: Pipeline | None = None):
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TinySpeechModel":
        self.estimator = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=500,
                solver="lbfgs", random_state=0,
            )),
        ])
        self.estimator.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32))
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
        scale: StandardScaler = self.estimator.named_steps["scale"]
        clf: LogisticRegression = self.estimator.named_steps["clf"]
        payload = {
            "feature_count": int(len(scale.mean_)),
            "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TinySpeechModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)
        clf = LogisticRegression()
        clf.classes_ = np.asarray([0, 1], dtype=np.int32)
        clf.coef_ = np.asarray([payload["coef"]], dtype=np.float64)
        clf.intercept_ = np.asarray([payload["intercept"]], dtype=np.float64)
        clf.n_features_in_ = len(payload["coef"])
        clf.n_iter_ = np.asarray([1], dtype=np.int32)
        return cls(Pipeline([("scale", scaler), ("clf", clf)]))

    @classmethod
    def from_audio_frames(cls, frames: Iterable[np.ndarray], sample_rate: int) -> np.ndarray:
        return np.vstack([frame_features(frame, sample_rate) for frame in frames])
