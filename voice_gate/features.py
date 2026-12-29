"""Small, dependency-light audio features for frame-level speech/noise scoring."""
from __future__ import annotations

import numpy as np
from scipy.signal import periodogram

EPS = 1e-10


def frame_rms_db(frame: np.ndarray) -> float:
    x = np.asarray(frame, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x) + EPS))
    return float(20.0 * np.log10(max(rms, 1e-7)))


def _spectral_features(frame: np.ndarray, sample_rate: int) -> tuple[float, ...]:
    x = np.asarray(frame, dtype=np.float32)
    if len(x) < 16:
        return (0.0,) * 7
    x = x - np.mean(x)
    window = np.hanning(len(x)).astype(np.float32)
    freqs, power = periodogram(x * window, fs=sample_rate, scaling="spectrum")
    power = np.maximum(power.astype(np.float64), EPS)
    total = float(np.sum(power))
    norm = power / total
    centroid = float(np.sum(freqs * norm) / max(sample_rate, 1))
    cdf = np.cumsum(norm)
    rolloff_idx = int(np.searchsorted(cdf, 0.85))
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)] / max(sample_rate, 1))
    flatness = float(np.exp(np.mean(np.log(power))) / (np.mean(power) + EPS))
    entropy = float(-np.sum(norm * np.log(norm)) / np.log(len(norm)))
    # Broad band energy ratios are robust to absolute microphone gain.
    low = float(np.sum(power[(freqs >= 80) & (freqs < 500)]))
    mid = float(np.sum(power[(freqs >= 500) & (freqs < 2500)]))
    high = float(np.sum(power[(freqs >= 2500) & (freqs < 7000)]))
    low_ratio = low / total
    mid_ratio = mid / total
    high_ratio = high / total
    zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])))
    # Periodicity proxy. Voiced speech has a stronger non-zero autocorrelation peak.
    ac = np.correlate(x, x, mode="full")[len(x)-1:]
    ac0 = float(ac[0] + EPS)
    min_lag = max(1, sample_rate // 400)
    max_lag = min(len(ac) - 1, sample_rate // 60)
    harmonicity = float(np.max(ac[min_lag:max_lag + 1]) / ac0) if max_lag > min_lag else 0.0
    return (centroid, rolloff, flatness, entropy, low_ratio, mid_ratio, high_ratio, zcr, harmonicity)


def frame_features(frame: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return nine shape features plus log RMS in a stable order."""
    return np.asarray((frame_rms_db(frame),) + _spectral_features(frame, sample_rate), dtype=np.float32)


def feature_names() -> list[str]:
    return [
        "rms_db", "spectral_centroid", "spectral_rolloff", "spectral_flatness",
        "spectral_entropy", "low_ratio", "mid_ratio", "high_ratio", "zcr",
        "harmonicity",
    ]
