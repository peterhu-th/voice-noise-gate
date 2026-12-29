from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voice_gate.features import frame_features
from voice_gate.noise import synthesize, mix_at_snr
from voice_gate.vad import WebRtcVAD


def load_mono(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    x, sr = sf.read(str(path), always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != sample_rate:
        x = resample_poly(x, sample_rate, sr).astype(np.float32)
    peak = float(np.max(np.abs(x)) + 1e-8)
    return np.clip(x / max(1.0, peak), -1, 1).astype(np.float32)


def frames(x: np.ndarray, frame_samples: int) -> list[np.ndarray]:
    n = int(np.ceil(len(x) / frame_samples))
    x = np.pad(x, (0, n * frame_samples - len(x)))
    return [x[i * frame_samples:(i + 1) * frame_samples] for i in range(n)]


def labeled_speech_frames(speech: np.ndarray, sample_rate: int, frame_ms: int = 20):
    frame_samples = sample_rate * frame_ms // 1000
    vad = WebRtcVAD(sample_rate, mode=1)
    out = []
    for frame in frames(speech, frame_samples):
        out.append((frame, vad.is_speech(frame)))
    return out


def make_training_data(asset_paths: list[Path], noise_paths: list[Path] | None = None, sample_rate: int = 16000, seed: int = 0):
    rng = np.random.default_rng(seed)
    fs = sample_rate * 20 // 1000
    X, y = [], []
    noise_kinds = ["white", "pink", "brown", "hum", "fan", "clicks", "knocks", "music"]
    for path in asset_paths:
        speech = load_mono(path, sample_rate)
        speech_frames = labeled_speech_frames(speech, sample_rate)
        # Clean speech and noisy speech at varied SNRs.
        for clean_frame, is_speech in speech_frames:
            if not is_speech:
                continue
            X.append(frame_features(clean_frame, sample_rate)); y.append(1)
            for snr in rng.choice([-5, 0, 5, 10, 20], size=2, replace=False):
                kind = str(rng.choice(noise_kinds))
                noise = synthesize(kind, 20 / 1000, sample_rate, int(rng.integers(1_000_000)))
                noisy = mix_at_snr(clean_frame, noise, float(snr))
                X.append(frame_features(noisy, sample_rate)); y.append(1)
        # Noise-only frames with independent levels.
        for kind in noise_kinds:
            noise = synthesize(kind, 2.5, sample_rate, int(rng.integers(1_000_000)))
            for frame in frames(noise, fs):
                gain_db = float(rng.uniform(-12, 8))
                frame = frame * (10 ** (gain_db / 20))
                X.append(frame_features(frame, sample_rate)); y.append(0)
        # Mixed utterance frames preserve speech/no-speech labels.
        noise = synthesize(str(rng.choice(noise_kinds)), len(speech) / sample_rate, sample_rate, int(rng.integers(1_000_000)))
        for snr in (-5, 0, 5, 10):
            mixed = mix_at_snr(speech, noise, snr)
            for (clean_frame, is_speech), noisy_frame in zip(speech_frames, frames(mixed, fs)):
                X.append(frame_features(noisy_frame, sample_rate)); y.append(int(is_speech))
    # Optional real environmental-noise frames improve generalization beyond synthetic noise.
    for path in (noise_paths or []):
        try:
            noise_audio = load_mono(path, sample_rate)
        except Exception:
            continue
        for frame in frames(noise_audio, fs):
            for gain_db in (-18, -10, -4, 2, 8):
                X.append(frame_features(frame * (10 ** (gain_db / 20)), sample_rate)); y.append(0)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    # Keep real-noise diversity while preventing the negative class from
    # dominating the tiny classifier. A 2:1 negative/positive cap is enough.
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(neg) > 2 * len(pos):
        neg = rng.choice(neg, size=2 * len(pos), replace=False)
    idx = rng.permutation(np.concatenate([pos, neg]))
    return X[idx], y[idx]
