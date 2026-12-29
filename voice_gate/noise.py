"""Deterministic environmental-noise synthesis used by training and evaluation."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter


def normalize(x: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(x * x) + 1e-10)
    return (x * (target_rms / max(float(rms), 1e-7))).astype(np.float32)


def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return normalize(rng.normal(size=n).astype(np.float32))


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    # Voss-like approximation using a low-pass filtered white sequence.
    x = rng.normal(size=n).astype(np.float32)
    b, a = butter(1, 0.08)
    y = lfilter(b, a, x).astype(np.float32)
    return normalize(y)


def brown(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.cumsum(rng.normal(size=n).astype(np.float32))
    return normalize(x)


def hum(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    f = rng.choice([50.0, 60.0])
    y = 0.75 * np.sin(2 * np.pi * f * t)
    y += 0.25 * np.sin(2 * np.pi * 2 * f * t + 0.3)
    y += 0.12 * np.sin(2 * np.pi * 3 * f * t + 0.7)
    y += 0.10 * rng.normal(size=n)
    return normalize(y)


def fan(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    # Low-frequency motor hum plus turbulent broadband component.
    t = np.arange(n, dtype=np.float32) / sr
    y = 0.55 * np.sin(2 * np.pi * rng.uniform(80, 180) * t)
    b, a = butter(2, 0.25)
    y += 0.35 * lfilter(b, a, rng.normal(size=n)).astype(np.float32)
    y += 0.08 * rng.normal(size=n)
    return normalize(y)


def clicks(n: int, sr: int, rng: np.random.Generator, rate: float = 5.0) -> np.ndarray:
    y = np.zeros(n, dtype=np.float32)
    count = max(1, int(rate * n / sr))
    for _ in range(count):
        pos = int(rng.integers(0, max(1, n - sr // 20)))
        length = int(rng.integers(max(2, sr // 400), max(3, sr // 80)))
        amp = float(rng.uniform(0.4, 1.0))
        pulse = amp * np.exp(-np.linspace(0, 7, length)).astype(np.float32)
        end = min(n, pos + length)
        y[pos:end] += pulse[: end - pos]
    return normalize(y)


def knocks(n: int, sr: int, rng: np.random.Generator, rate: float = 0.8) -> np.ndarray:
    y = np.zeros(n, dtype=np.float32)
    count = max(1, int(rate * n / sr))
    for _ in range(count):
        pos = int(rng.integers(0, max(1, n - sr // 8)))
        length = int(rng.integers(sr // 30, sr // 8))
        t = np.arange(length, dtype=np.float32) / sr
        pulse = np.sin(2 * np.pi * rng.uniform(120, 400) * t) * np.exp(-18 * t)
        end = min(n, pos + length)
        y[pos:end] += pulse[: end - pos]
    return normalize(y)


def music_tones(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    y = np.zeros(n, dtype=np.float32)
    for f in rng.uniform(180, 1800, 5):
        y += rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    y *= (0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.3, 2) * t))
    return normalize(y)


def synthesize(kind: str, seconds: float, sr: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    makers = {
        "white": lambda: white(n, rng),
        "pink": lambda: pink(n, rng),
        "brown": lambda: brown(n, rng),
        "hum": lambda: hum(n, sr, rng),
        "fan": lambda: fan(n, sr, rng),
        "clicks": lambda: clicks(n, sr, rng),
        "knocks": lambda: knocks(n, sr, rng),
        "music": lambda: music_tones(n, sr, rng),
    }
    if kind not in makers:
        raise ValueError(f"unknown noise kind: {kind}")
    return makers[kind]().astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if len(noise) < len(speech):
        reps = int(np.ceil(len(speech) / len(noise)))
        noise = np.tile(noise, reps)
    noise = noise[: len(speech)]
    speech_rms = np.sqrt(np.mean(speech * speech) + 1e-10)
    noise_rms = np.sqrt(np.mean(noise * noise) + 1e-10)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    return (speech + noise * (target_noise_rms / max(float(noise_rms), 1e-7))).astype(np.float32)
