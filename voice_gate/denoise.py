"""A conservative spectral-subtraction denoiser for the gated signal."""
from __future__ import annotations

import numpy as np
from scipy.signal import stft, istft


def spectral_subtract(
    audio: np.ndarray,
    sample_rate: int,
    noise: np.ndarray | None = None,
    n_fft: int | None = None,
    oversubtract: float = 1.0,
    floor: float = 0.12,
) -> np.ndarray:
    """Reduce stationary noise while preserving the phase of the input.

    This is intentionally conservative. The gate handles the trigger decision,
    while this function only attenuates spectral bins whose power is close to
    the estimated noise power. If no noise reference is supplied, the first
    400ms is used as a calibration region.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) == 0:
        return x
    nperseg = n_fft or max(256, int(round(sample_rate * 0.02)))
    nperseg = int(2 ** np.ceil(np.log2(nperseg)))
    noverlap = nperseg // 2
    _, _, z = stft(x, fs=sample_rate, nperseg=nperseg, noverlap=noverlap,
                   boundary="zeros", padded=True)
    if noise is None:
        noise = x[: min(len(x), int(sample_rate * 0.4))]
    noise = np.asarray(noise, dtype=np.float32).reshape(-1)
    if len(noise) < nperseg:
        noise = np.pad(noise, (0, nperseg - len(noise)))
    _, _, zn = stft(noise, fs=sample_rate, nperseg=nperseg, noverlap=noverlap,
                    boundary="zeros", padded=True)
    noise_power = np.median(np.abs(zn) ** 2, axis=1, keepdims=True)
    power = np.abs(z) ** 2
    gain = 1.0 - oversubtract * noise_power / (power + 1e-10)
    gain = np.clip(gain, floor, 1.0)
    _, y = istft(z * gain, fs=sample_rate, nperseg=nperseg, noverlap=noverlap,
                 input_onesided=True, boundary=True)
    return np.asarray(y[: len(x)], dtype=np.float32)
