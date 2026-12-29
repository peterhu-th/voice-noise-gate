from __future__ import annotations

import numpy as np

try:
    import webrtcvad
except ImportError:  # pragma: no cover
    webrtcvad = None


class WebRtcVAD:
    """WebRTC VAD wrapper with a deterministic energy fallback."""
    def __init__(self, sample_rate: int = 16000, mode: int = 3):
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("sample_rate must be 8, 16, 32 or 48 kHz")
        if mode not in range(4):
            raise ValueError("mode must be 0..3")
        self.sample_rate = sample_rate
        self.mode = mode
        self.backend = webrtcvad.Vad(mode) if webrtcvad else None

    def is_speech(self, frame: np.ndarray) -> bool:
        x = np.asarray(frame, dtype=np.float32)
        if self.backend is not None:
            pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            return bool(self.backend.is_speech(pcm, self.sample_rate))
        rms = np.sqrt(np.mean(x * x) + 1e-10)
        zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])))
        return bool(20 * np.log10(max(float(rms), 1e-7)) > -42 and zcr < 0.35)
