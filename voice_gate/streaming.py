"""Frame-at-a-time API for microphone capture loops."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from .features import frame_features, frame_rms_db
from .gate import GateConfig
from .model import TinySpeechModel
from .vad import WebRtcVAD


@dataclass
class StreamingDecision:
    keep: bool
    active: bool
    started: bool
    ended: bool
    model_prob: float
    snr_db: float
    pre_roll: list[np.ndarray]


class StreamingVoiceGate:
    """Low-latency state machine that accepts exactly one PCM frame per call.

    `pre_roll` is populated on the frame that starts an utterance. Forward those
    frames to the recognizer before forwarding later frames with `keep=True`.
    """
    def __init__(self, config: GateConfig | None = None, model: TinySpeechModel | None = None):
        self.config = config or GateConfig()
        self.model = model
        self.vad = WebRtcVAD(self.config.sample_rate, self.config.vad_mode)
        self.reset()

    def reset(self) -> None:
        self.noise_floor = -45.0
        self.active = False
        self.start_count = 0
        self.end_count = 0
        self.active_frames = 0
        self.index = 0
        self.recent_energy: deque[float] = deque(maxlen=10)
        self.recent_shape: deque[np.ndarray] = deque(maxlen=10)
        self.ring: deque[tuple[np.ndarray, bool, float, float]] = deque(maxlen=self.config.pre_roll_frames)

    def _prob(self, frame: np.ndarray) -> float:
        if self.model is None:
            return 1.0
        return float(self.model.predict_proba(frame_features(frame, self.config.sample_rate)[None, :])[0])

    def push(self, frame: np.ndarray) -> StreamingDecision:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if len(frame) != self.config.frame_samples:
            raise ValueError(f"expected {self.config.frame_samples} samples, got {len(frame)}")
        energy = frame_rms_db(frame)
        vad = self.vad.is_speech(frame)
        prob = self._prob(frame)
        feat = frame_features(frame, self.config.sample_rate)
        self.recent_energy.append(energy)
        self.recent_shape.append(feat[1:])
        stationary = False
        if len(self.recent_energy) >= 8:
            energy_std = float(np.std(np.asarray(self.recent_energy)))
            shape_std = float(np.mean(np.std(np.stack(self.recent_shape), axis=0)))
            stationary = (energy_std < 2.5 and shape_std < 0.060) or (shape_std < 0.035 and prob < 0.86)
        if not self.active and prob < 0.80 and (not vad or stationary):
            self.noise_floor = 0.95 * self.noise_floor + 0.05 * energy
        snr = energy - self.noise_floor
        candidate = bool((vad and prob >= self.config.model_threshold and snr >= self.config.min_snr_db)
                         or (prob >= 0.88 and snr >= self.config.min_snr_db + 4.0))
        if stationary and prob < 0.86:
            candidate = False
        self.ring.append((frame.copy(), candidate, prob, snr))
        started = False
        ended = False
        keep = False
        pre_roll: list[np.ndarray] = []
        if not self.active:
            self.start_count = self.start_count + 1 if candidate else max(0, self.start_count - 1)
            if self.start_count >= self.config.start_frames:
                self.active = True
                self.active_frames = 1
                self.end_count = 0
                started = True
                pre_roll = [x.copy() for x, cand, p, s in self.ring if cand or (p >= self.config.keep_threshold and s >= self.config.min_snr_db - 1.0)]
                keep = candidate or prob >= self.config.keep_threshold
        else:
            self.active_frames += 1
            keep = candidate or ((prob >= self.config.keep_threshold and snr >= self.config.min_snr_db - 1.0) and not stationary)
            self.end_count = 0 if keep else self.end_count + 1
            if self.end_count >= self.config.end_frames:
                ended = True
                self.active = False
                self.start_count = 0
                self.end_count = 0
                self.active_frames = 0
                keep = False
        self.index += 1
        return StreamingDecision(keep, self.active, started, ended, prob, snr, pre_roll)
