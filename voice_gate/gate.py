"""Stateful low-latency voice gate combining VAD, tiny model and hysteresis."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque

import numpy as np

from .features import frame_features, frame_rms_db
from .model import TinySpeechModel
from .vad import WebRtcVAD


@dataclass
class GateConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    vad_mode: int = 3
    model_threshold: float = 0.25
    keep_threshold: float = 0.20
    min_snr_db: float = 3.0
    start_frames: int = 3
    end_frames: int = 20
    pre_roll_ms: int = 200
    min_speech_ms: int = 240
    max_initial_silence_ms: int = 700
    noise_update_alpha: float = 0.05

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def pre_roll_frames(self) -> int:
        return max(1, self.pre_roll_ms // self.frame_ms)

    @property
    def min_speech_frames(self) -> int:
        return max(1, self.min_speech_ms // self.frame_ms)


@dataclass
class FrameTrace:
    index: int
    vad: bool
    model_prob: float
    energy_db: float
    snr_db: float
    candidate: bool
    kept: bool
    active: bool


@dataclass
class GateResult:
    output: np.ndarray
    keep_mask: np.ndarray
    traces: list[FrameTrace]
    segments: list[tuple[int, int]]
    sample_rate: int


class VoiceGate:
    def __init__(self, config: GateConfig | None = None, model: TinySpeechModel | None = None):
        self.config = config or GateConfig()
        if self.config.sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("unsupported sample rate")
        self.vad = WebRtcVAD(self.config.sample_rate, self.config.vad_mode)
        self.model = model

    def _model_prob(self, frame: np.ndarray) -> float:
        if self.model is None:
            return 1.0
        feat = frame_features(frame, self.config.sample_rate)[None, :]
        return float(self.model.predict_proba(feat)[0])

    def process(self, audio: np.ndarray) -> GateResult:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        fs = self.config.frame_samples
        n_frames = int(np.ceil(len(x) / fs))
        padded = np.pad(x, (0, n_frames * fs - len(x)))
        noise_floor = -45.0
        recent_energy: deque[float] = deque(maxlen=10)
        recent_shape: deque[np.ndarray] = deque(maxlen=10)
        active = False
        start_count = 0
        end_count = 0
        initial_silence = 0
        active_frames = 0
        ring: deque[tuple[int, np.ndarray, bool, float, float, float]] = deque(maxlen=self.config.pre_roll_frames)
        keep_mask = np.zeros(n_frames, dtype=bool)
        traces: list[FrameTrace] = []
        segments: list[tuple[int, int]] = []
        current_start: int | None = None

        for i in range(n_frames):
            frame = padded[i * fs:(i + 1) * fs]
            energy = frame_rms_db(frame)
            vad = self.vad.is_speech(frame)
            prob = self._model_prob(frame)
            recent_energy.append(energy)
            feat = frame_features(frame, self.config.sample_rate)
            recent_shape.append(feat[1:])
            # Estimate the floor from frames that look idle or stationary.
            # A stationary fan may trip WebRTC VAD, so VAD alone cannot gate adaptation.
            stationary = False
            if len(recent_energy) >= 8 and len(recent_shape) >= 8:
                energy_std = float(np.std(np.asarray(recent_energy)))
                shape_std = float(np.mean(np.std(np.stack(recent_shape), axis=0)))
                stationary = (energy_std < 1.2 and shape_std < 0.055) or (shape_std < 0.025 and prob < 0.86)
            if not active and prob < 0.80 and (not vad or stationary):
                noise_floor = (1 - self.config.noise_update_alpha) * noise_floor + self.config.noise_update_alpha * energy
            snr = energy - noise_floor
            candidate = bool((vad and prob >= self.config.model_threshold and snr >= self.config.min_snr_db)
                             or (prob >= 0.88 and snr >= self.config.min_snr_db + 4.0))
            if stationary and prob < 0.86:
                candidate = False

            ring.append((i, frame.copy(), candidate, prob, energy, snr))
            kept = False
            if not active:
                initial_silence += 1
                if candidate:
                    start_count += 1
                else:
                    start_count = max(0, start_count - 1)
                if start_count >= self.config.start_frames:
                    active = True
                    current_start = max(0, i - self.config.start_frames + 1)
                    active_frames = 0
                    end_count = 0
                    initial_silence = 0
                    # Keep only model/VAD-positive pre-roll frames to avoid leaking noise.
                    for j, _fr, cand, p, _e, _s in ring:
                        if cand or p >= self.config.keep_threshold:
                            keep_mask[j] = True
                    kept = candidate or prob >= self.config.keep_threshold
            else:
                active_frames += 1
                if candidate or ((prob >= self.config.keep_threshold and snr >= self.config.min_snr_db - 1.0) and not stationary):
                    kept = True
                    end_count = 0
                else:
                    end_count += 1
                keep_mask[i] = kept
                if end_count >= self.config.end_frames:
                    end_index = i - end_count + 1
                    if current_start is not None and active_frames - end_count >= self.config.min_speech_frames:
                        segments.append((current_start, max(current_start, end_index)))
                    # Remove trailing hangover frames from output mask.
                    keep_mask[max(0, end_index):i + 1] = False
                    active = False
                    current_start = None
                    start_count = 0
                    end_count = 0
                    active_frames = 0
                    initial_silence = 0

            if not active and initial_silence > self.config.max_initial_silence_ms // self.config.frame_ms:
                start_count = 0

            traces.append(FrameTrace(i, vad, prob, energy, snr, candidate, kept, active))

        if active and current_start is not None and active_frames >= self.config.min_speech_frames:
            segments.append((current_start, n_frames))

        output = padded.copy()
        for i in range(n_frames):
            if not keep_mask[i]:
                output[i * fs:(i + 1) * fs] = 0.0
        output = output[:len(x)]
        return GateResult(output, keep_mask[:n_frames], traces, segments, self.config.sample_rate)
