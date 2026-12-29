from pathlib import Path
import numpy as np

from scripts.common import load_mono
from voice_gate.gate import GateConfig, VoiceGate
from voice_gate.model import TinySpeechModel


def test_gate_returns_shape_and_traces():
    path = Path("assets/testing_routine.wav")
    x = load_mono(path, 16000)
    result = VoiceGate(GateConfig()).process(x)
    assert result.output.shape == x.shape
    assert len(result.traces) == len(result.keep_mask)


def test_model_save_load_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(size=(50, 10)).astype("float32")
    y = np.array([0, 1] * 25)
    model = TinySpeechModel().fit(X, y)
    p = tmp_path / "m.json"
    model.save(p)
    restored = TinySpeechModel.load(p)
    assert np.allclose(model.predict_proba(X), restored.predict_proba(X), atol=1e-5)


def test_streaming_gate_accepts_fixed_frames():
    from voice_gate.streaming import StreamingVoiceGate
    x = load_mono(Path("assets/testing_routine.wav"), 16000)
    gate = StreamingVoiceGate(GateConfig())
    decisions = [gate.push(x[i:i + 320]) for i in range(0, 320 * 10, 320)]
    assert len(decisions) == 10
    assert all(d.pre_roll == [] or isinstance(d.pre_roll, list) for d in decisions)


def test_compact_model_rejects_stationary_noise():
    from voice_gate.compact_model import CompactSpeechModel
    from voice_gate.noise import synthesize
    model = CompactSpeechModel.load("models/compact_speech_model.joblib")
    for kind in ("fan", "pink", "hum"):
        x = synthesize(kind, 2.0, 16000, seed=11)
        result = VoiceGate(GateConfig(), model).process(x)
        assert result.keep_mask.mean() < 0.15, (kind, result.keep_mask.mean())
