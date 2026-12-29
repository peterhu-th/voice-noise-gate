from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from scripts.common import load_mono, frames
from voice_gate.features import frame_features
from voice_gate.gate import GateConfig, VoiceGate
from voice_gate.model import TinySpeechModel
from voice_gate.compact_model import CompactSpeechModel
from voice_gate.noise import synthesize, mix_at_snr
from voice_gate.vad import WebRtcVAD


def frame_labels(clean: np.ndarray, sr: int, frame_ms: int = 20) -> np.ndarray:
    fs = sr * frame_ms // 1000
    vad = WebRtcVAD(sr, mode=1)
    return np.asarray([vad.is_speech(f) for f in frames(clean, fs)], dtype=bool)


def evaluate_combo(gate: VoiceGate, signal: np.ndarray, labels: np.ndarray):
    result = gate.process(signal)
    m = min(len(labels), len(result.keep_mask))
    truth = labels[:m]
    pred = result.keep_mask[:m]
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth)); tn = int(np.sum(~pred & ~truth))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / max(1, tp + fn),
        "noise_rejection": tn / max(1, tn + fp),
        "precision": tp / max(1, tp + fp),
        "segments": len(result.segments),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/compact_speech_model.joblib")
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--output", default="reports/evaluation.json")
    args = parser.parse_args(argv)
    sr = 16000
    model = CompactSpeechModel.load(args.model) if str(args.model).endswith(".joblib") else TinySpeechModel.load(args.model)
    paths = sorted(Path(args.assets).glob("*.wav"))
    noise_kinds = ["white", "pink", "brown", "hum", "fan", "clicks", "knocks", "music"]
    snrs = [-5, 0, 5, 10, 20]
    rows = []
    for pi, path in enumerate(paths):
        clean = load_mono(path, sr)
        labels = frame_labels(clean, sr)
        for ni, kind in enumerate(noise_kinds):
            noise = synthesize(kind, len(clean) / sr, sr, 7000 + pi * 100 + ni)
            # Noise-only false-trigger test uses six seconds of noise and no clean speech.
            noise_only = np.tile(noise, 2)[: len(clean)]
            noise_labels = np.zeros(len(frames(noise_only, sr * 20 // 1000)), dtype=bool)
            gate = VoiceGate(GateConfig(), model)
            row = evaluate_combo(gate, noise_only, noise_labels)
            rows.append({"speech_file": path.name, "noise": kind, "snr_db": None, **row})
            for snr in snrs:
                mixed = mix_at_snr(clean, noise, snr)
                gate = VoiceGate(GateConfig(), model)
                row = evaluate_combo(gate, mixed, labels)
                rows.append({"speech_file": path.name, "noise": kind, "snr_db": snr, **row})
    # A non-target speaker is a hard case for generic VAD. Measure it explicitly.
    if len(paths) >= 2:
        target = load_mono(paths[0], sr)
        other = load_mono(paths[1], sr)
        labels = frame_labels(target, sr)
        for snr in (0, 10):
            mixed = mix_at_snr(target, other, snr)
            gate = VoiceGate(GateConfig(), model)
            row = evaluate_combo(gate, mixed, labels)
            rows.append({"speech_file": paths[0].name, "noise": "other_voice", "snr_db": snr, **row})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    noise_rows = [r for r in rows if r["snr_db"] is None]
    mix_rows = [r for r in rows if r["snr_db"] is not None and r["noise"] != "other_voice"]
    other_rows = [r for r in rows if r["noise"] == "other_voice"]
    def mean(key, rows): return float(np.mean([r[key] for r in rows]))
    print("Noise-only")
    print(f"  rejection={mean('noise_rejection', noise_rows):.4f} false_precision={mean('precision', noise_rows):.4f} segments={mean('segments', noise_rows):.2f}")
    print("Speech+noise")
    print(f"  recall={mean('recall', mix_rows):.4f} precision={mean('precision', mix_rows):.4f} rejection={mean('noise_rejection', mix_rows):.4f}")
    for snr in snrs:
        subset = [r for r in mix_rows if r['snr_db'] == snr]
        print(f"  snr={snr:>3}dB recall={mean('recall', subset):.4f} precision={mean('precision', subset):.4f}")
    if other_rows:
        print("Non-target voice")
        for snr in (0, 10):
            subset = [r for r in other_rows if r['snr_db'] == snr]
            print(f"  snr={snr:>3}dB recall={mean('recall', subset):.4f} precision={mean('precision', subset):.4f} noise_rejection={mean('noise_rejection', subset):.4f}")


if __name__ == "__main__":
    main()
