from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voice_gate import CompactSpeechModel, GateConfig, VoiceGate


def load(path: Path, sr: int) -> np.ndarray:
    x, source_sr = sf.read(str(path), always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if source_sr != sr:
        x = resample_poly(x, sr, source_sr).astype(np.float32)
    return (x / max(1.0, float(np.max(np.abs(x))))).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-assets", default="assets/esc50-noise")
    parser.add_argument("--model", default="models/compact_speech_model.joblib")
    parser.add_argument("--output", default="reports/external_noise_evaluation.json")
    parser.add_argument("--strict", action="store_true", help="use 0.5/0.45 trigger thresholds")
    args = parser.parse_args(argv)
    model = CompactSpeechModel.load(args.model)
    cfg = GateConfig(model_threshold=0.50, keep_threshold=0.45) if args.strict else GateConfig()
    rows = []
    for path in sorted(Path(args.noise_assets).glob("*.wav")):
        x = load(path, cfg.sample_rate)
        result = VoiceGate(cfg, model).process(x)
        rows.append({
            "file": path.name,
            "kept_fraction": float(result.keep_mask.mean()),
            "noise_rejection": float(1.0 - result.keep_mask.mean()),
            "segments": len(result.segments),
        })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        rejections = [r["noise_rejection"] for r in rows]
        print(f"files={len(rows)} mean_rejection={np.mean(rejections):.4f} worst_rejection={min(rejections):.4f}")
        for r in rows:
            print(f"{r['file']}: rejection={r['noise_rejection']:.4f} segments={r['segments']}")


if __name__ == "__main__":
    main()
