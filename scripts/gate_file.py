from __future__ import annotations

import argparse
from pathlib import Path
import soundfile as sf

from voice_gate import CompactSpeechModel, GateConfig, TinySpeechModel, VoiceGate
from voice_gate.denoise import spectral_subtract


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gate and optionally denoise a WAV file")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", default="models/compact_speech_model.joblib")
    parser.add_argument("--denoise", action="store_true")
    args = parser.parse_args(argv)
    x, sr = sf.read(args.input, always_2d=False)
    if Path(args.model).exists():
        model = CompactSpeechModel.load(args.model) if str(args.model).endswith(".joblib") else TinySpeechModel.load(args.model)
    else:
        model = None
    result = VoiceGate(GateConfig(sample_rate=sr), model).process(x)
    y = result.output
    if args.denoise:
        y = spectral_subtract(y, sr)
    sf.write(args.output, y, sr)
    print(f"segments={result.segments} wrote={args.output}")


if __name__ == "__main__":
    main()
