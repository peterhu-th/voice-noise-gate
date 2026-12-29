from __future__ import annotations

import argparse
from pathlib import Path
from sklearn.metrics import classification_report, roc_auc_score
from voice_gate.compact_model import CompactSpeechModel

from scripts.common import make_training_data
from voice_gate.model import TinySpeechModel


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--output", default="models/compact_speech_model.joblib")
    parser.add_argument("--noise-assets", default="assets/esc50-noise")
    parser.add_argument("--kind", choices=["tree", "logistic"], default="tree")
    parser.add_argument("--positive-weight", type=float, default=2.0)
    args = parser.parse_args(argv)
    paths = sorted(Path(args.assets).glob("*.wav"))
    if not paths:
        raise SystemExit("No .wav assets found")
    noise_paths = sorted(Path(args.noise_assets).glob("*") if Path(args.noise_assets).exists() else [])
    X, y = make_training_data(paths, noise_paths=noise_paths)
    print(f"real_noise_assets={len(noise_paths)}")
    split = int(len(y) * 0.8)
    model = (CompactSpeechModel() if args.kind == "tree" else TinySpeechModel()).fit(X[:split], y[:split], **({"positive_weight": args.positive_weight} if args.kind == "tree" else {}))
    p = model.predict_proba(X[split:])
    print(f"samples={len(y)} positive={int(y.sum())} negative={int((1-y).sum())}")
    print(f"validation_auc={roc_auc_score(y[split:], p):.4f}")
    print(classification_report(y[split:], p >= 0.5, digits=4))
    model.save(args.output)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
