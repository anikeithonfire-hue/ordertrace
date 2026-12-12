"""NumPy inference with no pickled objects or training dependencies."""

import argparse
import json
from pathlib import Path

import numpy as np
from signals import LABELS, N, features, simulate


def load_recording(source):
    """Preserve row and column dimensions before accepting the sample vector."""
    data = np.loadtxt(source, delimiter=",", ndmin=2, comments=None)
    if data.shape != (N, 1):
        raise ValueError(f"expected {N} rows and one column, got {data.shape}")
    return data[:, 0]


def predict(wave, rpm, model=None):
    if model is None:
        model = json.loads(Path(__file__).with_name("model.json").read_text())
    z = (features(wave, rpm) - model["center"]) / model["scale"]
    for i, layer in enumerate(model["layers"]):
        z = z @ layer["weight"] + layer["bias"]
        if i < len(model["layers"]) - 1:
            z = np.maximum(z, 0)
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", choices=LABELS)
    src.add_argument(
        "--csv", type=Path, help="4096 rows, one numeric column, no header"
    )
    parser.add_argument("--rpm", type=float, required=True)
    args = parser.parse_args()
    try:
        wave = (
            load_recording(args.csv)
            if args.csv
            else simulate(np.random.default_rng(21), args.rpm, LABELS.index(args.demo))
        )
        scores = predict(wave, args.rpm)[0]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for label, score in zip(LABELS, scores):
        print(f"{label:20s} {score:.4f}")
    print(
        "Synthetic model scores only. No field validation or probability calibration."
    )
