"""Fit on low speeds, compare on unseen rigs at higher speeds, export portable weights."""

import json
from pathlib import Path

from signals import LABELS, dataset, features
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def export(model):
    scaler, net = model.steps[0][1], model.steps[1][1]
    return {
        "labels": LABELS,
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "layers": [
            {"weight": w.tolist(), "bias": b.tolist()}
            for w, b in zip(net.coefs_, net.intercepts_)
        ],
    }


@threadpool_limits.wrap(limits=1)
def main():
    train_x, train_rpm, y = dataset(
        41, 24, (900, 1650), repeats=30, noise=(0.12, 0.90), jitter=0.035
    )
    cases = {
        "Higher speed": dataset(172, 6, (1800, 2400)),
        "Heavy noise": dataset(173, 6, (1800, 2400), noise=0.85),
    }
    x, rpm, labels = cases["Higher speed"]
    cases["RPM bias +8%"] = x, rpm * 1.08, labels
    scores = {}
    for name, normalized in [
        ("Hz / linear", False),
        ("Order / linear", True),
        ("Order / MLP", True),
    ]:
        clf = (
            MLPClassifier(
                hidden_layer_sizes=(48, 24, 12),
                max_iter=400,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=7,
            )
            if name.endswith("MLP")
            else LogisticRegression(max_iter=1000)
        )
        pipeline = make_pipeline(StandardScaler(), clf)
        pipeline.fit(features(train_x, train_rpm, normalized), y)
        scores[name] = {}
        for case, (waves, speed, actual) in cases.items():
            predicted = pipeline.predict(features(waves, speed, normalized))
            scores[name][case] = {
                "macro_f1": round(f1_score(actual, predicted, average="macro"), 4),
                "matrix": confusion_matrix(actual, predicted).tolist(),
            }
            print(name, case, scores[name][case]["macro_f1"])
        if name.endswith("MLP"):
            (ROOT / "model.json").write_text(json.dumps(export(pipeline)) + "\n")
    (ROOT / "report.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
