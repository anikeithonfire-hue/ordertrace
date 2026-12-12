import json
import unittest
from io import StringIO
from pathlib import Path

import numpy as np
from predict import load_recording, predict
from signals import FS, N, dataset, features
from sklearn.metrics import confusion_matrix


class OrderTests(unittest.TestCase):
    def test_synchronous_peak_stays_at_order_two(self):
        t = np.arange(N) / FS
        for speed in [600, 1200, 2100, 3000]:
            wave = np.sin(2 * np.pi * speed / 60 * 2 * t)
            self.assertEqual(features(wave, speed).argmax(), 15)

    def test_invalid_input(self):
        for wave, rpm in [
            (np.zeros(40), 1200),
            (np.full(N, np.nan), 800),
            (np.zeros(N), 0),
            (np.zeros(N), float("inf")),
        ]:
            with self.assertRaises(ValueError):
                features(wave, rpm)

    def test_portable_inference_reproduces_report(self):
        x, rpm, y = dataset(172, 6, (1800, 2400))
        scores = predict(x, rpm)
        np.testing.assert_allclose(scores.sum(1), 1)
        report = json.loads(Path(__file__).with_name("report.json").read_text())
        self.assertEqual(
            confusion_matrix(y, scores.argmax(1)).tolist(),
            report["Order / MLP"]["Higher speed"]["matrix"],
        )

    def test_flat_recordings_cannot_be_reported_as_nominal(self):
        for level in (0, 1.2, -8):
            with self.assertRaisesRegex(ValueError, "Flat signal"):
                predict(np.full(N, level), 1200)
        mixed = np.vstack([np.arange(N), np.zeros(N)])
        with self.assertRaisesRegex(ValueError, "Flat signal"):
            predict(mixed, [1200, 1300])

    def test_csv_sample_orientation(self):
        values = [str(i) for i in range(N)]
        np.testing.assert_array_equal(
            load_recording(StringIO("\n".join(values))), np.arange(N)
        )
        with self.assertRaisesRegex(ValueError, "one column"):
            load_recording(StringIO(",".join(values)))

    def test_dc_offset(self):
        x = np.random.default_rng(4).normal(size=N)
        np.testing.assert_allclose(features(x, 900), features(x + 6, 900))
