"""Synthetic rotating machinery and two representations of the same accelerometer data."""

import numpy as np

FS = 2048
N = 4096
LABELS = ("nominal", "imbalance-like", "misalignment-like", "looseness-like")
# Relative levels of orders 1, 2, 3, 4 and 0.5. These are simulation assumptions.
LEVELS = np.array(
    [
        [0.28, 0.10, 0.06, 0.03, 0.025],
        [1.05, 0.13, 0.08, 0.05, 0.035],
        [0.62, 0.67, 0.20, 0.06, 0.04],
        [0.58, 0.29, 0.28, 0.19, 0.16],
    ]
)
ORDERS = np.array([1.0, 2.0, 3.0, 4.0, 0.5])


def simulate(rng, rpm, label, gain=1.0, tilt=0.0, noise=0.25):
    """Two seconds at approximately constant speed. Units are arbitrary."""
    t = np.arange(N) / FS
    phase = 2 * np.pi * rpm / 60 * t + 0.05 * np.sin(2 * np.pi * 1.2 * t)
    levels = LEVELS[label] * rng.lognormal(0, 0.35, len(ORDERS))
    levels *= gain * ORDERS**tilt
    waves = np.sin(ORDERS[:, None] * phase + rng.uniform(0, 2 * np.pi, (5, 1)))
    background = 0.07 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 6))
    return levels @ waves + background + rng.normal(0, noise, N)


def dataset(seed, rigs, speed_range, repeats=20, noise=0.25, jitter=0.0):
    """Each rig has a persistent sensor response shared by all its recordings."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(rigs):
        gain, tilt = rng.uniform(0.65, 1.4), rng.uniform(-0.35, 0.35)
        for label in range(len(LABELS)):
            for _ in range(repeats):
                rpm = rng.uniform(*speed_range)
                rows.append(
                    (
                        simulate(
                            rng,
                            rpm,
                            label,
                            gain,
                            tilt,
                            rng.uniform(*noise) if isinstance(noise, tuple) else noise,
                        ),
                        rpm * (1 + rng.uniform(-jitter, jitter)),
                        label,
                    )
                )
    return tuple(np.asarray(col) for col in zip(*rows))


def features(waves, rpm, normalize=True):
    """Peak amplitude in 48 contiguous bands. Normalized bands span 0.0625 to 6.0625 orders."""
    x = np.atleast_2d(np.asarray(waves, dtype=float))
    speeds = np.atleast_1d(np.asarray(rpm, dtype=float))
    if x.shape != (len(speeds), N) or not np.isfinite(x).all():
        raise ValueError(f"Expected one finite {N}-sample waveform per RPM")
    if np.any(np.all(x == x[:, :1], axis=1)):
        raise ValueError("Flat signal: each recording must contain varying samples")
    if not np.isfinite(speeds).all() or np.any((speeds < 600) | (speeds > 3000)):
        raise ValueError("Expected RPM in [600, 3000]")
    window = np.hanning(N)
    spectrum = np.abs(np.fft.rfft((x - x.mean(1, keepdims=True)) * window))
    spectrum *= 2 / window.sum()
    edges = np.linspace(0, 6, 49) + 1 / 16
    scale = speeds / 60 if normalize else np.full(len(x), 50.0)
    bins = np.ceil(np.outer(scale, edges) * N / FS).astype(int)
    peaks = [
        np.maximum.reduceat(row[: b[-1]], b[:-1]) for row, b in zip(spectrum, bins)
    ]
    return np.log1p(10 * np.array(peaks))
