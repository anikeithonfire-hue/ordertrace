"""Recreate the README figure from the benchmark JSON."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from signals import FS, N, simulate

root = Path(__file__).parent
data = json.loads((root / "report.json").read_text())
ink, grid = "#e5eef7", "#253748"
colors = ["#8aa4c2", "#45dcc3", "#ffba74"]
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="#0a1726")
fig.subplots_adjust(left=0.065, right=0.98, bottom=0.18, top=0.70, wspace=0.21)
fig.text(
    0.06,
    0.88,
    "OrderTrace    /    Vibration under changing speed",
    fontsize=18,
    weight="bold",
)
fig.text(
    0.06,
    0.79,
    "SYNTHETIC BENCHMARK      •      2 kHz class accelerometer      /      480 windows per condition",
    color=colors[0],
)
for ax in (left, right):
    ax.set_facecolor("#0a1726")
    ax.grid(axis="y", color=grid)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
for j, rpm in enumerate((1200, 2100)):
    x = simulate(np.random.default_rng(8), rpm, 2)
    amp = np.abs(np.fft.rfft(x * np.hanning(N))) * 4 / N
    left.plot(
        np.fft.rfftfreq(N, 1 / FS), amp, color=colors[j + 1], label=f"{rpm} rpm", lw=1.6
    )
left.set(
    xlim=(0, 115), ylim=(0, 0.7), xlabel="Frequency (Hz)", ylabel="Amplitude (a.u.)"
)
left.legend(frameon=False, loc="upper right")
for j, (name, row) in enumerate(data.items()):
    bars = right.bar(
        np.arange(3) + (j - 1) * 0.26,
        [r["macro_f1"] for r in row.values()],
        width=0.235,
        label=name,
        color=colors[j],
    )
    right.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
right.set_xticks(range(3), list(row), fontsize=9)
right.set(ylim=(0, 1.25), yticks=[0, 0.25, 0.5, 0.75, 1], ylabel="Macro-F1")
right.legend(ncols=3, frameon=False, fontsize=9, loc="upper center", columnspacing=1)
fig.savefig(root / "benchmark.png", dpi=150)
