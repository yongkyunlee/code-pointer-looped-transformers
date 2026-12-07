"""Draw the change in distance from the regular Llama by training depth, core against control.

Reads results/summary.json and writes results/weight-values.png (figure 06 in the post).

    python figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOOPED = ["llama4", "llama8", "llama16", "llama32"]
DEPTH = [4, 8, 16, 32]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]

BLUE, BLUE_L = "#2a78d6", "#d7e6f8"
PURPLE, PURPLE_L = "#7b5cc4", "#e6defa"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.facecolor": "#ffffff",
})

distance = json.loads((RESULTS / "summary.json").read_text())["distance"]


def change(group, t):
    """Percent change of the median relative distance from the 4-loop checkpoint."""
    v = [distance[n][t][group] for n in LOOPED]
    return [100 * (x / v[0] - 1) for x in v]


fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.axhline(0, color=AXIS, lw=1)
for t in TYPES:
    ax.plot(DEPTH, change("core_median", t), color=BLUE_L, lw=1.2, zorder=1)
    ax.plot(DEPTH, change("control_median", t), color=PURPLE_L, lw=1.2, zorder=1)
for group, color, label in [("core_median", BLUE, "shared core"),
                            ("control_median", PURPLE, "prelude and coda (control)")]:
    y = change(group, "pooled")
    ax.plot(DEPTH, y, "-o", color=color, lw=2.4, zorder=3, label=label)
    ax.annotate(f"{y[-1]:+.1f}%", (DEPTH[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                va="center", color=color, fontsize=11, fontweight="bold")
ax.text(DEPTH[-1] * 1.04, 2.4, "thin lines:\none per\nmatrix type", color=MUTED, fontsize=9, va="center")
ax.set_xscale("log", base=2)
ax.set_xticks(DEPTH, [str(d) for d in DEPTH])
ax.set_xlim(3.4, 52)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
ax.set_xlabel("Mean loops in training")
ax.set_ylabel("Distance from the regular layer,\nchange since the 4-loop checkpoint")
ax.legend(frameon=False, loc="upper left", fontsize=10.5)
ax.grid(axis="y", color=GRID)
fig.tight_layout()
fig.savefig(RESULTS / "weight-values.png", dpi=200)
print("wrote results/weight-values.png")
