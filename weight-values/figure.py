"""Draw the change in distance from the regular Llama by training depth, core against control.

Reads results/summary.json and writes results/weight-values.png. Post figure 05
plots the distances themselves and is drawn by figures/post-figures/primer_figures.py.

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

BLUE = "#2a78d6"
PURPLE = "#7b5cc4"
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
for group, color, label in [("core_median", BLUE, "looped core"),
                            ("control_median", PURPLE, "prelude and coda (control)")]:
    y = change(group, "pooled")
    ax.plot(DEPTH, y, "-o", color=color, lw=2.6, zorder=3, label=label)
    ax.annotate(f"{y[-1]:+.1f}%", (DEPTH[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                va="center", color=color, fontsize=11, fontweight="bold")
ax.set_xscale("log", base=2)
ax.set_xticks(DEPTH, [str(d) for d in DEPTH])
ax.set_xlim(3.4, 52)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
ax.set_xlabel("Average loops per training batch", fontsize=12.5, color=INK)
ax.set_ylabel("Change in distance from regular Llama", fontsize=12.5, color=INK)
ax.legend(frameon=False, loc="upper left", fontsize=10.5)
ax.grid(axis="y", color=GRID)
fig.tight_layout()
fig.savefig(RESULTS / "weight-values.png", dpi=200)
print("wrote results/weight-values.png")
