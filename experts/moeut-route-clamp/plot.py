"""E1 figure: validation loss against pass count for each routing rule past MoEUT's trained depth.

Reads e1-summary.json (the Kaggle notebook's /kaggle/working output) beside this file.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LABELS = {"free": "Free routing", "hold9": "Hold pass 9", "cycle5-9": "Cycle passes 5-9",
          "replay1-9": "Replay passes 1-9", "random": "Random pass 1-9"}


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    s = json.loads((HERE / "e1-summary.json").read_text())
    names = [n for n in ("244M", "1040M") if n in s]
    fig, axes = plt.subplots(2, len(names), figsize=(5.4 * len(names), 7.2), sharex=True)
    for col, name in enumerate(names):
        top, bottom = axes[0, col], axes[1, col]
        for ax in (top, bottom):
            style(ax)
            ax.axvline(9, color=MUTED, linestyle="--", linewidth=1)
        for color, rule in zip(SERIES, LABELS):
            c = s[name]["curves"][rule]
            finite = [i for i, b in enumerate(c["bad"]) if b == 0]
            last = max(finite) + 1
            top.plot(range(1, last + 1), c["loss"][:last], color=color, linewidth=2, label=LABELS[rule])
            if last < len(c["loss"]):
                top.plot([last], [c["loss"][last - 1]], color=color, marker="x", markersize=7, markeredgewidth=2)
            bottom.plot(range(1, len(c["top1"]) + 1), [v * 100 for v in c["top1"]], color=color, linewidth=2)
        top.set_ylim(2, 7)
        top.text(9.4, 6.9, "trained depth (9)", color=MUTED, fontsize=8, va="top")
        top.set_title(f"MoEUT {name}", color=TEXT, fontsize=11, loc="left")
        bottom.set_xlabel("Pass", color=TEXT, fontsize=9)
    axes[0, 0].set_ylabel("Mean NLL (nats); x marks the last pass\nbefore any window turns nonfinite", color=TEXT, fontsize=9)
    axes[1, 0].set_ylabel("Top-1 next-token accuracy (%)\nnonfinite targets count as wrong", color=TEXT, fontsize=9)
    axes[0, -1].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "route-clamp-loss.png", dpi=160)


if __name__ == "__main__":
    main()
