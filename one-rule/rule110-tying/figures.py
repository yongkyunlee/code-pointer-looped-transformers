"""Plot the four paired seed means at each strength and the shared-pair reference."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np


def plot(table, path):
    with table.open() as f:
        rows = list(csv.DictReader(f))
    seeds = [17, 29, 43, 71]
    strengths = sorted({float(r["arm"]) for r in rows if r["arm"] != "looped"})
    positive = np.array(strengths[1:])
    assert strengths[0] == 0 and len(positive) == 7
    looped = np.mean([float(r["horizon"]) for r in rows if r["rule"] == "looped"])
    offsets = [-.074, -.025, .025, .074]
    markers = ["o", "s", "^", "D"]
    colors = ["#19577c", "#a34819"]
    rules = ["last", "average"]
    fig, panels = plt.subplots(2, 2, figsize=(8.8, 6.2), sharey=True, width_ratios=[1, 7.6])
    fig.subplots_adjust(left=.096, right=.975, top=.83, bottom=.15, hspace=.36, wspace=.055)
    fig.suptitle("Rule 110 horizon after eight supervised steps", x=.095, y=.975,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.095, .904, "Each point averages the first-error step over the same 64 held-out rings.",
             fontsize=10, color="#394853")
    for (zero_ax, log_ax), rule, color, title in zip(panels, rules, colors,
            ["Repeat the last trained pair", "Repeat the mean of the eight trained pairs"], strict=True):
        points = {(float(r["arm"]), int(r["seed"])): float(r["horizon"])
                  for r in rows if r["rule"] == rule}
        zero_ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=6)
        for ax in (zero_ax, log_ax):
            ax.set_ylim(0, 77)
            ax.set_yticks([0, 8, 24, 40, 56, 72])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e0e5e7", linewidth=.7)
            ax.axhline(looped, color="#343f46", lw=1.25, ls=(0, (5, 3)))
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#a8b2b6")
            ax.tick_params(labelsize=9, length=3, color="#a8b2b6")
        log_ax.set_xscale("log")
        log_ax.set_xlim(positive[0]/1.42, positive[-1]*1.42)
        log_ax.xaxis.set_major_locator(FixedLocator(positive))
        log_ax.xaxis.set_major_formatter(LogFormatterMathtext())
        log_ax.xaxis.set_minor_locator(NullLocator())
        log_ax.spines["left"].set_visible(False)
        log_ax.tick_params(axis="y", left=False)
        zero_ax.set_xlim(-.5, .5)
        zero_ax.set_xticks([0], ["0"])
        for seed, offset, marker in zip(seeds, offsets, markers, strict=True):
            kw = dict(s=23, marker=marker, facecolors="white", edgecolors=color,
                      linewidth=1.1, alpha=.95, zorder=4)
            zero_ax.scatter([2.7*offset], [points[0., seed]], **kw)
            log_ax.scatter(positive*10**offset, [points[x, seed] for x in positive], **kw)
        means = [np.mean([points[x, s] for s in seeds]) for x in positive]
        log_ax.plot(positive, means, color=color, lw=2.2, zorder=3)
        zero_mean = np.mean([points[0., s] for s in seeds])
        zero_ax.plot([-.32, .32], [zero_mean]*2, color=color, lw=2.2, zorder=3)
    fig.supylabel("First wrong step, capped at 72", x=.018, y=.495, fontsize=11)
    fig.text(.53, .077, "Weight-sharing penalty λ", ha="center", fontsize=11)
    handles = [Line2D([], [], marker=m, linestyle="none", markerfacecolor="white",
                      markeredgecolor="#45545b", markersize=5, label=str(seed))
               for seed, m in zip(seeds, markers, strict=True)]
    handles += [Line2D([], [], color="#45545b", lw=2, label="Four-seed mean"),
                Line2D([], [], color="#343f46", lw=1.25, ls="--", label=f"Looped model ({looped:g})")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .004), ncol=6,
               frameon=False, fontsize=8.5, handletextpad=.55, columnspacing=1.6)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.table, args.output)
