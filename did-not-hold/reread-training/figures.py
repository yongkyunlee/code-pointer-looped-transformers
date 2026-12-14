"""Render the registered paired extrapolation outcomes and finite-growth curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = {"re-read": "#2a78d6", "carry-only": "#eb6834"}
MARKERS = {"carry-only": "s", "re-read": "o"}
PANELS = (("rule110", "Rule 110", "64-cell rings"),
          ("life", "Game of Life", "16 × 16 boards"),
          ("maze", "Mazes", "17 × 17 grids"))
INK, GRAY = "#213043", "#536377"


def canvas(title, subtitle):
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.8), layout=None)
    fig.subplots_adjust(left=.080, right=.975, top=.70, bottom=.21, wspace=.29)
    fig.text(.047, .94, title, fontsize=20, weight="bold", color=INK)
    fig.text(.048, .865, subtitle, fontsize=10.5, color=GRAY)
    for ax, (_, title, shape) in zip(axes, PANELS):
        ax.set_title(f"{title}  ·  {shape}", loc="left", fontsize=12, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, color="#b7c0ca")
    return fig, axes


def dumbbells(report, out):
    fig, axes = canvas("Extrapolation by training seed",
                       "Each line joins models trained on the same examples from identical initial weights.")
    for ax, (task, _, _) in zip(axes, PANELS):
        fits = report["tasks"][task]["fits"]
        for i, seed in enumerate(report["seeds"]):
            vals = {arm: fits[str(seed)][arm]["extrapolation"] for arm in COLORS}
            ax.plot(list(vals.values()), [i, i], color="#aebbc9", lw=2, zorder=1)
            for arm, value in vals.items():
                # The open square remains visible around the circle for exact ties.
                carry = arm == "carry-only"
                ax.scatter(value, i, s=104 if carry else 36, marker=MARKERS[arm],
                           facecolor="none" if carry else COLORS[arm], edgecolor=COLORS[arm],
                           linewidth=1.8 if carry else 1, zorder=3)
        ax.set_yticks(range(4), [str(s) for s in report["seeds"]])
        ax.set_ylim(3.55, -.55)
        ax.grid(axis="x", alpha=.22)
        if task == "rule110":
            ax.set_xlim(70.4, 72.1)
            ax.set_xticks([70.5, 71, 71.5, 72])
            ax.set_xlabel("Mean first wrong step (cap 72)")
        else:
            ax.set_xlim(-.035, 1.035)
            ax.set_xticks([0, .25, .5, .75, 1])
            if task == "life":
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_xlabel("Exact boards at generation 32")
            else:
                ax.set_xlabel("Mean path F1 at loop 16")
    axes[0].set_ylabel("Training seed")
    handles = [Line2D([], [], color=c, marker=MARKERS[a], markerfacecolor="none" if a == "carry-only" else c,
                      markeredgewidth=1.5, ls="", label=a.capitalize()) for a, c in reversed(COLORS.items())]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .015))
    fig.savefig(out / "horizons.png", dpi=175)
    plt.close(fig)


def growth_curves(report, out):
    fig, axes = canvas("Growth of a 0.1% state change",
                       "Each curve is one fit. A factor of 1 means the change has the same size as at injection.")
    all_curves = np.concatenate([np.array(arm["growth_curve"])
        for t in report["tasks"].values() for pair in t["fits"].values() for arm in pair.values()])
    nonzero = all_curves[all_curves > 0]
    has_zero = (all_curves == 0).any()
    bottom = np.floor(np.log10(nonzero.min())) - int(has_zero)
    top = np.ceil(np.log10(nonzero.max()))
    ticks = np.arange(bottom, top + 1, 1.0 if top-bottom < 8 else 2.)
    if 0 not in ticks:
        ticks = np.sort(np.append(ticks, 0.))
    for ax, (task, _, _) in zip(axes, PANELS):
        results = report["tasks"][task]
        steps = np.arange(1, results["final_step"] + 1)
        ax.axhline(1, color="#626c76", lw=1.1, zorder=1)
        ax.axvline(results["training_depth"], color="#9da8b4", ls="--", lw=1, zorder=1)
        for arm, color in reversed(COLORS.items()):
            for seed in report["seeds"]:
                vals = results["fits"][str(seed)][arm]["growth_curve"]
                ax.plot(steps, np.maximum(vals, 10.**bottom), color=color, lw=1.55, alpha=.77)
        ax.set_yscale("log")
        ax.set_ylim(10.**(bottom-.14), 10.**(top+.05))
        labels = ["0" if has_zero and t == bottom else ("1" if t == 0 else rf"$10^{{{int(t)}}}$") for t in ticks]
        ax.set_yticks(10.**ticks, labels)
        ax.minorticks_off()
        ax.grid(axis="y", alpha=.18)
        ax.set_xlim(1, steps[-1])
        ax.set_xticks({"rule110": [1, 8, 24, 48, 72], "life": [1, 8, 16, 24, 32],
                       "maze": [1, 4, 8, 12, 16]}[task])
        ax.set_xlabel("Loop")
    axes[0].set_ylabel("Growth factor (geometric mean)")
    handles = [Line2D([], [], color=c, lw=2, label=a.capitalize()) for a, c in reversed(COLORS.items())]
    handles.append(Line2D([], [], color="#9da8b4", lw=1, ls="--", label="Last trained loop"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .015))
    fig.savefig(out / "growth.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=HERE / "summary.json")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                         "axes.edgecolor": "#b7c0ca", "axes.titleweight": "bold", "xtick.color": GRAY,
                         "ytick.color": GRAY, "text.color": INK, "axes.labelpad": 8})
    report = json.loads(args.summary.read_text())
    dumbbells(report, args.out)
    growth_curves(report, args.out)
