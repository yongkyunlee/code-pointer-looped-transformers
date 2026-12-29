"""Draw the attention view from summary.json. Usage: python figure.py [LOOPED_KEY REGULAR_KEY]"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TEAL, AMBER, RUST, INK, MUTED, GRID = "#12645f", "#a5730f", "#a83e21", "#1b2a28", "#5d6b67", "#dddddd"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    return plt, LinearSegmentedColormap.from_list("teal", ["#f7f5ef", TEAL])


def attention_panel(ax, grid, unit, cmap, title, fs):
    """Heatmap sized for the post: numbered axes, the due line outlined and labeled with its share."""
    from matplotlib.patches import Rectangle
    grid = np.array(grid)
    rows, cols = grid.shape
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for k in range(rows):
        c = min(k, cols - 1)
        ax.add_patch(Rectangle((c - .5, k - .5), 1, 1, fill=False, ec=RUST, lw=1.6))
        v = grid[k, c]
        ax.text(c, k, f"{100 * v:.0f}", ha="center", va="center", fontsize=fs - 2, fontweight="bold",
                color="white" if v > .5 else INK)
    ax.set_xticks(range(cols), [str(i + 1) for i in range(cols)], fontsize=fs - 2)
    ax.set_yticks(range(rows), [str(i + 1) for i in range(rows)], fontsize=fs - 2)
    ax.set_xlabel("Chain line, in hop order", fontsize=fs - 1)
    ax.set_ylabel(unit, fontsize=fs - 1)
    ax.set_title(title, fontsize=fs + 1, pad=8, loc="left")
    ax.tick_params(length=0)


def attention_figure(s, lk, rk, plt, cmap):
    from matplotlib.patches import Patch
    fs = 13
    fig = plt.figure(figsize=(9, 10.4))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1.15), hspace=.42, wspace=.28)
    attention_panel(fig.add_subplot(gs[0, 0]), s[lk]["attention8"]["grid"], "Loop", cmap,
                    "Looped: 1 layer run 8 times", fs)
    attention_panel(fig.add_subplot(gs[0, 1]), s[rk]["attention8"]["grid"], "Layer", cmap,
                    "Regular: 8 separate layers", fs)
    long = fig.add_subplot(gs[1, :])
    attention_panel(long, s[lk]["attention16"]["grid"], "Loop", cmap,
                    "Looped, on 16-hop chains (trained on 8)", fs)
    long.axhline(7.5, color=AMBER, lw=2, ls="--")
    long.text(15.4, 7.3, "last trained loop", ha="right", va="bottom", fontsize=fs - 2, color=AMBER)
    handles = [Patch(fc="none", ec=RUST, lw=1.6, label="Line due at this step (number = % of attention)")]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=fs - 2,
               bbox_to_anchor=(.5, .015))
    fig.suptitle("Attention from the question onto each line of its chain (best head per row)", fontsize=fs,
                 color=INK, y=.95)
    fig.savefig(HERE / "tracing-attention.png", dpi=170, bbox_inches="tight")


def main():
    s = json.loads((HERE / "summary.json").read_text())
    lk = sys.argv[1] if len(sys.argv) > 1 else "17-16384-looped"
    rk = sys.argv[2] if len(sys.argv) > 2 else "17-262144-regular"
    plt, cmap = setup()
    attention_figure(s, lk, rk, plt, cmap)


if __name__ == "__main__":
    main()
