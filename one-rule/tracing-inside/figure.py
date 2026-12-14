"""Draw the four views from summary.json. Usage: python figure.py [LOOPED_KEY REGULAR_KEY]"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TEAL, PLUM, AMBER, RUST, INK, MUTED, GRID = "#12645f", "#7a3b69", "#a5730f", "#a83e21", "#1b2a28", "#5d6b67", "#dddddd"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    return plt, LinearSegmentedColormap.from_list("teal", ["#f7f5ef", TEAL])


def heat(ax, grid, unit, cmap, title, due=True, vmax=1):
    grid = np.array(grid)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    rows, cols = grid.shape
    if due:
        for k in range(rows):
            c = min(k, cols - 1)
            ax.add_patch(__import__("matplotlib").patches.Rectangle((c - .5, k - .5), 1, 1, fill=False, ec=RUST, lw=1.2))
    step = 1 if cols <= 8 else 2
    ax.set_xticks(range(0, cols, step), [str(i + 1) for i in range(0, cols, step)], fontsize=8)
    ax.set_yticks(range(0, rows, step), [f"{unit} {i + 1}" for i in range(0, rows, step)], fontsize=8)
    ax.set_xlabel("Line of the queried chain, in hop order", fontsize=9)
    ax.set_title(title, fontsize=11, pad=8)
    ax.tick_params(length=0)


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


def probe_figure(s, lk, rk, plt, cmap):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(wspace=.3))
    for ax, k, unit in ((axes[0], lk, "Loop"), (axes[1], rk, "Layer")):
        acc = np.array(s[k]["probes"]["acc"])
        ax.imshow(acc, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for (r, c), v in np.ndenumerate(acc):
            ax.text(c, r, f"{100 * v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > .6 else INK)
        ax.set_xticks(range(acc.shape[1]), [str(d) for d in s[k]["probes"]["distances"]], fontsize=8)
        ax.set_yticks(range(acc.shape[0]), ["Input"] + [f"{unit} {i}" for i in range(1, acc.shape[0])], fontsize=8)
        ax.set_xlabel("Hops down the line's own chain", fontsize=9)
        ax.set_title(f"{s[k]['arm'].capitalize()}, {s[k]['size']:,} programs", fontsize=11)
        ax.tick_params(length=0)
    fig.suptitle("Can a linear probe read, from each line's state, the node d hops down its chain? (% of lines)",
                 fontsize=12, color=INK, y=1.02)
    fig.savefig(HERE / "tracing-line-probes.png", dpi=170, bbox_inches="tight")


def patch_figure(s, lk, rk, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, gridspec_kw=dict(wspace=.08))
    colors = {"2": AMBER, "4": TEAL, "6": PLUM, "8": RUST}
    for ax, k, unit in ((axes[0], lk, "loop"), (axes[1], rk, "layer")):
        for j, c in colors.items():
            y = 100 * np.array(s[k]["patching"][j]["follows_after_patch_at"])
            ax.plot(range(len(y)), y, color=c, lw=2, marker="o", ms=3.5, label=f"edit at hop {j}")
            ax.axvline(int(j) - .5, color=c, lw=.8, ls=":")
        ax.set_xticks(range(9), ["input"] + [str(i) for i in range(1, 9)], fontsize=8)
        ax.set_xlabel(f"Edited line's state copied in after {unit}", fontsize=9)
        ax.set_title(f"{s[k]['arm'].capitalize()}, {s[k]['size']:,} programs", fontsize=11)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Answers that follow the edit (%)", fontsize=9)
    axes[0].set_ylim(-3, 103)
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Copying one edited line into the run: when does the answer still change?", fontsize=12, color=INK,
                 y=1.02)
    fig.savefig(HERE / "tracing-patching.png", dpi=170, bbox_inches="tight")


def long_figure(s, lk, rk, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, gridspec_kw=dict(wspace=.08))
    cmap = plt.get_cmap("viridis")
    for ax, k, unit in ((axes[0], lk, "Loop"), (axes[1], rk, "Layer (9 to 16 repeat layer 8)")):
        for i, h in enumerate(range(9, 17)):
            y = 100 * np.array(s[k]["long"][str(h)]["per_loop"])
            ax.plot(range(1, 17), y, color=cmap(i / 8), lw=1.6, label=f"{h} hops")
        ax.axvspan(.5, 8.5, color=GRID, alpha=.35, lw=0)
        ax.text(4.5, 101, "trained loops", ha="center", fontsize=8, color=MUTED)
        ax.set_xticks(range(1, 17, 1), [str(i) for i in range(1, 17)], fontsize=7)
        ax.set_xlabel(unit, fontsize=9)
        ax.set_title(f"{s[k]['arm'].capitalize()}, {s[k]['size']:,} programs", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Readout on the right node (%)", fontsize=9)
    axes[0].set_ylim(0, 108)
    axes[1].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.suptitle("Chains longer than training: where the readout leaves the chain", fontsize=12, color=INK, y=1.02)
    fig.savefig(HERE / "tracing-long.png", dpi=170, bbox_inches="tight")


def main():
    s = json.loads((HERE / "summary.json").read_text())
    lk = sys.argv[1] if len(sys.argv) > 1 else "17-16384-looped"
    rk = sys.argv[2] if len(sys.argv) > 2 else "17-262144-regular"
    plt, cmap = setup()
    attention_figure(s, lk, rk, plt, cmap)
    probe_figure(s, lk, rk, plt, cmap)
    patch_figure(s, lk, rk, plt)
    long_figure(s, lk, rk, plt)


if __name__ == "__main__":
    main()
