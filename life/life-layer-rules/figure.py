"""Draw the per-layer rule tables and the layer-swap matrices from summary.json."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAL, RUST, INK, MUTED, GRID = "#12645f", "#a83e21", "#1b2a28", "#5d6b67", "#dddddd"
MIN_CELLS = 20
LIFE = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], float)


def name(seed, size, arm):
    return f"{seed}-{size}-{arm}-16384-0.002"


def table(fit):
    rows = [LIFE]
    for layer in fit["layers"]:
        cells = np.array(layer["case_cells"], float)
        alive = np.array(layer["case_alive"], float)
        rows.append(np.where(cells >= MIN_CELLS, alive / np.maximum(cells, 1), np.nan))
    return np.array(rows)


def rule_figure(fits, path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cmap = LinearSegmentedColormap.from_list("teal", ["#f7f5ef", TEAL])
    cmap.set_bad("#d8d8d8")
    panels = [("Regular, 64 training boards", name(seed, 64, "regular_every"), "Layer"),
              ("Regular, 4 training boards", name(seed, 4, "regular_every"), "Layer"),
              ("Looped, 4 training boards", name(seed, 4, "tied_every"), "Loop")]
    fig = plt.figure(figsize=(13.2, 8.6))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=.42, wspace=.12,
                            left=.075, right=.93, top=.86, bottom=.08)
    for col, (title, key, unit) in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        data = table(fits[key])
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.axhline(.5, color=INK, lw=1.6)
        ax.axvline(8.5, color="white", lw=3)
        ax.set_xticks(range(18), [str(i % 9) for i in range(18)], fontsize=8)
        ax.set_yticks(range(9), ["Life rule"] + [f"{unit} {i}" for i in range(1, 9)] if col == 0 or unit != "Layer"
                      else [""] * 9, fontsize=9)
        if col == 1:
            ax.set_yticks(range(9), [""] * 9)
        if col == 2:
            ax.set_yticks(range(9), ["Life rule"] + [f"Loop {i}" for i in range(1, 9)], fontsize=9)
            ax.yaxis.tick_right()
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=12, color=INK, pad=22)
        ax.text(4, -.95, "dead cell", ha="center", va="bottom", fontsize=9, color=MUTED)
        ax.text(13, -.95, "live cell", ha="center", va="bottom", fontsize=9, color=MUTED)
        ax.set_xlabel("Live neighbors", fontsize=9, color=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.5, .955, "Each regular layer learned its own copy of the Life rule", ha="center",
             fontsize=16, color=INK)
    fig.text(.5, .918, f"Seed {seed}. Color: share of cells the layer predicts alive, by the cell's state and live "
             f"neighbors. Gray: fewer than {MIN_CELLS} cells.", ha="center", fontsize=10, color=MUTED)

    ax = fig.add_subplot(grid[1, :])
    x = np.arange(1, 9)
    for arm, color in (("regular_every", RUST), ("tied_every", TEAL)):
        for s in (17, 29, 43, 71):
            layers = fits[name(s, 4, arm)]["layers"]
            err = [100 * (1 - l["correct_cells"] / max(l["eligible_cells"], 1)) for l in layers]
            ax.plot(x, err, color=color, lw=2, marker="o", ms=5, alpha=.9)
            if arm == "regular_every":
                peak = int(np.argmax(err))
                ax.annotate(f"seed {s}", (x[peak], err[peak]), textcoords="offset points",
                            xytext=(8, {29: 6, 71: -9, 43: -10}.get(s, 2)), fontsize=8.5, color=MUTED)
    ax.set(xticks=x, xlim=(.7, 8.6), ylim=(-1, 31))
    ax.set_xlabel("Layer (regular) or loop (looped)", fontsize=10)
    ax.set_ylabel("Cells that break the rule (%)", fontsize=10)
    ax.set_title("4 training boards, all four seeds. Errors counted only where the previous readout was correct "
                 "on the cell and its 8 neighbors.", fontsize=10, color=MUTED, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.legend(handles=[Line2D([], [], color=RUST, lw=2, marker="o", label="Regular, 8 separate layers"),
                       Line2D([], [], color=TEAL, lw=2, marker="o", label="Looped, 1 shared block")],
              loc="upper left", frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def swap_figure(fits, path, n_boards):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("teal", ["#f7f5ef", TEAL])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.9))
    fig.subplots_adjust(left=.05, right=.99, top=.78, bottom=.13, wspace=.18)
    for ax, s in zip(axes, (17, 29, 43, 71)):
        m = np.array([[c["exact_boards"] for c in row] for row in fits[name(s, 64, "regular_every")]["swap"]])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=n_boards, interpolation="nearest")
        for i in range(8):
            for j in range(8):
                v = m[i, j]
                ax.text(j, i, "0" if v == 0 else str(v), ha="center", va="center", fontsize=7.2,
                        color="white" if v > .55 * n_boards else (MUTED if v == 0 else INK))
        ax.set_xticks(range(8), range(1, 9), fontsize=8.5)
        ax.set_yticks(range(8), range(1, 9), fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_xlabel("Layer whose weights are used", fontsize=9)
        if s == 17:
            ax.set_ylabel("Position in the stack", fontsize=9)
        ax.set_title(f"Seed {s}", fontsize=11, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.5, .94, "Swapping regular layers: the same rule, mostly not interchangeable", ha="center",
             fontsize=16, color=INK)
    fig.text(.5, .87, f"Regular models trained on 64 boards. Each cell: boards out of {n_boards} that come out "
             "exactly right after one step when that layer's weights run at that position.", ha="center",
             fontsize=10, color=MUTED)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?", default=HERE / "summary.json")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    rule_figure(summary["fits"], HERE / "life-layer-rules.png", args.seed)
    swap_figure(summary["fits"], HERE / "layer-swap.png", summary["n_boards"])


if __name__ == "__main__":
    main()
