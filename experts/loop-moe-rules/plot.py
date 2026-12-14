"""E5-E6 figures from the Kaggle outputs e5-life.json and e5-add.json beside this file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ARMS = {"dense": "Dense", "shared": "Shared router", "per-loop": "Per-loop routers",
        "loop-index": "Router sees loop index", "input": "Router sees input"}
LTYPE = ("none", "0+0", "mixed", "1+1")


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def load():
    return {t: json.loads((HERE / f"e5-{t}.json").read_text()) for t in ("life", "add") if (HERE / f"e5-{t}.json").exists()}


def in_dist(row):
    return row["by_loop"][7] if row["task"] == "life" else row["by_bits"]["12"]


def depth_figure(data):
    """One panel per arm and task, one line per seed; seeds under the 95% in-distribution gate are dashed gray."""
    fig, axes = plt.subplots(2, len(ARMS), figsize=(13, 5.6), sharey=True)
    for row, task in enumerate(("life", "add")):
        rows = data.get(task, [])
        for col, (color, (arm, label)) in enumerate(zip(SERIES, ARMS.items())):
            ax = axes[row, col]
            style(ax)
            got = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
            passed = 0
            for r in got:
                if task == "life":
                    x, y = np.arange(1, 65), np.array(r["by_loop"]) * 100
                else:
                    x = np.array([12, 24, 48, 96, 192])
                    y = np.array([r["by_bits"][str(b)] for b in x]) * 100
                ok = in_dist(r) >= 0.95
                passed += ok
                ax.plot(x, y, color=color if ok else MUTED, linewidth=1.8 if ok else 1.2,
                        linestyle="-" if ok else "--", alpha=0.9 if ok else 0.7,
                        marker=None if task == "life" else "o", markersize=4, markeredgecolor="white")
            if task == "life":
                ax.axvline(8, color=MUTED, linestyle=":", linewidth=1)
                ax.set_xticks([1, 8, 16, 32, 64])
            else:
                ax.set_xscale("log", base=2)
                ax.set_xticks([12, 24, 48, 96, 192], ["12", "24", "48", "96", "192"])
                ax.minorticks_off()
            ax.set_ylim(-2, 102)
            ax.set_title(f"{label}\n{passed} of {len(got)} seeds pass the gate", color=TEXT, fontsize=9, loc="left")
        axes[row, 0].set_ylabel(("Life: boards exactly right (%)" if task == "life"
                                 else "Addition: sums exactly right (%)"), color=TEXT, fontsize=9)
        axes[row, len(ARMS) // 2].set_xlabel("Generation (= loops run); dotted line = trained depth 8" if task == "life"
                                             else "Bits per number (loops = bits + 1); trained at 12", color=TEXT, fontsize=9)
    fig.text(0.01, 0.005, "One line per seed. Dashed gray: the seed is under 95% exact accuracy at the trained depth.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(HERE / "router-depth.png", dpi=160)


def case_labels(task, n):
    if task == "life":
        return [f"{'alive' if c // 9 else 'dead'}, {c % 9} live nbrs" for c in range(n)]
    return [f"lower {LTYPE[c // 4]}, carry {c // 2 % 2}, xor {c % 2}" for c in range(n)]


def rule_figure(data):
    fig = plt.figure(figsize=(12, 6.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], hspace=0.45, wspace=0.35)
    for row, task in enumerate(("life", "add")):
        shared = [r for r in data.get(task, []) if r["arm"] == "shared" and in_dist(r) >= 0.95]
        bx = fig.add_subplot(grid[row, 1])
        style(bx)
        for b in range(2):
            case = [r["rules"][b]["nmi_case"] for r in shared]
            loop = [r["rules"][b]["nmi_loop"] for r in shared]
            for off, vals, color, label in ((-0.18, case, SERIES[0], "Expert vs rule case"),
                                            (0.18, loop, SERIES[1], "Expert vs loop number")):
                if vals:
                    bx.bar(b + off, np.mean(vals), width=0.34, color=color, label=label if b == 0 else None)
                    bx.plot([b + off] * len(vals), vals, linestyle="none", marker="o", markersize=4,
                            color=TEXT, alpha=0.6)
        bx.set_xticks([0, 1], ["Block 1", "Block 2"])
        bx.set_ylabel("NMI", color=TEXT, fontsize=9)
        bx.set_title(f"{'Life' if task == 'life' else 'Addition'}: {len(shared)} seeds pass the gate",
                     color=TEXT, fontsize=10, loc="left")
        if row == 0:
            bx.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
        ax = fig.add_subplot(grid[row, 0])
        seed1 = next((r for r in shared if r["seed"] == 1), shared[0] if shared else None)
        if seed1 is None:
            ax.axis("off")
            continue
        blk = int(np.argmax([seed1["rules"][b]["nmi_case"] for b in range(2)]))
        table = np.array(seed1["rules"][blk]["table"], dtype=float)
        keep = table.sum(1) > 0
        labels = [l for l, k in zip(case_labels(task, len(table)), keep) if k]
        table = table[keep]
        frac = table / table.sum(1, keepdims=True)
        order = np.argsort(frac.argmax(0) + 1e-3 * np.arange(frac.shape[1]))
        ax.imshow(frac[:, order], aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(labels)), labels, fontsize=6.5, color=TEXT)
        ax.set_xticks(range(len(order)), order, fontsize=7, color=MUTED)
        ax.set_xlabel("Top-1 expert", color=TEXT, fontsize=9)
        ax.set_title(f"Seed {seed1['seed']}, block {blk + 1}: share of each case sent to each expert",
                     color=TEXT, fontsize=10, loc="left")
    fig.savefig(HERE / "rule-table.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    data = load()
    depth_figure(data)
    rule_figure(data)
