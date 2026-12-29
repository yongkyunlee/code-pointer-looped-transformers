"""Redraw post figures from saved experiment results. Nothing here reruns a model.

Run from any directory with the loop-mac environment:
    ~/.venvs/loop-mac/bin/python experiments/loop-transformer/post-figures/figures.py

Every number comes from a checked-in summary.json or CSV read by its function.
"""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl-post-figures"))
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# Reference palette from the dataviz skill, validated light-mode all-pairs for the first three slots.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
})


def load(path):
    with open(ROOT / path) as f:
        return json.load(f)


def state_anchor_post():
    """Post figure 20: growth of a 0.1% change, labeled directly, no legend. The swap result is shown by figure 21."""
    growth = load("growth-and-break/summary.json")["models"]
    label = dict(fontsize=14, color=INK, va="center")
    note = dict(fontsize=13, color=INK2)

    fig = plt.figure(figsize=(9, 5.1))
    ax1 = fig.add_axes([0.15, 0.17, 0.57, 0.72])
    ax1.tick_params(labelsize=13)
    ax1.xaxis.label.set_size(14)
    ax1.yaxis.label.set_size(14)

    # Growth of a 0.1% change added after loop 1, geometric mean over 100 prompts.
    loops = np.arange(1, 65)
    reread = ["huginn", "parcae", "llama4", "llama8", "llama16", "llama32"]
    for key in reread:
        ax1.plot(loops, growth[key]["curve"]["geomean"], color=BLUE, lw=1.8, alpha=0.9)
    ax1.plot(loops, growth["regular"]["curve"]["geomean"], color=AQUA, lw=2.6)
    ax1.plot(loops, growth["ouro"]["curve"]["geomean"], color=ORANGE, lw=2.8)
    ax1.axhline(1, color=INK2, lw=1.1)
    ax1.text(60, 1.35, "1× = size when added", ha="right", va="bottom", **note)
    o_break = growth["ouro"]["answer_break"]["depth"]
    r_break = growth["regular"]["answer_break"]["depth"]
    o_val = growth["ouro"]["curve"]["geomean"][o_break - 1]
    r_val = growth["regular"]["curve"]["geomean"][r_break - 1]
    for depth, value in ((o_break, o_val), (r_break, r_val)):
        ax1.plot(depth, value, marker="D", ms=9, color=INK, mec=SURFACE, mew=1.6, zorder=5)
    arrow = dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkB=6)
    ax1.annotate(f"Ouro's answers break\nat loop {o_break}", (o_break, o_val), xytext=(4.5, 1300),
                 va="center", arrowprops=arrow, **note)
    ax1.annotate(f"Regular Llama's answers\nbreak at pass {r_break}", (r_break, r_val), xytext=(12, 0.22),
                 va="center", arrowprops=arrow, **note)
    ax1.text(72, growth["ouro"]["curve"]["geomean"][-1], "Ouro", **label)
    ax1.text(72, growth["regular"]["curve"]["geomean"][-1], "Regular Llama", **label)
    ends = [growth[k]["curve"]["geomean"][-1] for k in reread]
    ax1.text(72, 3 * np.exp(np.mean(np.log(ends))), "Re-reading:\nHuginn, Parcae,\nRecurrent Llama\n4, 8, 16, 32",
             linespacing=1.1, **label)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlim(1, 64)
    ax1.set_ylim(5e-5, 5e3)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
    ax1.set_yticks([1e-4, 1e-2, 1, 1e2], labels=["1/10,000", "1/100", "1×", "100×"])
    ax1.minorticks_off()
    ax1.set_xlabel("Loop")
    ax1.set_ylabel("Size of the change")
    ax1.set_title("A 0.1% change added after loop 1", fontsize=15.5, pad=12)

    out = ROOT.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers" / "20_state_anchor.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out.name)


def answer_depth_post():
    """Post figure 18: the answer-depth data without header, footnote or ring legend text.

    Each ring carries its own "trained depth" label, so the reader does not need a key.
    """
    d = load("ouro-depth-sweep/summary.json")["models"]
    seed = "17"
    dark = {"ouro": BLUE, "huginn": "#11845b", "qwen": ORANGE}  # darker aqua for text contrast
    line = {"ouro": BLUE, "huginn": AQUA, "qwen": ORANGE}
    # name label (x, y, ha, va) and trained-depth label offset (dx in log2 units, dy, ha, va)
    names = {"ouro": ("Ouro-1.4B", (19, 18.6, "left", "bottom")),
             "huginn": ("Huginn-0125", (128, 5.0, "right", "top")),
             "qwen": ("Qwen2.5-1.5B", (8.8, 0.5, "left", "bottom"))}
    tags = {"ouro": (0.0, -1.35, "center", "top"),
            "huginn": (0.15, 1.0, "left", "bottom"),
            "qwen": (0.0, 1.35, "center", "bottom")}

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.14, top=0.97)
    for key in ["qwen", "ouro", "huginn"]:
        arm = d[key]["plain"]
        depths = sorted(int(k) for k in arm["depths"])
        y = [arm["depths"][str(k)]["failure_counts"][seed].get("correct", 0) for k in depths]
        ax.plot(np.log2(depths), y, color=line[key], lw=2.8, marker="o", ms=6.5, mec=SURFACE,
                mew=1.4, zorder=3)
        ref = arm["reference"]
        ry = dict(zip(depths, y))[ref]
        ax.scatter([np.log2(ref)], [ry], s=300, facecolor="none", edgecolor=line[key], linewidth=2.2,
                   zorder=4)
        dx, dy, ha, va = tags[key]
        ax.text(np.log2(ref) + dx, ry + dy, "trained depth", fontsize=10.5, color=dark[key],
                ha=ha, va=va)
        name, (lx, ly, nha, nva) = names[key]
        ax.text(np.log2(lx), ly, name, fontsize=12.5, weight="bold", color=dark[key], ha=nha, va=nva)
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks(np.log2(ticks), labels=[str(t) for t in ticks], fontsize=11.5)
    ax.set_yticks([0, 5, 10, 15, 20], labels=["0", "5", "10", "15", "20"], fontsize=11.5)
    ax.set_xlim(-0.3, 7.3)
    ax.set_ylim(-1, 22.5)
    ax.set_xlabel("Loops (for Qwen, passes through its middle 14 layers)", fontsize=12)
    ax.set_ylabel("Correct answers out of 20", fontsize=12)
    out = ROOT.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers" / "18_answer_depth.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out.name)


def llama_depth_post():
    """Post figure 59: Recurrent Llama and its regular sibling on the 80 written questions.

    Reads the `written` panel of regular-layer-choice/estimates.csv: the looped model's core
    (`llama4`) and the regular model repeating its middle six layers (`middle6`).
    """
    import csv
    rows = {}
    with open(ROOT / "regular-layer-choice" / "estimates.csv") as f:
        for r in csv.DictReader(f):
            if r["panel"] == "written" and r["group"] == "all" and r["rule"] in ("llama4", "middle6"):
                rows.setdefault(r["rule"], {})[int(r["depth"])] = int(r["correct"])
    dark = {"llama4": BLUE, "middle6": "#c4501f"}  # darker orange for text contrast
    line = {"llama4": BLUE, "middle6": ORANGE}
    trained = {"llama4": 4, "middle6": 1}
    names = {"llama4": ("Recurrent Llama", (128, 52.5, "right", "bottom")),
             "middle6": ("Regular Llama", (20, 7.5, "left", "bottom"))}
    tags = {"llama4": (0.0, -3.4, "center", "top"), "middle6": (0.18, 2.6, "left", "bottom")}

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.14, top=0.97)
    for key in ["middle6", "llama4"]:
        depths = sorted(rows[key])
        y = [rows[key][k] for k in depths]
        ax.plot(np.log2(depths), y, color=line[key], lw=2.8, marker="o", ms=6.5, mec=SURFACE,
                mew=1.4, zorder=3)
        ref = trained[key]
        ry = rows[key][ref]
        ax.scatter([np.log2(ref)], [ry], s=300, facecolor="none", edgecolor=line[key], linewidth=2.2,
                   zorder=4)
        dx, dy, ha, va = tags[key]
        ax.text(np.log2(ref) + dx, ry + dy, "trained depth", fontsize=10.5, color=dark[key],
                ha=ha, va=va)
        name, (lx, ly, nha, nva) = names[key]
        ax.text(np.log2(lx), ly, name, fontsize=12.5, weight="bold", color=dark[key], ha=nha, va=nva)
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks(np.log2(ticks), labels=[str(t) for t in ticks], fontsize=11.5)
    ax.set_yticks([0, 20, 40, 60, 80], labels=["0", "20", "40", "60", "80"], fontsize=11.5)
    ax.set_xlim(-0.3, 7.3)
    ax.set_ylim(-3, 82)
    ax.set_xlabel("Passes (for the regular Llama, through its middle six layers)", fontsize=12)
    ax.set_ylabel("Correct answers out of 80", fontsize=12)
    out = ROOT.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers" / "59_llama_depth.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out.name, rows)


if __name__ == "__main__":
    state_anchor_post()
    answer_depth_post()
    llama_depth_post()
