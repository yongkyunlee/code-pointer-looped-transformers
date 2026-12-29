"""Draw the post's other result charts from saved results. Nothing here runs a model.

    python figures.py                         # every figure below, into out/
    python figures.py llama_depth_post        # one figure by function name
"""
import csv
import json

import numpy as np
import primer_figures as pf  # the post figures share its colors, type sizes and helpers
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle

BLUE, ORANGE, AQUA = pf.BLUE, pf.ORANGE, pf.AQUA
INK, INK2, MUTED, GRAY = pf.INK, pf.INK2, pf.MUTED, pf.GRAY
GRID, AXIS, SURFACE = pf.GRID, pf.AXIS, pf.PAPER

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
    with open(pf.REPO / path) as f:
        return json.load(f)


def save_post(fig, name):
    fig.savefig(pf.OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", pf.OUT / name)


def answer_depth_post():
    """Post figure 15: the answer-depth data without header, footnote or ring legend text.

    Each ring carries its own "trained depth" label, so the reader does not need a key.
    The post explains how Qwen, a regular model, was looped, so the axis only says "Loops".
    """
    d = load("trained-range/ouro-depth-sweep/summary.json")["models"]
    seed = "17"
    dark = {"ouro": pf.PLUM, "huginn": pf.BLUE_D, "qwen": pf.ORANGE_D}
    line = {"ouro": pf.PLUM, "huginn": BLUE, "qwen": ORANGE}
    # name label (x, y, ha, va) and trained-depth label offset (dx in log2 units, dy, ha, va)
    names = {"ouro": ("Ouro-1.4B", (19, 93, "left", "bottom")),
             "huginn": ("Huginn-0125", (128, 25, "right", "top")),
             "qwen": ("Qwen2.5-1.5B", (8.8, 8, "left", "bottom"))}
    tags = {"ouro": ((0, -15), "center"), "huginn": ((8, 13), "left"), "qwen": ((-10, 13), "left")}

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    fig.subplots_adjust(left=0.125, right=0.975, bottom=0.13, top=0.97)
    for key in ["qwen", "ouro", "huginn"]:
        arm = d[key]["plain"]
        depths = sorted(int(k) for k in arm["depths"])
        y = [100 * arm["depths"][str(k)]["accuracy"]["seeds"][seed]["mean"] for k in depths]
        pf.line(ax, np.log2(depths), y, line[key])
        ref = arm["reference"]
        ry = dict(zip(depths, y))[ref]
        # Two lines for Qwen, so its label does not cross Ouro's curve.
        pf.ring(ax, np.log2(ref), ry, line[key], "trained\ndepth" if key == "qwen" else "trained depth",
                *tags[key])
        name, (lx, ly, nha, nva) = names[key]
        ax.text(np.log2(lx), ly, name, fontsize=pf.PANEL, weight="bold", color=dark[key], ha=nha, va=nva)
    ax.text(np.log2(8.8), 2, "regular model", fontsize=pf.NOTE, color=pf.INK2, ha="left", va="bottom")
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks(np.log2(ticks), labels=[str(t) for t in ticks])
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-0.3, 7.3)
    ax.set_ylim(0, 112.5)
    for artist in ax.lines:  # draw the whole marker where a curve sits on the 0% axis
        artist.set_clip_on(False)
    pf.chart(ax, "Loops", "Correct answers")
    save_post(fig, "15_answer_depth.png")


def llama_depth_post():
    """Post figure 18: Recurrent Llama and its regular sibling on the 320 digit questions.

    Reads the `ranked` panel of regular-layer-choice/estimates.csv, which counts how often the
    correct digit scores highest of the ten: the looped model's core (`llama4`) and the regular
    model repeating its middle six layers (`middle6`). Drawn as a percent of the 320 questions. Chance is 10%.
    """
    rows = {}
    with open(pf.REPO / "trained-range/regular-layer-choice/estimates.csv") as f:
        for r in csv.DictReader(f):
            if r["panel"] == "ranked" and r["group"] == "all" and r["rule"] in ("llama4", "middle6"):
                rows.setdefault(r["rule"], {})[int(r["depth"])] = 100 * int(r["correct"]) / int(r["n"])
    dark = {"llama4": pf.BLUE_D, "middle6": pf.ORANGE_D}
    line = {"llama4": BLUE, "middle6": ORANGE}
    trained = {"llama4": 4, "middle6": 1}
    names = {"llama4": ("Recurrent Llama 4", (128, 69.5, "right", "bottom")),
             "middle6": ("Regular Llama", (8.8, 17, "left", "bottom"))}
    tags = {"llama4": ((0, -15), "center"), "middle6": ((-10, 13), "left")}

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.13, top=0.97)
    ax.axhline(10, color=INK2, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(-0.22, 8.4, "random guessing, 10%", fontsize=pf.NOTE, color=INK2, ha="left", va="top")
    for key in ["middle6", "llama4"]:
        depths = sorted(rows[key])
        y = [rows[key][k] for k in depths]
        pf.line(ax, np.log2(depths), y, line[key])
        ref = trained[key]
        ry = rows[key][ref]
        pf.ring(ax, np.log2(ref), ry, line[key], "trained depth", *tags[key])
        name, (lx, ly, nha, nva) = names[key]
        ax.text(np.log2(lx), ly, name, fontsize=pf.PANEL, weight="bold", color=dark[key], ha=nha, va=nva)
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks(np.log2(ticks), labels=[str(t) for t in ticks])
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-0.3, 7.3)
    ax.set_ylim(0, 102.5)
    pf.chart(ax, "Loops (regular Llama: passes through its middle six layers)", "Correct answers")
    save_post(fig, "18_llama_depth.png")


def state_anchor_post():
    """Post figure 19: growth of a 0.1% change, labeled directly, no legend. The swap result is shown by figure 21."""
    growth = load("trained-range/growth-and-break/summary.json")["models"]
    label = dict(fontsize=pf.PANEL, va="center", weight="bold")
    note = dict(fontsize=pf.NOTE, color=INK2)

    fig = plt.figure(figsize=(6.8, 4.3))
    ax1 = fig.add_axes([0.155, 0.13, 0.565, 0.84])

    # Growth of a 0.1% change added after loop 1, geometric mean over 100 prompts.
    loops = np.arange(1, 65)
    reread = ["huginn", "parcae", "llama4", "llama8", "llama16", "llama32"]
    for key in reread:
        ax1.plot(loops, growth[key]["curve"]["geomean"], color=BLUE, lw=1.8)
        depth = growth[key]["spec"]["native_depth"]
        pf.ring(ax1, depth, growth[key]["curve"]["geomean"][depth - 1], BLUE)
    ax1.plot(loops, growth["regular"]["curve"]["geomean"], color=ORANGE, lw=2.8)
    ax1.plot(loops, growth["ouro"]["curve"]["geomean"], color=pf.PLUM, lw=2.8)
    pf.ring(ax1, 4, growth["ouro"]["curve"]["geomean"][3], pf.PLUM, "trained depth", (0, 13))
    ax1.axhline(1, color=INK2, lw=1.1)
    ax1.text(60, 1.25, "1× = size when added", ha="right", va="bottom", **note)
    o_break = growth["ouro"]["answer_break"]["depth"]
    r_break = growth["regular"]["answer_break"]["depth"]
    o_val = growth["ouro"]["curve"]["geomean"][o_break - 1]
    r_val = growth["regular"]["curve"]["geomean"][r_break - 1]
    for depth, value in ((o_break, o_val), (r_break, r_val)):
        ax1.plot(depth, value, marker="D", ms=9, color=INK, mec=SURFACE, mew=1.6, zorder=5)
    arrow = dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkB=6)
    ax1.annotate(f"Ouro's answers break\nat loop {o_break}", (o_break, o_val), xytext=(3.4, 1100),
                 va="center", arrowprops=arrow, **note)
    ax1.annotate(f"Regular Llama's\nanswers break\nat pass {r_break}", (r_break, r_val), xytext=(21, 0.12),
                 va="center", arrowprops=arrow, **note)
    ax1.text(72, growth["ouro"]["curve"]["geomean"][-1], "Ouro", color=pf.PLUM, **label)
    ax1.text(72, growth["regular"]["curve"]["geomean"][-1], "Regular Llama", color=pf.ORANGE_D, **label)
    ends = [growth[k]["curve"]["geomean"][-1] for k in reread]
    ax1.text(72, 3 * np.exp(np.mean(np.log(ends))), "Re-reading:\nHuginn, Parcae,\nRecurrent Llama\n4, 8, 16, 32",
             linespacing=1.15, color=pf.BLUE_D, **label)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlim(1, 64)
    ax1.set_ylim(5e-5, 5e3)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
    ax1.set_yticks([1e-4, 1e-2, 1, 1e2], labels=["1/10,000", "1/100", "1×", "100×"])
    ax1.minorticks_off()
    pf.chart(ax1, "Loop", "Size of the 0.1% change")

    save_post(fig, "19_state_anchor.png")


def expert_change_post():
    """Post figure 27: MoEUT 1.04B, first layer's MLP. Left, every expert one token used. Right, bars over all 4,000 tokens.

    Left is the eighth token of the second document. Blue marks the experts it uses on loop 9.
    Right counts a prediction as settled from the first loop after which its top token stays the final one.
    """
    r = load("experts/moeut-routes/summary.json")["models"]["1040M"]["r1"]["clean"]
    loops = np.arange(1, 10)
    used = [set(v) for v in r["expert_grid"][1]]
    final = used[-1]
    first = {e: min(i for i, s in enumerate(used) if e in s) for e in set().union(*used)}
    order = sorted(first, key=lambda e: (first[e], e in final, sum(e in s for s in used), e))
    settle = np.array(r["lenses"]["tuned"]["counts"]).sum(0)
    settled = 100 * settle.cumsum() / settle.sum()
    shared = 100 * np.array(r["observed_jaccard"])

    fig = plt.figure(figsize=(6.8, 4.8))
    ax = fig.add_axes([0.06, 0.2, 0.385, 0.72])
    bx = fig.add_axes([0.52, 0.605, 0.465, 0.275])
    cx = fig.add_axes([0.52, 0.125, 0.465, 0.275])
    for y, expert in enumerate(order):
        for i, s in enumerate(used):
            if expert in s:
                ax.add_patch(Rectangle((i + 0.54, y + 0.08), 0.92, 0.84, lw=0,
                                       color=BLUE if expert in final else GRAY))
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(len(order), 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(visible=False)
    ax.set_title("Experts one token used", fontsize=pf.PANEL)
    ax.set_ylabel(f"{len(order)} experts, one per row", fontsize=12.5)
    handles = [Patch(color=BLUE, label="used on loop 9"), Patch(color=GRAY, label="not used on loop 9")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.045, -0.01), ncol=2, fontsize=pf.NOTE,
               handlelength=1, handleheight=1, columnspacing=1.2, handletextpad=0.5)

    ax.set_xticks(loops)
    ax.tick_params(labelsize=12)
    ax.set_xlabel("Loop", fontsize=12.5)

    # Every bar carries its value, so the right side needs no y axis.
    for b, y, color, title in ((bx, settled, AQUA, "Tokens whose top prediction\nis already the final one"),
                               (cx, shared, BLUE, "Experts in common with loop 9,\naverage over all tokens")):
        b.bar(loops, y, width=0.78, color=color)
        for x, v in zip(loops, y):
            b.text(x, v + 4, f"{v:.0f}%", fontsize=10.5, color=INK, ha="center", va="bottom")
        b.set_xlim(0.5, 9.5)
        b.set_ylim(0, 118)
        b.set_yticks([])
        b.spines["left"].set_visible(False)
        b.grid(visible=False)
        b.set_xticks(loops)
        b.tick_params(labelsize=12)
        b.set_title(title, fontsize=pf.PANEL, pad=5, linespacing=1.05)
    cx.set_xlabel("Loop", fontsize=12.5)
    save_post(fig, "27_expert_change.png")


def expert_cache_post():
    """Post figure 29: cache hit rate against cache size. Blue = looped, orange = regular."""
    regular = load("experts/moeut-router-signals/e3-regular.json")
    looped = {n: load(f"experts/moeut-router-signals/e2-{n}.json")["e3"] for n in ("244M", "1040M")}
    models = [("Granite-3.1-1B", regular["ibm-granite/granite-3.1-1b-a400m-base"], ORANGE),
              ("OLMoE-1B-7B", regular["allenai/OLMoE-1B-7B-0924"], "#f3a582"),
              ("MoEUT 244M", looped["244M"], "#6fa3e0"),
              ("MoEUT 1.04B", looped["1040M"], BLUE)]
    fig = plt.figure(figsize=(6.8, 4.9))
    ax = fig.add_axes([0.115, 0.1314, 0.86, 0.7833])
    for _, m, color in models:
        hit = np.array(m["hit"]) * 100
        ax.plot(hit[:, 0], hit[:, 1], color=color, lw=2.8, marker="o", ms=7, mec=SURFACE, mew=1.3, clip_on=False,
                zorder=3)  # above the axis line, which the 0% points sit on
    name = dict(fontsize=pf.PANEL, weight="bold", va="center")
    ax.text(21, 86, "MoEUT 244M and 1.04B\n(looped)", ha="center", color=pf.BLUE_D, **name)
    ax.text(26, 56, "OLMoE\n(regular)", ha="right", color=pf.ORANGE_D, **name)
    ax.text(35, 32, "Granite (regular)", ha="left", color=pf.ORANGE_D, **name)
    ax.text(27, 11.5, "Both regular MoEs hit 0%\nwith a 5% or 10% cache", fontsize=pf.NOTE, color=INK2, va="center")
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 102)
    ax.set_xticks([5, 10, 20, 40, 60, 80], labels=["5%", "10%", "20%", "40%", "60%", "80%"])
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.tick_params(labelsize=pf.BODY)
    ax.set_xlabel("Cache size, as a share of stored experts", fontsize=12.5)
    ax.set_title("Expert requests found in the cache", fontsize=pf.PANEL)
    save_post(fig, "29_expert_cache.png")


FIGURES = [answer_depth_post, llama_depth_post, state_anchor_post, expert_change_post,
           expert_cache_post]

if __name__ == "__main__":
    import sys
    chosen = {f.__name__: f for f in FIGURES}
    for name in sys.argv[1:] or chosen:
        chosen[name]()
