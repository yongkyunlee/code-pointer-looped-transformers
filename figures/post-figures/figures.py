"""Redraw post figures from saved experiment results. Nothing here reruns a model.

Run from any directory with the loop-mac environment:
    ~/.venvs/loop-mac/bin/python experiments/loop-transformer/post-figures/figures.py

Every number comes from a checked-in summary.json or raw record named in SOURCES below.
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
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SOURCES = {
    "state-anchor.png": ["growth-and-break/summary.json", "question-swap/summary.json"],
    "question-swap.png": ["question-swap/raw/llama4/p1-*.json", "question-swap/raw/llama4/tokens.json"],
    "rule110.png": ["dynamics-classes/raw/rule110.npz", "dynamics-classes/raw/rule110-*/outputs.npz"],
    "life-budget.png": ["life-regular-budget/summary.json"],
    "moe-settle.png": ["moeut-routes/summary.json"],
    "moe-freeze.png": ["moeut-routes/summary.json"],
    "life-small-banks.png": ["life-small-banks/summary.json"],
    "answer-depth.png": ["ouro-depth-sweep/summary.json"],
}

# Reference palette from the dataviz skill, validated light-mode all-pairs for the first three slots.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
WRONG = "#d03b3b"  # status "critical": used only to mark wrong cells
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
GRAY = "#a8a69e"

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


def heading(fig, title, subtitle, y=0.965):
    fig.text(0.02, y, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.02, y - 0.062, subtitle, fontsize=11.5, color=INK2, va="top")


def save(fig, name):
    fig.savefig(HERE / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------------------
# 1. P3 growth and P2 wipe recovery on the same model classes.
# --------------------------------------------------------------------------------------
def state_anchor():
    growth = load("growth-and-break/summary.json")["models"]
    swap = load("question-swap/summary.json")["models"]

    fig = plt.figure(figsize=(12.4, 6.3))
    ax1 = fig.add_axes([0.085, 0.25, 0.32, 0.5])
    ax2 = fig.add_axes([0.625, 0.25, 0.35, 0.5])
    heading(fig, "Loops that re-read the input undo a change to their state. Ouro does not.",
            "Left: a 0.1% change added to the carried state after loop 1. "
            "Right: the whole state replaced with another prompt's state at loop 8.")

    # Left panel: growth of the injected change, geometric mean over 100 prompts.
    loops = np.arange(1, 65)
    reread = ["huginn", "parcae", "llama4", "llama8", "llama16", "llama32"]
    for key in reread:
        ax1.plot(loops, growth[key]["curve"]["geomean"], color=BLUE, lw=1.6, alpha=0.9)
    ax1.plot(loops, growth["regular"]["curve"]["geomean"], color=AQUA, lw=2.2)
    ax1.plot(loops, growth["ouro"]["curve"]["geomean"], color=ORANGE, lw=2.4)
    ax1.axhline(1, color=INK2, lw=1.0)
    ax1.text(62, 1.4, "1× = size when added", fontsize=9.5, color=INK2, ha="right", va="bottom")
    for key, depth in (("ouro", growth["ouro"]["answer_break"]["depth"]),
                       ("regular", growth["regular"]["answer_break"]["depth"])):
        value = growth[key]["curve"]["geomean"][depth - 1]
        ax1.plot(depth, value, marker="D", ms=8, color=INK, mec=SURFACE, mew=1.6, zorder=5)
    o23 = growth["ouro"]["curve"]["geomean"][22]
    ax1.annotate("answers break\nat loop 23", (23, o23), xytext=(4.6, 120), fontsize=9.5, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    r8 = growth["regular"]["curve"]["geomean"][7]
    ax1.annotate("answers break\nat pass 8", (8, r8), xytext=(10, 0.09), fontsize=9.5, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax1.text(70, growth["ouro"]["curve"]["geomean"][-1], "Ouro", fontsize=10.5, color=INK, va="center")
    ax1.text(70, growth["regular"]["curve"]["geomean"][-1], "Regular Llama", fontsize=10.5, color=INK,
             va="center")
    ends = [growth[k]["curve"]["geomean"][-1] for k in reread]
    ax1.text(70, np.exp(np.mean(np.log(ends))), "Huginn, Parcae,\nRecurrent Llama\n4, 8, 16, 32",
             fontsize=10.5, color=INK, va="center")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlim(1, 64)
    ax1.set_ylim(5e-5, 5e3)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
    ax1.set_yticks([1e-4, 1e-2, 1, 1e2], labels=["1/10,000", "1/100", "1×", "100×"])
    ax1.minorticks_off()
    ax1.set_xlabel("Loop (pass through the repeated layers)")
    ax1.set_ylabel("Size of the change, relative to when it was added")
    ax1.set_title("A small change to the state", pad=8)

    # Right panel: answers restored after a full donor wipe at loop 8, 300 prompts per model.
    after = np.arange(0, 25)
    wipe = lambda key, cond: np.array(swap[key]["p2"]["by_wipe"]["8"][cond]["all"]["correct"]) / 3
    ax2.plot(after, wipe("ouro", "clean"), color=GRAY, lw=1.6)
    ax2.plot(after, wipe("huginn", "donor_all"), color=BLUE, lw=2)
    ax2.plot(after, wipe("llama32", "donor_all"), color=BLUE, lw=2)
    ax2.plot(after, wipe("llama4", "donor_all"), color=BLUE, lw=2)
    ax2.plot(after, wipe("ouro", "initial_all"), color=ORANGE, lw=2, ls=(0, (4, 2.5)))
    ax2.plot(after, wipe("ouro", "donor_all"), color=ORANGE, lw=2.6)
    ax2.text(24.4, 103, "Huginn and Recurrent Llama 4 and 32: 296 to 300 of 300", fontsize=9.5, color=INK2,
             ha="right", va="bottom")
    ax2.text(8.6, 58, "Huginn", fontsize=9.5, color=INK2, ha="left", va="center")
    ax2.text(24.4, 3, "Ouro after the wipe: 0 of 300", fontsize=10, color=INK, ha="right", va="bottom")
    ax2.text(24.4, wipe("ouro", "clean")[-1] - 3, "Ouro without the wipe", fontsize=9.5, color=INK2,
             ha="right", va="top")
    ax2.set_xlim(0, 24.6)
    ax2.set_ylim(-3, 112)
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax2.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Loops after the wipe")
    ax2.set_ylabel("Prompts answered correctly (of 300)")
    ax2.set_title("The whole state replaced", pad=8)

    handles = [Line2D([], [], color=BLUE, lw=2, label="Re-reads the input every loop"),
               Line2D([], [], color=ORANGE, lw=2.4, label="Ouro, reads the input once"),
               Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 2.5)), label="Ouro, state reset to its own start"),
               Line2D([], [], color=AQUA, lw=2.2, label="Regular Llama, middle six layers repeated"),
               Line2D([], [], color=GRAY, lw=1.6, label="Ouro without the wipe")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.0), ncol=3,
               handlelength=2.4, columnspacing=2.2)
    save(fig, "state-anchor.png")


def state_anchor_post():
    """Post figure 20: the two state-anchor panels stacked at full width, labeled directly, no legend."""
    growth = load("growth-and-break/summary.json")["models"]
    swap = load("question-swap/summary.json")["models"]
    label = dict(fontsize=14, color=INK, va="center")
    note = dict(fontsize=13, color=INK2)

    fig = plt.figure(figsize=(9, 9.8))
    ax1 = fig.add_axes([0.15, 0.575, 0.57, 0.375])
    ax2 = fig.add_axes([0.15, 0.08, 0.57, 0.375])
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=13)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)

    # Top: growth of a 0.1% change added after loop 1, geometric mean over 100 prompts.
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

    # Bottom: correct answers after the whole state is replaced at loop 8, 300 prompts per model.
    after = np.arange(0, 25)
    wipe = lambda key, cond: np.array(swap[key]["p2"]["by_wipe"]["8"][cond]["all"]["correct"])
    ax2.plot(after, wipe("ouro", "clean"), color=GRAY, lw=2)
    for key in ("huginn", "llama32", "llama4"):
        ax2.plot(after, wipe(key, "donor_all"), color=BLUE, lw=2.2)
    ax2.plot(after, wipe("ouro", "initial_all"), color=ORANGE, lw=2.2, ls=(0, (4, 2.5)))
    ax2.plot(after, wipe("ouro", "donor_all"), color=ORANGE, lw=3, clip_on=False, zorder=4)
    ax2.text(25.2, 292, "Recurrent Llama\n4 and 32, Huginn", linespacing=1.1, **label)
    ax2.text(5.4, 135, "Huginn", ha="right", **note)
    ax2.text(25.2, wipe("ouro", "initial_all")[-1], "Ouro, state reset\nto its own start",
             linespacing=1.1, **label)
    ax2.text(25.2, wipe("ouro", "clean")[-1], "Ouro, no swap", **label)
    ax2.text(25.2, 0, "Ouro after\nthe swap", linespacing=1.1, **label)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 315)
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax2.set_yticks([0, 100, 200, 300])
    ax2.set_xlabel("Loops after the swap")
    ax2.set_ylabel("Correct answers (of 300)")
    ax2.set_title("The whole state swapped at loop 8", fontsize=15.5, pad=12)

    out = ROOT.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers" / "20_state_anchor.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out.name)


# --------------------------------------------------------------------------------------
# 2. P1 question swap: one pair at five swap times, plus all eligible pairs.
# --------------------------------------------------------------------------------------
def question_swap():
    raw = ROOT / "question-swap/raw/llama4"
    tokens = load("question-swap/raw/llama4/tokens.json")["pairs"]
    records = []
    for path in sorted(raw.glob("p1-*.json")):
        if path.name.endswith("screen.json"):
            continue
        records += json.load(open(path))
    pair = next(r for r in records if r["id"] == "capital-000")
    old_gold, new_gold = tokens["capital-000"]["old"]["gold"], tokens["capital-000"]["new"]["gold"]
    swaps = [2, 4, 8, 16, 32]
    span = 40

    grid = np.zeros((len(swaps), span), dtype=int)
    for i, s in enumerate(swaps):
        for t in range(1, span + 1):
            tok = pair["old_clean"][t] if t <= s else pair["swaps"][str(s)]["new"][t - s]
            grid[i, t - 1] = 1 if tok == old_gold else 2 if tok == new_gold else 0

    # Share of pairs whose top token is the new answer, k loops after the swap.
    after = np.arange(0, 9)
    share = {}
    for s in swaps:
        hits = np.zeros(len(after))
        for r in records:
            gold = tokens[r["id"]]["new"]["gold"]
            seq = r["swaps"][str(s)]["new"]
            hits += np.array([seq[k] == gold for k in after])
        share[s] = hits / len(records) * 100

    fig = plt.figure(figsize=(12.4, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1], left=0.11, right=0.975, bottom=0.2, top=0.74,
                          wspace=0.18)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    heading(fig, "The question changes from France to Japan. Tokyo leads one loop later, every time.",
            "Recurrent Llama 4 reads “The capital of France is” for 2 to 32 loops, then the input switches to "
            "“The capital of Japan is”.", y=0.97)

    cmap = ListedColormap(["#e9e8e2", BLUE, ORANGE])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest",
              extent=(0.5, span + 0.5, len(swaps) - 0.5, -0.5))
    for x in np.arange(1.5, span, 1):
        ax.axvline(x, color=SURFACE, lw=1.1)
    for y in np.arange(0.5, len(swaps) - 0.5, 1):
        ax.axhline(y, color=SURFACE, lw=5)
    for i, s in enumerate(swaps):
        ax.plot([s + 0.5, s + 0.5], [i - 0.47, i + 0.47], color=INK, lw=2.2, solid_capstyle="butt")
    ax.set_yticks(range(len(swaps)), labels=[f"switch after {s}" for s in swaps])
    ax.set_xticks([1, 8, 16, 24, 32, 40])
    ax.set_xlim(0.5, span + 0.5)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Loop")
    ax.set_title("Top next token at each loop, one prompt pair", pad=18)
    keys = [Patch(color=BLUE, label="Paris"), Patch(color=ORANGE, label="Tokyo")]
    if (grid == 0).any():
        keys.append(Patch(color="#e9e8e2", label="Another token"))
    keys.append(Line2D([], [], color=INK, lw=0, marker="|", ms=14, mew=2.2, label="Input switches"))
    ax.legend(handles=keys,
              loc="upper left", bbox_to_anchor=(-0.01, -0.17), ncol=4, handlelength=1.2, handleheight=1.0,
              columnspacing=1.6)

    for s in swaps:
        ax2.plot(after, share[s], color=INK, lw=1.8, alpha=0.55)
    lowest = min(share[s][1] for s in swaps)
    ax2.text(1.35, 88, f"{lowest:.0f}% or more after one loop.\nFive lines, one per switch\ntime, lie on top of each other.",
             fontsize=9.5, color=INK2, va="top")
    ax2.set_xlim(-0.3, 8.3)
    ax2.set_ylim(-3, 104)
    ax2.set_xticks([0, 2, 4, 6, 8])
    ax2.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Loops after the switch")
    ax2.set_ylabel(f"Pairs with the new answer first (of {len(records)})")
    ax2.set_title("All eligible pairs", pad=18)
    save(fig, "question-swap.png")
    return {s: share[s][:3].round(1).tolist() for s in swaps}


# --------------------------------------------------------------------------------------
# 3. G1 Rule 110: one held-out ring, and the wrong-cell share over all rings and seeds.
# --------------------------------------------------------------------------------------
def rule110():
    base = ROOT / "dynamics-classes/raw"
    truth = np.load(base / "rule110.npz")["truth"] >= 0.5  # (step, ring, cell)
    seeds = [17, 29, 43, 71]
    pred = {arm: np.stack([np.load(base / f"rule110-{s}-{arm}/outputs.npz")["outputs"] >= 0 for s in seeds])
            for arm in ("looped", "regular")}
    wrong = {arm: (pred[arm] != truth[None]).mean(axis=(0, 2, 3)) * 100 for arm in pred}
    steps = truth.shape[0]

    fig = plt.figure(figsize=(12.4, 6.4))
    gs = fig.add_gridspec(1, 3, left=0.05, right=0.6, bottom=0.12, top=0.76, wspace=0.1)
    gs_line = fig.add_gridspec(1, 1, left=0.68, right=0.975, bottom=0.12, top=0.76)
    heading(fig, "Rule 110 for 72 steps after training on 8. The looped model gets every cell right.",
            "A shared 2-layer block run once per step, against 16 distinct layers that repeat their last pair "
            "after step 8.", y=0.97)

    alive, dead = np.array(matplotlib.colors.to_rgb("#26313a")), np.array(matplotlib.colors.to_rgb("#f3f2ee"))
    red = np.array(matplotlib.colors.to_rgb(WRONG))
    ring = 0
    panels = [("True rule", truth[:, ring]), ("Looped", pred["looped"][0, :, ring]),
              ("Regular", pred["regular"][0, :, ring])]
    for j, (name, cells) in enumerate(panels):
        ax = fig.add_subplot(gs[j])
        rgb = np.where(cells[..., None], alive, dead)
        rgb[cells != truth[:, ring]] = red
        ax.imshow(rgb, aspect="auto", interpolation="nearest", extent=(-0.5, 63.5, steps + 0.5, 0.5))
        ax.axhline(8.5, color=SURFACE, lw=3)
        ax.axhline(8.5, color=INK, lw=1.2)
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([1, 8, 24, 48, 72] if j == 0 else [])
        if j == 0:
            ax.set_ylabel("Step")
        ax.set_title(name, loc="center", pad=8)
        if j == 2:
            ax.text(63.5, 75.5, "red = wrong cell", fontsize=9.5, color=INK2, ha="right", va="top")
        if j == 0:
            ax.text(-0.5, 75.5, "line = last trained step", fontsize=9.5, color=INK2, ha="left", va="top")

    ax = fig.add_subplot(gs_line[0])
    ax.axvspan(0.5, 8.5, color="#f1f0eb", lw=0)
    ax.text(4.5, 58, "trained\nsteps", fontsize=9.5, color=INK2, ha="center", va="top")
    x = np.arange(1, steps + 1)
    ax.plot(x, wrong["regular"], color=ORANGE, lw=2.2)
    ax.plot(x, wrong["looped"], color=BLUE, lw=2.4)
    ax.text(70, wrong["regular"][-1] + 2.5, "Regular", fontsize=10.5, color=INK, ha="right", va="bottom")
    ax.text(72, 2.0, "Looped: 0 wrong cells\nat every step", fontsize=10.5, color=INK, ha="right", va="bottom")
    ax.set_xlim(0.5, 72.5)
    ax.set_ylim(-1.5, 60)
    ax.set_xticks([1, 8, 24, 48, 72])
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60], labels=["0%", "10%", "20%", "30%", "40%", "50%", "60%"])
    ax.set_xlabel("Step")
    ax.set_title("Wrong cells, 64 rings × 4 seeds", pad=8)
    save(fig, "rule110.png")
    return {arm: (wrong[arm][7], wrong[arm][-1]) for arm in wrong}


# --------------------------------------------------------------------------------------
# 4. G5 Life: every fit at two training budgets, inside and beyond the trained generations.
# --------------------------------------------------------------------------------------
def life_budget():
    d = load("life-regular-budget/summary.json")
    sizes = [str(s) for s in d["sizes"]]
    budgets = [("k4b_curves", "1,024 updates"), ("curves", "16,384 updates")]
    arms = [("tied_every", "Looped", BLUE), ("regular_every", "Regular", ORANGE)]
    rng = np.random.default_rng(7)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.24, top=0.76, wspace=0.08)
    heading(fig, "More updates let the regular model learn 8 generations of Life. Only looped fits reach 32.",
            "Each dot is one fit: 9 training sizes (64 to 16,384 boards) × 4 seeds, scored on 64 held-out boards.",
            y=0.97)
    means = {}
    step = 1.35
    for ax, gen, title in ((axes[0], "8", "Generation 8 (trained range)"),
                           (axes[1], "32", "Generation 32 (4× past training)")):
        for b, (key, label) in enumerate(budgets):
            for a, (arm, name, color) in enumerate(arms):
                vals = np.array([v for s in sizes for v in d[key][arm][s][gen]["exact_out_of_64_by_seed"]]) / 64 * 100
                x0 = b * 3.2 + a * step
                jitter = rng.uniform(-0.26, 0.26, len(vals))
                ax.scatter(x0 + jitter, vals, s=34, color=color, alpha=0.75, edgecolor=SURFACE, linewidth=0.8,
                           zorder=3)
                m = vals.mean()
                means[(gen, key, arm)] = m
                ax.plot([x0 - 0.34, x0 + 0.34], [m, m], color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
                ax.text(x0 + 0.4, m, f"{m:.0f}%", fontsize=10, color=INK, va="center",
                        bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"), zorder=5)
            ax.text(b * 3.2 + step / 2, -14, label, fontsize=10.5, color=INK2, ha="center", va="top")
        ax.set_xticks([0, step, 3.2, 3.2 + step], labels=["Looped", "Regular", "Looped", "Regular"])
        ax.set_xlim(-0.6, 3.2 + step + 0.9)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", visible=False)
        ax.set_title(title, pad=8)
    axes[0].set_ylabel("Held-out boards exactly right")
    fig.text(0.075, 0.025, "Bar = mean. The regular model has 8 blocks, each trained to output one generation, "
             "and repeats its eighth block after generation 8.\nEvery exact regular board at generation 32, at "
             "both budgets, is the same input, whose correct board is empty.", fontsize=9.5, color=INK2,
             va="bottom")
    save(fig, "life-budget.png")
    return means


# --------------------------------------------------------------------------------------
# 5. R1 and R2 on MoEUT 1.04B.
# --------------------------------------------------------------------------------------
def moe_settle():
    m = load("moeut-routes/summary.json")["models"]["1040M"]["r1"]["clean"]
    counts = np.array(m["lenses"]["tuned"]["counts"])  # rows: route settle visit, cols: prediction settle visit
    total = counts.sum()
    pred = np.cumsum(counts.sum(axis=0)) / total * 100
    route = np.cumsum(counts.sum(axis=1)) / total * 100
    overlap = np.array(m["observed_jaccard"]) * 100
    visits = np.arange(1, 10)

    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    fig.subplots_adjust(left=0.1, right=0.72, bottom=0.13, top=0.8)
    heading(fig, "MoEUT fixes its prediction long before it fixes its experts.",
            "MoEUT 1.04B, 4,000 tokens of held-out text, nine visits to the same shared layers.", y=0.97)
    ax.plot(visits, pred, color=BLUE, lw=2.4, marker="o", ms=6, mec=SURFACE, mew=1.5)
    ax.plot(visits, route, color=ORANGE, lw=2.4, marker="o", ms=6, mec=SURFACE, mew=1.5)
    ax.text(5.15, pred[4] + 3, f"{pred[4]:.0f}% of tokens already\npredict their final token", fontsize=10,
            color=INK2, va="bottom", ha="right")
    ax.text(5.0, route[4] + 4, f"{route[4]:.0f}% already use their final experts", fontsize=10, color=INK2,
            va="bottom", ha="center")
    ax.set_xticks(visits)
    ax.set_xlim(0.7, 9.3)
    ax.set_ylim(-3, 104)
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Visit")
    ax.set_ylabel("Tokens already final, from this visit on")
    lab = fig.add_axes([0.74, 0.13, 0.25, 0.67])
    lab.axis("off")
    lab.text(0, 0.98, "Prediction", fontsize=11, weight="bold", color=INK, va="top")
    lab.plot([0, 0.12], [0.885, 0.885], color=BLUE, lw=2.4)
    lab.text(0.16, 0.885, "tuned-lens top token\nequals the final one", fontsize=9.5, color=INK2, va="center")
    lab.text(0, 0.72, "Experts", fontsize=11, weight="bold", color=INK, va="top")
    lab.plot([0, 0.12], [0.625, 0.625], color=ORANGE, lw=2.4)
    lab.text(0.16, 0.625, "selected experts overlap\nthe final set by ≥ 80%", fontsize=9.5, color=INK2,
             va="center")
    lab.text(0, 0.44, "Average overlap with the\nfinal expert set", fontsize=9.5, color=INK2, va="top")
    lab.text(0, 0.30, f"visit 1: {overlap[0]:.0f}%\nvisit 5: {overlap[4]:.0f}%\nvisit 8: {overlap[7]:.0f}%",
             fontsize=9.5, color=INK, va="top")
    lab.set_xlim(0, 1)
    lab.set_ylim(0, 1)
    save(fig, "moe-settle.png")
    return pred, route, overlap


def moe_freeze():
    r2 = load("moeut-routes/summary.json")["models"]["1040M"]["r2"]
    visits = np.arange(1, 10)
    acc = {task: np.array([e["accuracy"] for e in r2["arms"]["set"][task]]) * 100 for task in ("copy", "lookup")}
    clean = {task: r2["clean"][task]["accuracy"] * 100 for task in ("copy", "lookup")}

    fig, ax = plt.subplots(figsize=(8.6, 5.5))
    fig.subplots_adjust(left=0.1, right=0.72, bottom=0.16, top=0.8)
    heading(fig, "Copying fails when expert choices freeze before visit 4.",
            "MoEUT 1.04B. From the marked visit on, every token keeps that visit's expert IDs.", y=0.97)
    ax.plot(visits, acc["copy"], color=BLUE, lw=2.4, marker="o", ms=6, mec=SURFACE, mew=1.5)
    ax.plot(visits, acc["lookup"], color=AQUA, lw=2.4, marker="o", ms=6, mec=SURFACE, mew=1.5)
    ax.text(3.15, 3, "0 of 64 copies", fontsize=10, color=INK2, va="bottom")
    ax.annotate("2 of 64 lookups when\nfrozen at visit 8", (8, acc["lookup"][7]), xytext=(5.1, 12),
                fontsize=10, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xticks(visits, labels=["1", "2", "3", "4", "5", "6", "7", "8", "9\n(no change)"])
    ax.set_xlim(0.7, 9.4)
    ax.set_ylim(-3, 104)
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Visit at which expert IDs freeze")
    ax.set_ylabel("Exact answers")
    lab = fig.add_axes([0.74, 0.16, 0.25, 0.64])
    lab.axis("off")
    lab.plot([0, 0.12], [0.93, 0.93], color=BLUE, lw=2.4)
    lab.text(0.16, 0.93, f"Copy a list\n(clean {clean['copy']:.0f}%)", fontsize=10, color=INK, va="center")
    lab.plot([0, 0.12], [0.76, 0.76], color=AQUA, lw=2.4)
    lab.text(0.16, 0.76, f"Look up a key\n(clean {clean['lookup']:.1f}%)", fontsize=10, color=INK, va="center")
    lab.text(0, 0.6, "Gates are recomputed\nfrom the current scores,\nrestricted to the frozen\nexpert IDs.",
             fontsize=9.5, color=INK2, va="top")
    lab.set_xlim(0, 1)
    lab.set_ylim(0, 1)
    save(fig, "moe-freeze.png")
    return acc, clean


# --------------------------------------------------------------------------------------
# 7. N7: Life below 64 training boards at K4c's budget.
# --------------------------------------------------------------------------------------
def life_small_banks():
    d = load("life-small-banks/summary.json")
    sizes, seeds = d["sizes"], d["seeds"]
    arms = [("tied_every", "Looped", BLUE), ("regular_every", "Regular", ORANGE)]
    x = np.log2(sizes)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.2, top=0.76, wspace=0.08)
    heading(fig, "The looped model learned 8 generations of Life from 8 boards. The regular model needed 64.",
            "Exact held-out boards across 4 seeds × 64 boards, at 16,384 updates per fit. Dots are single seeds.",
            y=0.97)
    totals = {}
    for ax, gen, title in ((axes[0], "8", "Generation 8 (trained range)"),
                           (axes[1], "32", "Generation 32 (4× past training)")):
        if gen == "8":
            ax.axhline(95, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.text(x[-1] + 0.2, 92, "95%\ncutoff", fontsize=9.5, color=INK2, va="top")
        for a, (arm, name, color) in enumerate(arms):
            total = np.array([d["totals_out_of_256"][arm][str(s)][gen] for s in sizes]) / 256 * 100
            totals[(gen, arm)] = total
            offset = (a - 0.5) * 0.12
            for s in sizes:
                vals = np.array([d["fits"][f"{seed}-{s}-{arm}-16384-0.002"][gen] for seed in seeds]) / 64 * 100
                ax.scatter(np.full(len(vals), np.log2(s) + offset), vals, s=22, color=color, alpha=0.45,
                           edgecolor="none", zorder=2)
            ax.plot(x + offset, total, color=color, lw=2.4, marker="o", ms=7, mec=SURFACE, mew=1.5, zorder=3)
        ax.set_xticks(x, labels=[str(s) for s in sizes])
        ax.set_xlim(x[0] - 0.4, x[-1] + 0.75)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Distinct training boards")
        ax.set_title(title, pad=8)
    axes[0].set_ylabel("Held-out boards exactly right")
    ax = axes[0]
    for xc, yc, color in ((np.log2(8) - 0.06, totals[("8", "tied_every")][1], BLUE),
                          (np.log2(64) + 0.06, totals[("8", "regular_every")][-1], ORANGE)):
        ax.scatter([xc], [yc], s=190, facecolor="none", edgecolor=color, linewidth=1.8, zorder=4)
    ax.text(3.45, 30, "First size at or above 95%\nLooped: 8 boards (249 of 256)\nRegular: 64 boards (250 of 256)",
            fontsize=10, color=INK, va="center", linespacing=1.5)
    ax.text(np.log2(4) + 0.4, 1.5, "Regular, 4 boards: 0 of 256", fontsize=9.5, color=INK2, va="bottom")
    lab = axes[1]
    lab.text(np.log2(8) + 0.12, totals[("32", "tied_every")][1] + 2, "Looped 78 of 256", fontsize=9.5,
             color=INK2, va="bottom")
    lab.text(np.log2(64) - 0.1, totals[("32", "tied_every")][-1] + 6, "74 of 256", fontsize=9.5, color=INK2,
             ha="right", va="bottom")
    handles = [Line2D([], [], color=BLUE, lw=2.4, marker="o", label="Looped, one shared block"),
               Line2D([], [], color=ORANGE, lw=2.4, marker="o", label="Regular, a target at every layer")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.07, 0.0), ncol=2, fontsize=10.5)
    fig.text(0.975, 0.025, "Same batches, schedule and learning rate in each looped and regular pair. "
             "Two Kaggle T4s, FP16.", fontsize=9.5, color=INK2, ha="right", va="bottom")
    save(fig, "life-small-banks.png")
    return {k: np.round(v, 1).tolist() for k, v in totals.items()}


# --------------------------------------------------------------------------------------
# 8. Released models run past their trained depth on 20 short prompts.
# --------------------------------------------------------------------------------------
def answer_depth():
    d = load("ouro-depth-sweep/summary.json")["models"]
    seed = "17"
    # name, color, trained-depth label, label position (x, y, ha)
    models = [("ouro", "Ouro-1.4B", BLUE, "trained at 4 loops", (5.0, 21.0, "left")),
              ("huginn", "Huginn-0125", AQUA, "trained depth averages 32", (128, 7.6, "right")),
              ("qwen", "Qwen2.5-1.5B, regular", ORANGE, "native single pass", (9.5, 2.0, "left"))]
    label_color = {"ouro": BLUE, "huginn": "#11845b", "qwen": ORANGE}  # darker aqua for text contrast

    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.2, top=0.82)
    heading(fig, "Ouro and Qwen fall to 1 and 0 past their trained depth. Huginn keeps 6 to 128 loops.",
            "Correct answers on 20 short prompts (capitals, chemical symbols, arithmetic), seed 17.", y=0.97)
    counts = {}
    for key, name, color, trained, (lx, ly, ha) in models:
        arm = d[key]["plain"]
        depths = sorted(int(k) for k in arm["depths"])
        y = [arm["depths"][str(k)]["failure_counts"][seed].get("correct", 0) for k in depths]
        counts[key] = dict(zip(depths, y))
        x = np.log2(depths)
        ax.plot(x, y, color=color, lw=2.6, marker="o", ms=6.5, mec=SURFACE, mew=1.4, zorder=3)
        ref = arm["reference"]
        ax.scatter([np.log2(ref)], [counts[key][ref]], s=260, facecolor="none", edgecolor=color,
                   linewidth=2.0, zorder=4)
        ax.text(np.log2(lx), ly, name, fontsize=11.5, weight="bold", color=label_color[key],
                ha=ha, va="bottom")
        ax.text(np.log2(lx), ly - 0.25, f"ring: {trained}", fontsize=10, color=INK2, ha=ha, va="top")
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks(np.log2(ticks), labels=[str(t) for t in ticks])
    ax.set_xlim(-0.3, 7.3)
    ax.set_ylim(-1, 23.5)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Loops through the shared block (Qwen: passes through its middle 14 layers)")
    ax.set_ylabel("Correct answers out of 20")
    fig.text(0.09, 0.025, "Ouro and Qwen give the same counts on all three seeds. Huginn's other seeds differ by "
             "at most 2 below 32 loops\nand give the same 6 correct answers at 32, 64 and 128 loops.",
             fontsize=9.5, color=INK2, va="bottom")
    save(fig, "answer-depth.png")
    return counts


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
    state_anchor()
    state_anchor_post()
    print("question swap share at 0, 1, 2 loops:", question_swap())
    print("rule110 wrong % at step 8 and 72:", rule110())
    print("life means:", life_budget())
    print("moe settle:", [np.round(v, 1).tolist() for v in moe_settle()])
    print("moe freeze:", moe_freeze())
    print("life small banks:", life_small_banks())
    print("answer depth:", answer_depth())
    answer_depth_post()
    llama_depth_post()
