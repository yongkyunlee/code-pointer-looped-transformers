"""Diagrams and result charts for posts/2026/40_en_loop_transformers.md.

Run with the loop-mac environment:
    ~/.venvs/loop-mac/bin/python experiments/loop-transformer/post-figures/primer_figures.py

Diagrams are drawn from the architecture descriptions in the post. The charts read the saved
results named in each function.
Writes PNGs into posts/2026/images/40_loop_transformers/.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent.parent
OUT = REPO / "posts" / "2026" / "images" / "40_loop_transformers"
OUT.mkdir(parents=True, exist_ok=True)

# Palette shared with figures.py: blue = looped / re-reads, orange = regular / reads once.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_L, ORANGE_L, AQUA_L = "#d7e6f8", "#fbe0d4", "#d3f0e5"
RED, RED_L = "#d03b3b", "#f6d6d6"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, PAPER = "#e1e0d9", "#c3c2b7", "#ffffff"
GRAY_L, GRAY = "#efeee9", "#a8a69e"
PURPLE, PURPLE_L = "#7b5cc4", "#e6defa"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.facecolor": PAPER,
})


# ---------------------------------------------------------------- helpers
def canvas(w, h):
    """A figure whose data coordinates are pixels at 100 per inch, origin top-left."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec=None, text=None, color=INK, size=11, weight="normal", r=6, lw=1.2, ha="center", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or fc, lw=lw, **kw))
    if text is not None:
        tx = x + w / 2 if ha == "center" else x + 10
        ax.text(tx, y + h / 2, text, ha=ha, va="center", color=color, fontsize=size, weight=weight,
                linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.6, style="-|>", ls="-", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def text(ax, x, y, s, size=11, color=INK, weight="normal", ha="left", va="center", style="normal", **kw):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, style=style,
            linespacing=1.35, **kw)


def title(ax, s, sub=None, x=30, y=34):
    """Post figures carry no drawn title: the post's prose says what each figure shows.
    save() trims the empty band this leaves at the top."""


def trim_top(path, margin=40):
    """Drop the empty band above the first drawn row, keeping a small margin."""
    from PIL import Image
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image).astype(int)
    drawn = (np.abs(pixels - pixels[0, 0]).max(axis=2) > 12).any(axis=1)
    top = max(0, int(np.argmax(drawn)) - margin)
    image.crop((0, top, image.width, image.height)).save(path)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    trim_top(OUT / name)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 02 layers and loops
def layers_and_loops():
    """Two panels with the same rows and columns, so a reader compares them cell by cell.
    Top, a regular stack of six layers with their own weights. Bottom, a block of layers A
    and B run three times. Both make six layer passes and a hidden state after each one;
    only the weights differ. Drawn at figure 01's width so it reads on a phone."""
    W, H = 610, 500
    fig, ax = canvas(W, H)
    toks = ["The", "capital", "of", "Korea", "is"]
    rh, rg = 22, 6                       # row height and gap
    sw = 14                              # hidden-state square
    lw_, seg = 22, 58                    # layer bar width, one layer + state step
    x_tok, x_h0 = 16, 78
    shades = ["#fbe0d4", "#f8c9b3", "#f5b598", "#f19d78", "#ee8558", "#eb6834"]
    blues = {"A": (BLUE_L, INK), "B": ("#8fb8e8", INK)}

    def panel(y0, head, color, layers):
        text(ax, x_tok, y0, head, size=13, weight="bold", color=color)
        top = y0 + 46
        rows = [top + i * (rh + rg) for i in range(len(toks))]
        bottom = rows[-1] + rh
        for t, ry in zip(toks, rows):
            text(ax, x_tok, ry + rh / 2, t, size=10.5, weight="bold")
        xs = [x_h0 + k * seg for k in range(len(layers) + 1)]          # state columns
        for k, x in enumerate(xs):
            text(ax, x + sw / 2, top - 15, f"h{'₀₁₂₃₄₅₆'[k]}", size=11.5, color=INK2, ha="center")
            for ry in rows:
                fc, ec = (GRAY_L, GRAY) if k == 0 else ("#e8f0fb", BLUE)
                ax.add_patch(FancyBboxPatch((x, ry + (rh - sw) / 2), sw, sw, boxstyle="round,pad=0,rounding_size=3",
                                            fc=fc, ec=ec, lw=1))
        for k, (name, fc, tc) in enumerate(layers):
            lx = xs[k] + sw + (seg - sw - lw_) / 2
            box(ax, lx, top - 4, lw_, bottom - top + 8, fc, color, name, size=11, weight="bold", color=tc, r=5)
            for ry in rows:
                arrow(ax, xs[k] + sw + 2, ry + rh / 2, lx - 1, ry + rh / 2, color=INK2, lw=1.1, ms=8)
                arrow(ax, lx + lw_ + 1, ry + rh / 2, xs[k + 1] - 2, ry + rh / 2, color=INK2, lw=1.1, ms=8)
        # only the last row goes to the head
        hx, hy = xs[-1] + sw + 14, rows[-1] + rh / 2
        arrow(ax, xs[-1] + sw + 2, hy, hx, hy, ms=9)
        box(ax, hx, hy - 15, 70, 30, AQUA_L, AQUA, "LM head", size=10.5)
        arrow(ax, hx + 70, hy, hx + 84, hy, ms=9)
        text(ax, hx + 87, hy, "Seoul", size=11.5, weight="bold", color=AQUA)
        return xs, top, bottom

    reg = [(str(i + 1), shades[i], INK if i < 4 else "white") for i in range(6)]
    panel(28, "Regular: 6 layers, each with its own weights", ORANGE, reg)
    loop = [(n, *blues[n]) for n in "ABABAB"]
    xs, top, bottom = panel(256, "Loop: layers A and B run 3 times", BLUE, loop)
    for p in range(3):                                                   # loop braces
        xa, xb = xs[2 * p] + sw + 4, xs[2 * p + 2] - 4
        yb = bottom + 10
        ax.plot([xa, xa, xb, xb], [yb, yb + 6, yb + 6, yb], color=BLUE, lw=1.4)
        text(ax, (xa + xb) / 2, yb + 20, f"loop {p + 1}", size=10.5, color=BLUE, weight="bold", ha="center")
    save(fig, "02_layers_and_loops.png")


# ---------------------------------------------------------------- 07 re-read vs read-once
def reread_vs_once():
    """Two columns that flow downward on the same rows: a read-once loop and a re-reading loop.

    Narrow enough to read on a phone."""
    W, H = 640, 550
    fig, ax = canvas(W, H)
    bw, bh, step, size = 240, 50, 78, 13
    lx, rx, top = 24, 344, 80
    row = [top + k * step for k in range(6)]
    cxl, cxr = lx + bw / 2, rx + bw / 2

    text(ax, lx, 40, "Read once", size=15, weight="bold", color=ORANGE)
    text(ax, rx, 40, "Re-read every loop", size=15, weight="bold", color=BLUE)

    # read once
    box(ax, lx, row[0], bw, bh, GRAY_L, GRAY, "input", size=size)
    arrow(ax, cxl, row[0] + bh, cxl, row[2], color=ORANGE)
    for k in range(3):
        box(ax, lx, row[2 + k], bw, bh, ORANGE_L, ORANGE, f"loop {k + 1}", size=size)
        arrow(ax, cxl, row[2 + k] + bh, cxl, row[3 + k], color=ORANGE)
    box(ax, lx, row[5], bw, bh, AQUA_L, AQUA, "LM head", size=size)

    # re-read
    rw = bw - 40  # leave room on the right for the encoded-input line
    box(ax, rx, row[0], rw, bh, GRAY_L, GRAY, "input", size=size)
    box(ax, rx, row[1], rw, bh, PURPLE_L, PURPLE, "prelude", size=size)
    arrow(ax, rx + rw / 2, row[0] + bh, rx + rw / 2, row[1])
    for k in range(3):
        box(ax, rx, row[2 + k], rw, bh, BLUE_L, BLUE, f"loop {k + 1}", size=size)
    box(ax, rx, row[5], rw, bh, AQUA_L, AQUA, "coda, LM head", size=size)
    for k in range(1, 5):
        arrow(ax, rx + rw / 2, row[k] + bh, rx + rw / 2, row[k + 1], color=BLUE)
    bus = rx + rw + 26
    ax.plot([rx + rw, bus, bus], [row[1] + bh / 2, row[1] + bh / 2, row[4] + bh / 2], color=PURPLE, lw=2,
            solid_capstyle="round")
    for k in range(3):
        arrow(ax, bus, row[2 + k] + bh / 2, rx + rw, row[2 + k] + bh / 2, color=PURPLE, lw=2)
    text(ax, bus + 12, (row[1] + row[4] + bh) / 2, "encoded input", size=12, color=PURPLE, rotation=-90,
         ha="center")
    save(fig, "07_reread_vs_once.png")


# ---------------------------------------------------------------- 08 training unrolled
def training_unrolled():
    """Two columns that flow downward on the same rows, like figure 07: a shared layer run four
    times, whose four gradients merge into one update, against four layers with one update each.

    Narrow enough to read on a phone."""
    W, H = 688, 560
    fig, ax = canvas(W, H)
    sub = "₁₂₃₄"
    bw, bh, step, size = 150, 46, 68, 13
    regular_x, loop_x, top = 12, 368, 66
    row = [top + k * step for k in range(6)]

    def column(x, looped):
        c, cl = (BLUE, BLUE_L) if looped else (ORANGE, ORANGE_L)
        cx = x + bw / 2
        box(ax, x, row[0], bw, bh, GRAY_L, GRAY, "h₀", size=size)
        for k in range(4):
            weight = "θ" if looped else f"θ{sub[k]}"
            lab = f"h{sub[k]} = block(h{'₀₁₂₃'[k]}, {weight})"
            box(ax, x, row[1 + k], bw, bh, cl, c, lab, size=size)
        box(ax, x, row[5], bw, bh, RED_L, RED, "loss L", size=size, weight="bold")
        for k in range(5):
            arrow(ax, cx, row[k] + bh, cx, row[k + 1], color=INK2)

    text(ax, loop_x, 34, "Looped Transformer", size=15, weight="bold", color=BLUE)
    text(ax, regular_x, 34, "Regular Transformer", size=15, weight="bold", color=ORANGE)
    column(loop_x, True)
    column(regular_x, False)

    # looped: each use gives a gradient, and all four merge into one update
    gx, bus = loop_x + bw + 48, loop_x + bw + 110
    ub_y, ub_h = row[5] + bh + 30, 50
    for k in range(4):
        y = row[1 + k] + bh / 2
        arrow(ax, loop_x + bw + 4, y, gx - 18, y, color=BLUE, lw=1.4, ls="--", ms=11)
        text(ax, gx, y, f"g{sub[k]}", size=14, color=BLUE, weight="bold", ha="center")
        ax.plot([gx + 18, bus], [y, y], color=BLUE, lw=1.6)
    ax.plot([bus, bus], [row[1] + bh / 2, ub_y - 14], color=BLUE, lw=1.6)
    arrow(ax, bus, ub_y - 14, bus, ub_y, color=BLUE, lw=1.6)
    box(ax, loop_x, ub_y, bus - loop_x + 50, ub_h, BLUE, BLUE, "θ ← θ − η·(g₁ + g₂ + g₃ + g₄)", color="white",
        size=13.5, weight="bold")

    # regular: each layer gets its own gradient and its own update
    ux, uw = regular_x + bw + 34, 138
    for k in range(4):
        y = row[1 + k] + bh / 2
        arrow(ax, regular_x + bw + 4, y, ux, y, color=ORANGE, lw=1.4, ls="--", ms=11)
        box(ax, ux, y - 19, uw, 38, ORANGE_L, ORANGE, f"θ{sub[k]} ← θ{sub[k]} − η·g{sub[k]}", size=12.5)

    save(fig, "08_training_unrolled.png")


# ---------------------------------------------------------------- 09 training choices
def training_choices():
    """Two stacked panels, narrow enough to read on a phone: which loops get a loss, and how many
    loops each training batch runs (Ouro fixed at 4, Huginn sampled around 32)."""
    W, H = 688, 820
    fig, ax = canvas(W, H)
    # top: which loops get a loss
    x0, bw, gap = 14, 130, 40
    text(ax, x0, 34, "Loss on the last loop or on every loop", size=16, weight="bold")
    for r, (lab, every) in enumerate([("Final loss: only the last loop is graded", False),
                                      ("Loss at every loop: each loop is graded (Ouro)", True)]):
        yy = 84 + r * 150
        text(ax, x0, yy, lab, size=13.5, color=INK2)
        for k in range(4):
            x = x0 + k * (bw + gap)
            box(ax, x, yy + 22, bw, 50, BLUE_L, BLUE, f"loop {k + 1}", size=14)
            if k < 3:
                arrow(ax, x + bw, yy + 47, x + bw + gap, yy + 47, color=BLUE)
            if every or k == 3:
                box(ax, x + 25, yy + 92, 80, 34, RED_L, RED, "loss", size=13.5, weight="bold")
                arrow(ax, x + bw / 2, yy + 72, x + bw / 2, yy + 92, color=RED, lw=1.4)
    # bottom: loops per training batch, simulating Huginn's sampler (mean 32)
    text(ax, x0, 420, "Loops per batch: Ouro fixed, Huginn random", size=16, weight="bold")
    ax2 = fig.add_axes([0.04, 0.09, 0.92, 0.36])
    rng = np.random.default_rng(0)
    t, s, sigma = 32 - 8, 8, 0.5
    mu = np.log(t + s) - sigma ** 2 / 2
    p = rng.poisson(rng.lognormal(mu, sigma, 200_000)) + 1
    ax2.hist(p[p <= 100], bins=np.arange(0, 101, 2), color=BLUE, alpha=0.85,
             label="Huginn: random count per batch")
    top = ax2.get_ylim()[1]
    ax2.set_ylim(0, top * 1.12)
    ax2.axvline(4, color=ORANGE, lw=3.5, label="Ouro: every batch runs 4")
    ax2.axvline(32, color=INK, lw=1.6, ls="--", label="Huginn average: 32")
    ax2.legend(loc="upper right", fontsize=13, frameon=False, handlelength=1.6, borderaxespad=0.2)
    ax2.set_yticks([])
    ax2.set_ylabel("Share of batches", fontsize=14)
    ax2.set_xlim(0, 100)
    ax2.tick_params(axis="x", labelsize=13)
    ax2.set_xlabel("Loops in one training batch", fontsize=14)
    save(fig, "09_training_choices.png")


def state_swap():
    """Post figure 70: the path-independence swap in a read-once and a re-reading model, on the rows of figure 07."""
    W, H = 640, 650
    fig, ax = canvas(W, H)
    bw, bh, step, size = 240, 50, 82, 13
    lx, rx, top = 24, 344, 96
    row = [top + k * step for k in range(7)]

    text(ax, lx, 40, "Read once (Ouro)", size=15, weight="bold", color=ORANGE)
    text(ax, rx, 40, "Re-read every loop", size=15, weight="bold", color=BLUE)
    text(ax, rx, 66, "Huginn, Recurrent Llama", size=12, color=INK2)

    swap_text = "swap in the loop-8 state\nof “The capital of Japan is”"
    for x, w, c, cl, reread in ((lx, bw, ORANGE, ORANGE_L, False), (rx, bw - 40, BLUE, BLUE_L, True)):
        cx = x + w / 2
        box(ax, x, row[0], w, bh, GRAY_L, GRAY, "“The capital of France is”", size=12)
        if reread:
            box(ax, x, row[1], w, bh, PURPLE_L, PURPLE, "prelude", size=size)
            arrow(ax, cx, row[0] + bh, cx, row[1])
            arrow(ax, cx, row[1] + bh, cx, row[2], color=c)
        else:
            arrow(ax, cx, row[0] + bh, cx, row[2], color=c)
        box(ax, x, row[2], w, bh, cl, c, "loops 1 to 8", size=size)
        arrow(ax, cx, row[2] + bh, cx, row[3], color=c)
        box(ax, x, row[3], w, bh + 6, RED_L, RED, swap_text, color=RED, size=11)
        arrow(ax, cx, row[3] + bh + 6, cx, row[4], color=RED)
        box(ax, x, row[4], w, bh, cl, c, "loops 9 to 64", size=size)
        arrow(ax, cx, row[4] + bh, cx, row[5], color=c)
        box(ax, x, row[5], w, bh, AQUA_L, AQUA, "coda, LM head" if reread else "LM head", size=size)
        arrow(ax, cx, row[5] + bh, cx, row[6] - 4, color=INK2)
    text(ax, lx + bw / 2, row[6] + 14, "Tokyo, later neither", size=14, weight="bold", color=RED, ha="center")
    text(ax, rx + (bw - 40) / 2, row[6] + 14, "Paris", size=14, weight="bold", color=AQUA, ha="center")

    rw = bw - 40
    bus = rx + rw + 26
    ax.plot([rx + rw, bus, bus], [row[1] + bh / 2, row[1] + bh / 2, row[4] + bh / 2], color=PURPLE, lw=2,
            solid_capstyle="round")
    for k in (2, 4):
        arrow(ax, bus, row[k] + bh / 2, rx + rw, row[k] + bh / 2, color=PURPLE, lw=2)
    text(ax, bus + 12, (row[1] + row[4] + bh) / 2, "encoded “France” input", size=12, color=PURPLE,
         rotation=-90, ha="center")
    save(fig, "70_state_swap.png")


def input_interventions():
    """Post figure 71: removing the re-read input from Recurrent Llama 4 and adding the input to Ouro, on the rows of figure 70."""
    W, H = 640, 590
    fig, ax = canvas(W, H)
    bw, bh, step, size = 180, 50, 82, 13
    lx, rx, top = 24, 344, 96
    row = [top + k * step for k in range(6)]

    text(ax, lx, 40, "Removing the input", size=15, weight="bold", color=BLUE)
    text(ax, lx, 66, "Recurrent Llama 4, trained to re-read", size=12, color=INK2)
    text(ax, rx, 40, "Adding the input", size=15, weight="bold", color=ORANGE)
    text(ax, rx, 66, "Ouro, trained to read once", size=12, color=INK2)

    for x, c, cl, second, last in ((lx, BLUE, BLUE_L, "prelude", "coda, LM head"),
                                   (rx, ORANGE, ORANGE_L, "embedding", "LM head")):
        cx = x + bw / 2
        box(ax, x, row[0], bw, bh, GRAY_L, GRAY, "input", size=size)
        box(ax, x, row[1], bw, bh, PURPLE_L, PURPLE, second, size=size)
        arrow(ax, cx, row[0] + bh, cx, row[1])
        box(ax, x, row[2], bw, bh, cl, c, "loops 1 to 8", size=size)
        box(ax, x, row[3], bw, bh, cl, c, "loops 9 to 64", size=size)
        box(ax, x, row[4], bw, bh, AQUA_L, AQUA, last, size=size)
        for k in range(1, 4):
            arrow(ax, cx, row[k] + bh, cx, row[k + 1], color=c)

    # Recurrent Llama 4: the encoded input reaches loops 1 to 8, zeros reach loops 9 to 64.
    bus = lx + bw + 26
    mid = lambda k: row[k] + bh / 2
    ax.plot([lx + bw, bus, bus], [mid(1), mid(1), mid(2)], color=PURPLE, lw=2, solid_capstyle="round")
    arrow(ax, bus, mid(2), lx + bw, mid(2), color=PURPLE, lw=2)
    text(ax, bus + 10, (mid(1) + mid(2)) / 2, "input", size=12, color=PURPLE)
    box(ax, bus - 6, mid(3) - 14, 50, 28, PAPER, MUTED, "zeros", size=11.5, color=INK2, lw=1, ls=(0, (3, 2)))
    arrow(ax, bus - 6, mid(3), lx + bw, mid(3), color=MUTED, lw=2, ls=(0, (3, 2)))

    # Ouro: input embeddings times alpha, added to the state before every loop.
    bus = rx + bw + 26
    ax.plot([rx + bw, bus, bus], [mid(1), mid(1), mid(3)], color=PURPLE, lw=2, ls=(0, (4, 2)))
    for k in (2, 3):
        arrow(ax, bus, mid(k), rx + bw, mid(k), color=PURPLE, lw=2, ls=(0, (4, 2)))
    text(ax, bus + 10, (mid(1) + mid(3)) / 2, "input × α,\nadded", size=12, color=PURPLE)

    text(ax, lx, row[5] + 10, "0.1% change grows 23.9×\n0 of 300 recover from a swap", size=12.5,
         weight="bold", color=RED, va="top")
    text(ax, rx, row[5] + 10, "change still grows at every α\n0 of 300 recover from a swap", size=12.5,
         weight="bold", color=RED, va="top")
    for x in (lx, rx):
        arrow(ax, x + bw / 2, row[4] + bh, x + bw / 2, row[5] + 4, color=INK2)
    save(fig, "71_input_interventions.png")


def two_hop_by_loop():
    d = json.loads((ROOT / "two-hop-facts" / "diagnostics.json").read_text())["two-hop-raw-thf3/ouro26/twohopfact"]
    loops = [1, 2, 3, 4, 6, 8]
    both = [100 * d["both_on_eligible"][str(l)] for l in loops]
    twohop = [19.2, 45.5, 65.3, 73.1, 69.5, 65.3]  # eligible two-hop accuracy, 00zzzo results table (rerun)
    gold = "#b8860b"
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=100)
    fig.subplots_adjust(left=0.1, right=0.7, top=0.95, bottom=0.24)
    ax.axvspan(0.7, 4.3, color=GRAY_L, zorder=0)
    ax.text(0.85, 106, "trained depth (up to 4 loops)", fontsize=11, color=MUTED, va="center")
    ax.plot(loops, both, color=gold, lw=3, marker="o", ms=7, zorder=3)
    ax.plot(loops, twohop, color=PURPLE, lw=3, marker="o", ms=7, zorder=3)
    # direct labels at the right end, at fixed heights so they never collide
    lab = dict(fontsize=12.5, va="center", ha="left", weight="bold", clip_on=False)
    ax.text(8.35, 77, "Both separate\nanswers correct", color=gold, **lab)
    ax.text(8.35, 62, "Combined\nanswer correct", color=PURPLE, **lab)
    ax.set_xticks(loops)
    ax.set_xlim(0.7, 8.3)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(labelsize=12)
    ax.set_xlabel("Loops", fontsize=13, labelpad=2)
    ax.set_ylabel("Questions (%)", fontsize=13)
    ax.grid(axis="y", color=GRID)
    fig.savefig(OUT / "36_two_hop_by_loop.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    trim_top(OUT / "36_two_hop_by_loop.png")
    plt.close(fig)
    print("wrote", OUT / "36_two_hop_by_loop.png")


def moe_in_loop():
    """Phone width: each loop is one row, attention -> router -> 16 experts (4 × 4) -> weighted sum,
    and a dashed return carries the new state into the same layer for loop 2."""
    W, H = 680, 500
    fig, ax = canvas(W, H)
    eb, eg = 34, 4                           # expert box size and gap
    grid_w = 4 * eb + 3 * eg
    xs = {"state": 20, "attn": 128, "router": 236}
    gx = 352                                 # expert grid left edge
    sx = gx + grid_w + 26                    # weighted-sum box left edge
    for lp in range(2):
        y = 46 + lp * 262                    # top of the row's boxes
        cy = y + grid_w / 2
        text(ax, 20, y - 22, f"Loop {lp + 1}", size=14, weight="bold", color=BLUE)
        bh = 96
        box(ax, xs["state"], cy - bh / 2, 86, bh, GRAY_L, GRAY,
            "new state" if lp else "token\nstate", size=12)
        box(ax, xs["attn"], cy - bh / 2, 86, bh, BLUE_L, BLUE, "attention", size=12)
        box(ax, xs["router"], cy - bh / 2, 94, bh, "#fff3d6", "#c99a1d", "router\nscores\n16 experts", size=12)
        for a_, b_ in ((xs["state"] + 86, xs["attn"]), (xs["attn"] + 86, xs["router"]),
                       (xs["router"] + 94, gx - 4)):
            arrow(ax, a_ + 2, cy, b_ - 2, cy, ms=12)
        chosen = [2, 11] if lp == 0 else [5, 11]
        for e in range(16):
            r, c = divmod(e, 4)
            on = e in chosen
            box(ax, gx + c * (eb + eg), y + r * (eb + eg), eb, eb, BLUE if on else "#f4f4f1",
                BLUE if on else AXIS, f"E{e + 1}", size=11, color="white" if on else MUTED,
                weight="bold" if on else "normal", r=4)
        text(ax, gx + grid_w / 2, y + grid_w + 18, f"picks E{chosen[0] + 1}, E{chosen[1] + 1}", size=12.5,
             weight="bold", color=BLUE, ha="center")
        arrow(ax, gx + grid_w + 4, cy, sx - 2, cy, ms=12)
        box(ax, sx, cy - 48, W - 20 - sx, 96, AQUA_L, AQUA, "weighted sum\nof the 2\n+ residual", size=12)
    # return path: from the loop-1 sum box down and back to the loop-2 state box
    rx = sx + (W - 20 - sx) / 2
    y1 = 46 + grid_w / 2 + 48
    yr = 46 + grid_w + 42
    ax.plot([rx, rx, 96], [y1, yr, yr], color=BLUE, lw=1.6, ls="--")
    arrow(ax, 96, yr, 96, 46 + 262 + grid_w / 2 - 50, color=BLUE, lw=1.6, ls="--", ms=12)
    text(ax, 116, yr + 18, "the new state goes back into the same layer", size=12, color=BLUE)
    save(fig, "37_moe_in_loop.png")


# ---------------------------------------------------------------- 01 architecture overview
def architecture_overview():
    """Narrow, vertical layout so it reads at phone width. The loop column is drawn unrolled,
    row for row against the regular stack, and the dashed outline names what "block" means:
    the group of layers that repeats together."""
    W, H = 520, 556
    fig, ax = canvas(W, H)
    shades = ["#fbe0d4", "#f8c9b3", "#f5b598", "#f19d78", "#ee8558", "#eb6834"]
    blues = {"A": (BLUE_L, INK), "B": ("#8fb8e8", INK)}
    bw, bh, step, top = 150, 38, 54, 70
    rx, lx = 24, 290                        # left edges of the regular and loop columns
    rc, lc = rx + bw / 2, lx + bw / 2

    def ry(i):
        return top + i * step

    text(ax, rc, 32, "Regular", size=16, weight="bold", color=ORANGE, ha="center")
    text(ax, lc, 32, "Loop", size=16, weight="bold", color=BLUE, ha="center")
    for cx, x in ((rc, rx), (lc, lx)):
        box(ax, x, ry(0), bw, bh, GRAY_L, GRAY, "embedding", size=13)
        box(ax, x, ry(7), bw, bh, AQUA_L, AQUA, "LM head", size=13)
        for i in range(7):
            arrow(ax, cx, ry(i) + bh, cx, ry(i + 1), ms=11)
    for i in range(6):
        box(ax, rx, ry(i + 1), bw, bh, shades[i], ORANGE, f"layer {i + 1}", size=13,
            color=INK if i < 4 else "white")
    # loop column: the block (layers A and B) unrolled three times
    for p in range(3):
        y0 = ry(1 + 2 * p)
        ax.add_patch(FancyBboxPatch((lx - 10, y0 - 5), bw + 20, step + bh + 10,
                                    boxstyle="round,pad=0,rounding_size=8", fc="none", ec=BLUE,
                                    lw=1.6, ls=(0, (4, 3))))
        text(ax, lx - 20, y0 + (step + bh) / 2, f"block\n(pass {p + 1})", size=12, color=BLUE, weight="bold", ha="right")
        for k, name in enumerate("AB"):
            fc, tc = blues[name]
            box(ax, lx, y0 + k * step, bw, bh, fc, BLUE, f"layer {name}", size=13, color=tc)
    # brace on the right: the three passes are one block run r times
    bx, b0, b1 = lx + bw + 22, ry(1) - 5, ry(6) + bh + 5
    ax.plot([bx, bx + 8, bx + 8, bx], [b0, b0, b1, b1], color=BLUE, lw=1.6)
    text(ax, bx + 20, (b0 + b1) / 2, "same block, run r = 3 times", size=12, color=BLUE, rotation=-90,
         ha="center", weight="bold")
    # one label under each column
    yt = ry(7) + bh + 34
    text(ax, rc, yt, "6 layers, run once", size=13, weight="bold", ha="center")
    text(ax, lc, yt, "2 layers, run r times", size=13, weight="bold", ha="center")
    save(fig, "01_architecture_overview.png")


# ---------------------------------------------------------------- 04 detailed architecture: the Llama pair
def architecture_detail():
    """The two Llama-3.2-1B models from the same parent, drawn at phone width. The regular model is
    one stack of 16 layers; the looped model has a prelude, an adapter, a shared core that repeats
    r times and a coda. Boxes line up so the 16 regular layers sit beside prelude, core and coda."""
    W, H = 624, 520
    fig, ax = canvas(W, H)
    gap = 20

    def down(x, y1, y2, color=INK2):
        arrow(ax, x, y1, x, y2, color=color, ms=10, lw=1.4)

    def two_line(x, y, w, h, fc, ec, head, sub, hc=INK, lw=1.2):
        box(ax, x, y, w, h, fc, ec, None, lw=lw)
        text(ax, x + w / 2, y + h / 2 - 9, head, size=12, weight="bold", ha="center", color=hc)
        text(ax, x + w / 2, y + h / 2 + 11, sub, size=10.5, ha="center", color=INK2)

    # right column first: its boxes set the rows
    rx, rw = 256, 200
    rc = rx + rw / 2
    text(ax, rx, 24, "Looped Llama", size=13, weight="bold", color=BLUE)
    y = 50
    box(ax, rx, y, rw, 34, GRAY_L, GRAY, "embedding", size=11.5)
    emb_y = y
    down(rc, y + 34, y + 34 + gap); y += 34 + gap
    pre_y = y
    two_line(rx, y, rw, 52, PURPLE_L, PURPLE, "prelude · 4 layers", "run once")
    down(rc, y + 52, y + 52 + gap, PURPLE); y += 52 + gap
    ad_y = y
    box(ax, rx, y, rw, 34, "#ffffff", BLUE, "adapter", size=11.5)
    down(rc, y + 34, y + 34 + gap, BLUE); y += 34 + gap
    core_y = y
    two_line(rx, y, rw, 58, BLUE_L, BLUE, "core · 6 layers", "shared weights", hc=BLUE, lw=2)
    down(rc, y + 58, y + 58 + gap + 6, BLUE); y += 58 + gap + 6
    two_line(rx, y, rw, 52, PURPLE_L, PURPLE, "coda · 4 layers", "run once")
    coda_end = y + 52
    down(rc, y + 52, y + 52 + gap); y += 52 + gap
    head_y = y
    box(ax, rx, y, rw, 34, AQUA_L, AQUA, "LM head", size=11.5)
    # loop-back from core to adapter (inner line) and the encoded input into the adapter on every
    # loop (outer line); both enter the adapter from the right and do not cross
    lbx = rx + rw + 20
    ax.plot([rx + rw, lbx, lbx], [core_y + 29, core_y + 29, ad_y + 24], color=BLUE, lw=2)
    arrow(ax, lbx, ad_y + 24, rx + rw, ad_y + 24, color=BLUE, lw=2, ms=11)
    text(ax, lbx + 8, (ad_y + 24 + core_y + 29) / 2, "× r", size=13, weight="bold", color=BLUE)
    ex = rx + rw + 44
    ax.plot([rx + rw, ex, ex], [pre_y + 26, pre_y + 26, ad_y + 10], color=PURPLE, lw=1.6)
    arrow(ax, ex, ad_y + 10, rx + rw, ad_y + 10, color=PURPLE, lw=1.6, ms=10)
    text(ax, ex + 8, (pre_y + 26 + ad_y + 10) / 2, "encoded input,\nevery loop", size=10.5, color=PURPLE)
    yb = head_y + 34 + 30
    text(ax, rx, yb, "14 stored layers", size=12, weight="bold")
    text(ax, rx, yb + 22, "4 + 6r + 4 layer passes", size=11, color=INK2)

    # left column: the regular Llama, 16 layers beside prelude to coda
    lx, lw_ = 24, 200
    lc = lx + lw_ / 2
    text(ax, lx, 24, "Regular Llama", size=13, weight="bold", color=ORANGE)
    box(ax, lx, emb_y, lw_, 34, GRAY_L, GRAY, "embedding", size=11.5)
    down(lc, emb_y + 34, pre_y)
    two_line(lx, pre_y, lw_, coda_end - pre_y, ORANGE_L, ORANGE, "16 layers", "own weights, run once")
    down(lc, coda_end, head_y)
    box(ax, lx, head_y, lw_, 34, AQUA_L, AQUA, "LM head", size=11.5)
    text(ax, lx, yb, "16 stored layers", size=12, weight="bold")
    text(ax, lx, yb + 22, "16 layer passes", size=11, color=INK2)
    save(fig, "04_architecture_detail.png")


# ---------------------------------------------------------------- 05 stored weights by part
SIBLINGS = {
    "regular": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
    "looped": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
}


def stored_parameters(repo, revision):
    """Parameter count per tensor name, read from the safetensors headers in the local HF cache."""
    import struct
    snap = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    counts = {}
    for f in sorted(snap.glob("*.safetensors")):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        counts.update({k: int(np.prod(v["shape"])) for k, v in header.items() if k != "__metadata__"})
    assert counts, snap
    return counts


def stored_vs_compute():
    """Stored weights and layer passes per token for three models: the regular Llama (16 layers),
    the looped Llama at 4 loops, and a regular model with 32 layers, the depth that matches the
    looped Llama's passes. Counts come from the siblings' safetensors headers; the 32-layer model
    is 32 Llama layers plus the regular model's embedding, final norm and LM head."""
    reg = stored_parameters(*SIBLINGS["regular"])
    loop = stored_parameters(*SIBLINGS["looped"])
    per_layer = sum(v for k, v in reg.items() if k.startswith("model.layers.0."))
    outside = reg["model.embed_tokens.weight"] + reg["lm_head.weight"] + reg["model.norm.weight"]
    stored = {"regular": sum(reg.values()), "looped": sum(loop.values()), "deep": 32 * per_layer + outside}

    # One square per layer pass, in the order a token runs them. Squares of the same color reuse the
    # same stored layer, so the row length is the computation and the number of colors is the storage.
    oranges, blues_, purples = plt.cm.Oranges, plt.cm.Blues, plt.cm.Purples
    rows = [
        ("Regular Llama", ORANGE, [oranges(0.2 + 0.65 * i / 15) for i in range(16)], 16, 16, stored["regular"], None),
        ("Looped Llama at 4 loops", BLUE,
         [purples(0.25 + 0.1 * i) for i in range(4)] + [blues_(0.3 + 0.1 * i) for i in range(6)] * 4
         + [purples(0.55 + 0.1 * i) for i in range(4)], 32, 14, stored["looped"], (4, 6, 4)),
        ("Llama with 32 layers (hypothetical)", INK2, [oranges(0.15 + 0.75 * i / 31) for i in range(32)], 32, 32,
         stored["deep"], None),
    ]
    W, H = 672, 300
    fig, ax = canvas(W, H)
    x0, sq, g = 16, 12, 3
    text(ax, x0, 18, "Each square is one layer pass for a token. Same color = same stored layer.", size=11, color=INK2)
    y = 56
    for name, color, colors, passes, n_stored, n_weights, loops in rows:
        text(ax, x0, y, name, size=12.5, weight="bold", color=color)
        yy = y + 16
        for k, c in enumerate(colors):
            ax.add_patch(Rectangle((x0 + k * (sq + g), yy), sq, sq * 2, fc=c, ec="none"))
        if loops:  # bracket each run of the core
            pre, core, _ = loops
            for lp in range(4):
                xa = x0 + (pre + lp * core) * (sq + g)
                xb = xa + core * (sq + g) - g
                ax.plot([xa, xa, xb, xb], [yy + 2 * sq + 4, yy + 2 * sq + 9, yy + 2 * sq + 9, yy + 2 * sq + 4],
                        color=BLUE, lw=1.2)
                text(ax, (xa + xb) / 2, yy + 2 * sq + 20, f"loop {lp + 1}", size=9.5, color=BLUE, ha="center")
        tx = x0 + 32 * (sq + g) + 14
        text(ax, tx, yy + sq - 8, f"{passes} passes", size=11.5, weight="bold")
        text(ax, tx, yy + sq + 10, f"{n_stored} layers stored, {n_weights / 1e9:.2f}B", size=10.5, color=INK2)
        y += 96 if loops else 82
    save(fig, "05_stored_vs_compute.png")


# ---------------------------------------------------------------- 47 retrieval tests
def retrieval_tests():
    """How the two-hop test separates recall from combining: one two-hop question and its two
    one-hop facts, each asked as its own prompt."""
    W, H = 680, 276
    fig, ax = canvas(W, H)
    # the two-hop question
    box(ax, 20, 20, 640, 62, BLUE_L, BLUE, r=8)
    text(ax, 36, 40, "Two-hop question", size=11, weight="bold", color=BLUE)
    text(ax, 36, 63, "The capital of the country where the Eiffel Tower stands is", size=12)
    text(ax, 644, 63, "Paris", size=12.5, weight="bold", color=BLUE, ha="right")
    # split into the two facts
    arrow(ax, 180, 84, 180, 124, color=INK2)
    arrow(ax, 500, 84, 500, 124, color=INK2)
    text(ax, 340, 104, "also asked as two separate prompts", size=10.5, color=MUTED, ha="center")
    for x, head, prompt, ans in [(20, "Fact 1", "The Eiffel Tower is in", "France"),
                                 (350, "Fact 2", "The capital of France is", "Paris")]:
        box(ax, x, 128, 310, 62, GRAY_L, GRAY, r=8)
        text(ax, x + 16, 148, head, size=11, weight="bold", color=INK2)
        text(ax, x + 16, 171, prompt, size=12)
        text(ax, x + 294, 171, ans, size=12.5, weight="bold", color=BLUE, ha="right")
    # the two measurements
    text(ax, 20, 226, "Recall", size=12.5, weight="bold")
    text(ax, 122, 226, "Are both facts right?", size=12, color=INK2)
    text(ax, 20, 256, "Combining", size=12.5, weight="bold")
    text(ax, 122, 256, "When both facts are right, is the two-hop answer right?", size=12, color=INK2)
    save(fig, "47_retrieval_tests.png")


# ---------------------------------------------------------------- 48 booking task
def booking_task():
    """One booking prompt from agent-tool-depth/tasks.py (seed 1729, item 0, one ID from a
    lookup, failed service check) and the call it requires, with why each value is used."""
    W, H = 680, 290
    fig, ax = canvas(W, H)
    mono = ["Menlo", "DejaVu Sans Mono"]

    def segs(x, y, parts, size=11):
        """Draw one monospace line whose parts have their own colors. Each color is a full-length
        string with the other parts blanked to spaces, so the columns line up exactly."""
        full = "".join(p_[0] for p_ in parts)
        start = 0
        for s_, color, weight in parts:
            line = " " * start + s_ + " " * (len(full) - start - len(s_))
            ax.text(x, y, line, fontsize=size, family=mono, color=color, weight=weight, va="center")
            start += len(s_)

    box(ax, 10, 10, 350, 182, GRAY_L, GRAY_L, r=8)
    text(ax, 24, 30, "Prompt", size=11, weight="bold", color=INK2)
    rows = [
        ([("Parcel: ", INK, "normal"), ("-", INK, "normal"), ("  Depot: ", INK, "normal"), ("146", BLUE, "bold")],
         "Depot comes from the request"),
        ([("lookup_parcel -> ", INK, "normal"), ("769", BLUE, "bold")],
         "Request has a dash, so use this"),
        ([("lookup_depot  -> ", INK, "normal"), ("613", MUTED, "normal")],
         "Ignore: request gave the depot"),
        ([("check_service(air) -> ", INK, "normal"), ("UNAVAILABLE", ORANGE, "bold")],
         "Air failed, so book rail"),
    ]
    for i, (parts, why) in enumerate(rows):
        y = 64 + i * 34
        segs(24, y, parts)
        arrow(ax, 366, y, 384, y, color=GRAY, lw=1.2, ms=9)
        text(ax, 390, y, why, size=11, color=INK2)
    text(ax, 24, 220, "Required call", size=11, weight="bold", color=INK2)
    box(ax, 10, 234, 660, 40, BLUE_L, BLUE, r=8)
    segs(24, 254, [('{"name":"', INK, "normal"), ("book_rail", BLUE, "bold"), ('","arguments":{"parcel":', INK, "normal"),
                   ("769", BLUE, "bold"), (',"depot":', INK, "normal"), ("146", BLUE, "bold"), ("}}", INK, "normal")])
    save(fig, "48_booking_task.png")


def tool_result_facts():
    """Sofia Boutella item from agent-episodes/a1_items.json, with distractors collapsed."""
    fig, ax = canvas(680, 248)
    text(ax, 20, 22, "Which calling code does Sofia Boutella’s birth country use?", size=14, weight="bold")
    text(ax, 20, 62, 'search_person("Sofia Boutella")', size=12)
    arrow(ax, 40, 78, 40, 96)
    box(ax, 20, 101, 321, 93, GRAY_L, GRAY)
    text(ax, 34, 121, "Five person records", color=INK2, weight="bold")
    text(ax, 34, 147, "Sofia Boutella  →  Algeria", color=BLUE, weight="bold", size=13)
    text(ax, 34, 174, "Four other people", color=INK2)
    arrow(ax, 345, 147, 379, 147, color=BLUE)
    box(ax, 386, 101, 274, 93, BLUE_L, BLUE)
    text(ax, 400, 124, 'search_country("Algeria")', weight="bold", size=12)
    text(ax, 400, 163, "Calling code in record   +213", size=12)
    arrow(ax, 408, 197, 408, 220)
    text(ax, 425, 223, 'answer("+213")', size=12, weight="bold")
    save(fig, "49_tool_result_facts.png")


def agent_result_graphs():
    episodes = json.loads((ROOT / "agent-episodes/summary.json").read_text())

    def panel(ax, heading, xlabel, ticks):
        ax.set_title(heading, fontsize=12)
        ax.set(xlabel=xlabel, xticks=ticks, ylim=(-4, 105), yticks=[0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)

    def series(ax, xs, ys, label, color, marker, ls="-"):
        ax.plot(xs, ys, label=label, color=color, marker=marker, ls=ls, lw=2, ms=5)

    loops = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.45))
    fig.subplots_adjust(left=.085, right=.98, bottom=.31, top=.89, wspace=.38)
    for ax, model, name in zip(axes, ["ouro14", "ouro26"], ["Ouro-1.4B", "Ouro-2.6B"]):
        panel(ax, name, "Loops", loops)
        for decision, label, color, marker in [
            ("D1", "Select birth record", BLUE, "o"),
            ("E", "Retry name", ORANGE, "s"),
            ("CF", "Use conflicting record", PURPLE, "^"),
        ]:
            ys = [episodes["a1"]["points"][f"{model} d=4 {decision} @{n}"] for n in loops]
            series(ax, loops, ys, label, color, marker)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
    save(fig, "51_tool_decision_accuracy.png")


# ---------------------------------------------------------------- 34 tool call depth
def tool_call_depth():
    """Exact booking calls of 192 at each loop count, from agent-tool-depth/results/estimates.csv."""
    import csv
    rows = list(csv.DictReader(open(ROOT / "agent-tool-depth" / "results" / "estimates.csv")))
    def exact(model, setting):
        for r in rows:
            if (r["model"], r["setting"], r["contrast"], r["stratum"], r["metric"]) == (model, str(setting), "value", "all", "exact"):
                return round(float(r["mean"]) * 192)
        raise KeyError((model, setting))
    loops = [1, 2, 3, 4, 8]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=100)
    fig.subplots_adjust(left=0.11, right=0.80, top=0.93, bottom=0.15)
    ax.axvspan(0.6, 4.4, color=GRAY_L, zorder=0)
    ax.text(0.75, 186, "trained depth (up to 4 loops)", fontsize=10.5, color=MUTED, va="center")
    series = [("ouro26", "Ouro-2.6B", BLUE), ("ouro14", "Ouro-1.4B", AQUA)]
    for key, label, color in series:
        ys = [exact(key, l) for l in loops]
        ax.plot(loops, ys, color=color, lw=2.6, marker="o", ms=6.5, zorder=3)
        for l, v in zip(loops, ys):
            ax.annotate(str(v), (l, v), xytext=(0, 9 if key == "ouro26" else -16), textcoords="offset points",
                        ha="center", fontsize=10.5, color=color if color != AQUA else "#12805a", weight="bold")
        ax.annotate(label, (8, ys[-1]), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=11.5, weight="bold", color=color if color != AQUA else "#12805a", annotation_clip=False)
    ax.set_xticks(loops)
    ax.set_xlim(0.6, 8.4)
    ax.set_ylim(0, 192)
    ax.set_yticks([0, 48, 96, 144, 192])
    ax.tick_params(labelsize=11)
    ax.set_xlabel("Loops", fontsize=12)
    ax.set_ylabel("Exact booking calls (of 192)", fontsize=12)
    ax.grid(axis="y", color=GRID)
    fig.savefig(OUT / "34_tool_call_depth.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    trim_top(OUT / "34_tool_call_depth.png")
    plt.close(fig)
    print("wrote", OUT / "34_tool_call_depth.png")


# ---------------------------------------------------------------- 60 regular passes
def regular_passes():
    """Post figure 60: what extra passes mean for the regular Llama sibling.

    The 16-layer model runs layers 1-6 and 13-16 once. Each extra pass runs layers 7-12
    again, with the same weights, before layers 13-16 (regular-layer-choice/PREREGISTRATION.md,
    rule middle6 = layers 7-12, one-based).
    """
    W, H = 680, 270
    fig, ax = canvas(W, H)
    bw, bh, gap, x0 = 74, 46, 22, 108
    rows = [(60, "1 pass", ["once", "rep", "last"]),
            (178, "3 passes", ["once", "rep", "rep", "rep", "last"])]
    labels = {"once": "Layers\n1–6", "rep": "Layers\n7–12", "last": "Layers\n13–16"}
    dark = "#c4501f"  # darker orange for text contrast
    for y, name, blocks in rows:
        text(ax, 16, y + bh / 2, name, size=13, weight="bold")
        for i, kind in enumerate(blocks):
            x = x0 + i * (bw + gap)
            if kind == "rep":
                box(ax, x, y, bw, bh, ORANGE_L, ORANGE, labels[kind], size=11, lw=1.6)
            else:
                box(ax, x, y, bw, bh, GRAY_L, GRAY, labels[kind], size=11, lw=1.2)
            if i:
                arrow(ax, x - gap + 3, y + bh / 2, x - 3, y + bh / 2, ms=11)
        end = x0 + len(blocks) * (bw + gap) - gap
        arrow(ax, end + 3, y + bh / 2, end + gap, y + bh / 2, ms=11)
        text(ax, end + gap + 6, y + bh / 2, "answer", size=12, color=INK2)
        yb = y + bh + 8
        for i in range(blocks.count("rep")):
            x = x0 + (i + 1) * (bw + gap)
            ax.plot([x, x, x + bw, x + bw], [yb, yb + 6, yb + 6, yb], color=ORANGE, lw=1.4)
            text(ax, x + bw / 2, yb + 20, f"pass {i + 1}", size=11.5, color=dark, ha="center",
                 weight="bold")
    save(fig, "60_regular_passes.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[name]()
        raise SystemExit
    architecture_overview()
    architecture_detail()
    stored_vs_compute()
    layers_and_loops()
    reread_vs_once()
    training_unrolled()
    training_choices()
    state_swap()
    input_interventions()
    two_hop_by_loop()
    retrieval_tests()
    booking_task()
    tool_result_facts()
    agent_result_graphs()
    tool_call_depth()
    moe_in_loop()
    regular_passes()
