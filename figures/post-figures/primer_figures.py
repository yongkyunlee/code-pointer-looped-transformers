"""Primer diagrams, mechanism diagrams and five-whys ladders for posts/2026/40_en_loop_transformers.md.

Run with the loop-mac environment:
    ~/.venvs/loop-mac/bin/python experiments/loop-transformer/post-figures/primer_figures.py

Diagrams are drawn from the architecture descriptions in the post. The two data charts
(two-hop facts, rule copies) read checked-in results or the training setup named beside them.
Rule 110, Life rule tables and Life training-board charts (27, 28, 30) are phone-width redraws
of experiment figures from the same saved results.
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


def token_column(ax, x, y, n, w, h, fc, ec, gap=4):
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * (h + gap)), w, h, fc=fc, ec=ec, lw=1))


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


# ---------------------------------------------------------------- 10 running deeper
def running_deeper():
    """Four stacked strips, narrow enough to read on a phone. Each cell is one layer pass; the
    darker cells are the extra passes. Group names sit under each strip instead of in a legend."""
    W, H = 688, 560
    fig, ax = canvas(W, H)
    sq, gap, x0 = 22, 8, 14
    fill = {"pre": ("#d9d6ea", PURPLE), "core": (BLUE_L, BLUE), "rep": ("#9cc3ef", BLUE),
            "reg": (ORANGE_L, ORANGE), "regrep": ("#f5b598", ORANGE)}
    def strip(y, label, color, groups):
        text(ax, x0, y, label, size=16, weight="bold", color=color)
        x = x0
        for kind, n, name in groups:
            fc, ec = fill[kind]
            for i in range(n):
                ax.add_patch(Rectangle((x + i * sq, y + 20), sq - 3, 34, fc=fc, ec=ec, lw=1))
            text(ax, x + (n * sq - 3) / 2, y + 76, name, size=12.5, ha="center", va="baseline",
                 color=INK if kind in ("rep", "regrep") else INK2,
                 weight="bold" if kind in ("rep", "regrep") else "normal")
            x += n * sq + gap
    strip(30, "Recurrent Llama, 1 pass", BLUE,
          [("pre", 4, "prelude"), ("core", 6, "core"), ("pre", 4, "coda")])
    strip(135, "Recurrent Llama, 3 passes", BLUE,
          [("pre", 4, "prelude"), ("core", 6, "core"), ("rep", 6, "core again"), ("rep", 6, "core again"),
           ("pre", 4, "coda")])
    strip(270, "Regular Llama, 1 pass", ORANGE,
          [("reg", 5, "first 5"), ("reg", 6, "middle 6"), ("reg", 5, "last 5")])
    strip(375, "Regular Llama, 3 passes", ORANGE,
          [("reg", 5, "first 5"), ("reg", 6, "middle 6"), ("regrep", 6, "middle again"),
           ("regrep", 6, "middle again"), ("reg", 5, "last 5")])
    text(ax, x0, 490, "Each cell is one layer pass. Darker cells are the extra passes.\n"
                      "Prelude and coda are normal layers that run once.", size=13.5, color=INK2, va="top")
    save(fig, "10_running_deeper.png")


# ---------------------------------------------------------------- five-whys ladders
VERDICT = {"yes": (AQUA, "✓"), "no": (RED, "✗"), "mixed": ("#c99a1d", "~"), "q": (INK2, "?")}


def ladder(name, head, sub, steps, root, color):
    """steps: list of (label, question, experiment, finding, verdict).

    Drawn on a 1000px canvas so the post's 680px display keeps body text near 15px.
    Rows stack the question over the finding and grow with the wrapped line count.
    The experiment slug is kept in the call for traceability but not drawn."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    def wrap(s, size, max_px, weight="normal"):
        """Greedy word wrap by measured width, in canvas pixels (100 per inch)."""
        fp = FontProperties(family=plt.rcParams["font.family"], size=size, weight=weight)
        px = lambda t: TextPath((0, 0), t, prop=fp).get_extents().width * 100 / 72
        lines = []
        for word in s.split():
            if lines and px(lines[-1] + " " + word) <= max_px:
                lines[-1] += " " + word
            else:
                lines.append(word)
        return lines

    W, X0, LW, GAP = 1000, 24, 118, 26
    CX = X0 + LW + 14
    CW = W - X0 - CX
    QS, FS, RS = 19, 17, 18
    QLH, FLH, RLH = 30, 27, 29
    TW = CW - 22 - 76  # text width that stays clear of the verdict mark
    rows = []
    for lab, q, exp, finding, v in steps:
        ql, fl = wrap(q, QS, TW, "bold"), wrap(finding, FS, TW)
        rows.append((lab, ql, fl, v, 22 + len(ql) * QLH + 10 + len(fl) * FLH + 18))
    rl = wrap(root, RS, W - 2 * X0 - 48, "bold")
    root_h = 64 + len(rl) * RLH
    H = 30 + sum(r[4] for r in rows) + GAP * len(rows) + root_h + 30
    fig, ax = canvas(W, H)
    title(ax, head, sub)
    y = 30
    for i, (lab, ql, fl, v, h) in enumerate(rows):
        vc, vm = VERDICT[v]
        first = i == 0
        box(ax, X0, y, LW, h, color if first else "#ffffff", color, lab,
            color="white" if first else color, size=18, weight="bold", lw=2)
        box(ax, CX, y, CW, h, "#f7f6f2", AXIS, None, lw=1)
        ty = y + 22 + QLH / 2
        for line in ql:
            text(ax, CX + 22, ty, line, size=QS, weight="bold")
            ty += QLH
        ty += 10 - QLH / 2 + FLH / 2
        for line in fl:
            text(ax, CX + 22, ty, line, size=FS, color=INK2)
            ty += FLH
        ax.add_patch(plt.Circle((CX + CW - 32, y + 34), 19, color=vc))
        text(ax, CX + CW - 32, y + 34, vm, size=18, color="white", weight="bold", ha="center")
        arrow(ax, X0 + LW / 2, y + h, X0 + LW / 2, y + h + GAP, color=color, lw=2.4, ms=18)
        y += h + GAP
    box(ax, X0, y, W - 2 * X0, root_h, color, color, None)
    text(ax, X0 + 24, y + 30, "Root cause", size=16, color="white", weight="bold")
    ty = y + 30 + 34
    for line in rl:
        text(ax, X0 + 24, ty, line, size=RS, color="white", weight="bold")
        ty += RLH
    save(fig, name)


def ladders():
    ladder("11_whys_extra_depth.png",
           "Question 1. Why does a looped model survive extra depth when a regular one breaks?",
           "Each row is one step of the inquiry, the experiment that tested it, and what came back.",
           [("Observe", "Run both Llama siblings for 128 passes.\nWhat do they write?", "sibling-completions · 80 digit prompts",
             "Looped 48 of 80 correct. Regular 0 of 80:\n“The capital of France is” → “ly van van van”.", "yes"),
            ("Why 1", "Did we repeat the wrong regular layers?", "regular-layer-choice · five repetition rules",
             "All five rules reached 0 of 80. The looped sibling kept 48.", "no"),
            ("Why 2", "Is the difference the weight sharing itself?", "repeat-control · small maze models, 8 seeds",
             "A regular stack repeating its last pair kept 82.8% of its score,\nthe loop 76.2%. Sharing is not required.", "mixed"),
            ("Why 3", "Then what does the loop's layer have\nthat a repeated regular layer lacks?", "life-layer-rules · hidden-state format by depth",
             "Looped states keep one format across loops (cosine ≥ 0.96).\nRegular layers drift (as low as 0.32); swaps fail 171 of 224.", "yes"),
            ("Why 4", "Can a regular stack learn that property?", "rule110-tying · penalty pulls layers together",
             "At λ = 0.1 the regular stack kept 255 of 256 Rule 110\nforecasts exact for 72 steps, like the loop.", "yes")],
           "A layer works on inputs like the ones it was trained on. A shared layer was trained on its own output.", BLUE)

    ladder("17_whys_trained_range.png",
           "Question 2. Why do some looped models break past their trained depth and others do not?",
           "Extra loops are not free “thinking time”. These steps trace where the limit comes from.",
           [("Observe", "Push released loops far past training.", "ouro-depth-sweep · nanbeige-passes · 20 prompts, 192 tool calls",
             "Ouro: 19 of 20 correct at 4 loops, 1 at 32. Nanbeige: 150 exact\ncalls at 2 passes, 0 at 3. Huginn: flat to 128 loops.", "yes"),
            ("Why 1", "What happens to the hidden state\nin the models that break?", "growth-and-break · 0.1% change after loop 1",
             "Ouro grew the change about 1,060×. Six re-reading checkpoints\nshrank it 300 to 7,600×.", "yes"),
            ("Why 2", "Do re-reading models recover even\nfrom a full state replacement?", "homing-test · swap every state at loop 8, 300 pairs",
             "Huginn and Recurrent Llamas: 297–300 of 300 back to their own\nanswer by loop 24. Ouro: 3 of 300.", "yes"),
            ("Why 3", "Is re-reading the cause? Remove it,\nand add it where it was missing.", "reread-intervention · cut input in Llama, add input to Ouro",
             "Cut: wipe recovery 300 → 0 of 300. Added to Ouro: growth\n1,060× → 155×, still 0 of 300 recovered.", "mixed"),
            ("Why 4", "Does re-reading alone create stability\nin a freshly trained loop?", "reread-training · 24 small models, paired arms",
             "No measurable difference in recovery or reach. Training recipe\n(random depth, scale) also matters.", "no")],
           "Past training, the state must settle at a point set by the input. Re-reading supplies that point, in models trained to use it.", ORANGE)

    ladder("25_whys_one_rule.png",
           "Question 3. When does a loop learn a rule once and keep applying it?",
           "The original hope was that more loops would solve bigger problems. The first test failed, so we asked why.",
           [("Observe", "Train on 9×9 mazes, test 17×17\nwith more loops.", "maze extrapolation · 4 → 16 loops",
             "Path F1 fell 0.803 → 0.596. More loops did not solve\nbigger mazes.", "no"),
            ("Why 1", "Does the maze loop run one\nstep per loop at all?", "maze-mechanism · probes and stopping rule",
             "No clean one-step pattern. The state kept changing after\nthe path was found.", "no"),
            ("Why 2", "What if each loop is trained to be\nexactly one step of a rule?", "life-fair · rule110 · a target at every step",
             "Life: looped exact through generation 8, regular 0 at 5.\nRule 110: looped exact 72 steps, regular fails at 11.5.", "yes"),
            ("Why 3", "Why do the regular layers fail?", "life-layer-rules · examples-needed · 4 to 64 boards",
             "Each regular layer learned its own copy of the rule. Deep copies\nbroke at 4 boards. Loop: 8 boards; regular: 64.", "yes"),
            ("Why 4", "Does it carry over to code\nand to real tasks?", "tracing-inside · nested-arithmetic · six hops",
             "Program tracing: 997 vs 260 of 1,024 at 8 hops, but no reach\npast 9. Arithmetic and pointer chains: no gain.", "mixed")],
           "The gain appears when the task repeats one rule and training ties one loop to one application of it.", AQUA)

    ladder("33_whys_two_hop.png",
           "Question 4. Do extra loops add reasoning steps while weights add storage?",
           "Published work says loops help combining facts more than storing them. We tested it on released models.",
           [("Observe", "Do tool calls and digit answers\nimprove with loops?", "agent-tool-depth · highlighter-answers",
             "Ouro-2.6B tool calls 23 → 92 of 192 from 1 to 4 loops.\nRecurrent Llama: 83 of 192 at every loop count.", "mixed"),
            ("Why 1", "Is the gain in combining two facts?", "two-hop-facts · preregistered H1, Ouro-2.6B",
             "Two-hop answers 19% → 73% from 1 to 4 loops, 35 points more\nthan one-hop recall gained. Test passes as written.", "yes"),
            ("Why 2", "Were the two facts even recalled\nat one loop?", "two-hop-facts · selection diagnostic",
             "Both facts recalled for only 7% of those questions at one loop,\n100% at four. The gain is mostly recall.", "no"),
            ("Why 3", "Once both facts are recalled, do more\nloops combine them better?", "two-hop-facts · conditional rate",
             "From 2 to 4 loops, the combining rate moved under 10 points\nin all four tests (64% → 73% for Ouro-2.6B).", "no"),
            ("Why 4", "Do loops reach facts the model\nnever stored?", "two-hop-facts · PopQA terciles",
             "Popular entities +14 to +15 points. Rare entities stayed at\n6% to 9%. Loops retrieve, they do not create.", "yes")],
           "In these released models, extra loops mostly finish retrieving stored facts. Combining did not improve with loops.", PURPLE)

    ladder("38_whys_moe.png",
           "Question 5. Shared weights, but is the computation the same on every loop?",
           "With mixture of experts inside the loop, each loop can pick different experts. We followed the choices.",
           [("Observe", "Does a token keep its experts\nfrom visit to visit?", "moeut-routes · MoEUT 1.04B, 4,000 tokens",
             "Overlap with the final expert set: 3% at visit 1, 25% at visit 8.\nPredictions settle a median 3 visits earlier.", "no"),
            ("Why 1", "Are the changing choices needed?", "moeut-routes · freeze experts from visit v",
             "Freezing at visit 1, 2 or 3: copying 0 of 64. From visit 5 on:\n63–64 of 64.", "yes"),
            ("Why 2", "Do router signals tell a token\nwhen to stop looping?", "moeut-router-signals · five exit signals",
             "At equal mean passes every signal did worse than stopping all\ntokens at one fixed pass.", "no"),
            ("Why 3", "Past the trained depth, are new\nexpert choices still helpful?", "moeut-route-clamp · replay trained choices",
             "Replaying passes 1–9 cut pass-18 loss by 0.58 nats (1.04B).\nTop-1 at pass 36: 39.3% vs 4.0% free routing.", "no"),
            ("Why 4", "What do the experts encode?", "loop-moe-rules · small Life and addition loops",
             "The rule case (NMI 0.38–0.59), not the loop number (0.02–0.09).\nOn text, MoEUT's experts record the visit.", "yes")],
           "A router reads the state, so expert choices follow whatever the state encodes. Keep the loop number out of it.", BLUE)


# ---------------------------------------------------------------- insight diagrams
def layer_inputs():
    fig, ax = canvas(680, 508)
    text(ax, 14, 28, "Regular model", size=20, weight="bold")
    text(ax, 14, 68, "Training", size=15)
    text(ax, 14, 127, "Repeat", size=15)
    for y, last in [(45, "Layer 6"), (104, "Layer 5 again")]:
        for x, label in zip((126, 312, 498), ("Layer 4", "Layer 5", last)):
            repeated = label == "Layer 5 again"
            edge = RED if repeated else ORANGE
            if x > 126:
                arrow(ax, x - 40, y + 23, x - 2, y + 23, color=edge)
            box(ax, x, y, 146, 46, RED_L if repeated else ORANGE_L, edge,
                label, size=15, weight="bold" if repeated else "normal")
    text(ax, 14, 190, "Layer 5 trained on layer 4’s output. Repeating layer 5\nfeeds it its own output for the first time.", size=15)
    text(ax, 14, 242, "In Llama, all five repetition rules scored 0 of 80.", size=14, color=INK2)

    ax.plot([14, 666], [273, 273], color=GRID, lw=1)
    text(ax, 14, 305, "Looped model", size=20, weight="bold")
    for k in range(5):
        x = 14 + 133 * k
        extra = k == 4
        if k:
            arrow(ax, x - 23, 354, x - 2, 354, color=BLUE)
        box(ax, x, 327, 109, 54, "#9cc3ef" if extra else BLUE_L, BLUE,
            f"Loop {k + 1}", size=15, weight="bold" if extra else "normal")
    text(ax, 14, 417, "The same block used its own output on loops 2–4 during\ntraining. Loop 5 gives it the same kind of input again.", size=15)
    text(ax, 14, 478, "In small Life models, cosine similarity stayed at or above 0.96\nacross loops and fell as low as 0.32 across regular layers.", size=14, color=INK2)
    save(fig, "16_layer_inputs.png")


def life_overview():
    """The looped Life model in one row, as the companion to 58_life_attention_math.gif:
    LifeTransformer in life-loop/train.py at 24a3843 runs Embedding(2, 32), one LocalBlock with
    shared weights T times (attention over the 8 wrapped neighbors, then a per-cell feed-forward
    network; norms and residual adds not drawn), and a readout LayerNorm + Linear(32, 1) after every
    loop. Boards are an 8 x 8 glider at generation 0 and 3 under the Life rule."""
    W, H = 680, 200
    fig, ax = canvas(W, H)
    LIVE = "#2f2f2c"
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    board = np.zeros((8, 8), np.uint8)
    for y, x in ((1, 2), (2, 3), (3, 1), (3, 2), (3, 3)):
        board[y, x] = 1
    later = board
    for _ in range(3):
        near = sum(np.roll(later, (dy, dx), axis=(0, 1)) for dy, dx in offsets)
        later = ((near == 3) | ((later == 1) & (near == 2))).astype(np.uint8)

    def mini(x0, y0, b, label):
        for y in range(8):
            for x in range(8):
                ax.add_patch(Rectangle((x0 + x * 8, y0 + y * 8), 8, 8, fc=LIVE if b[y, x] else GRAY_L, ec=PAPER,
                                       lw=.8))
        text(ax, x0 + 32, y0 + 80, label, size=10, ha="center", color=INK2)

    def part(x, w, head, sub, fc=PAPER, ec=AXIS):
        box(ax, x, 88, w, 48, fc, ec, None, lw=1.3)
        text(ax, x + w / 2, 104, head, size=10.5, weight="bold", ha="center")
        text(ax, x + w / 2, 122, sub, size=10, ha="center", color=INK2)

    mini(12, 80, board, "generation 0")
    arrow(ax, 80, 112, 96, 112, color=INK2, ms=10, lw=1.4)
    part(98, 96, "Embedding", "2 × 32", GRAY_L, GRAY)
    arrow(ax, 194, 112, 210, 112, color=INK2, ms=10, lw=1.4)
    box(ax, 210, 58, 276, 102, "#f3f8fe", BLUE, None, r=10, lw=1.6)
    text(ax, 348, 72, "× T, shared weights", size=10.5, weight="bold", ha="center", color=BLUE)
    part(222, 118, "Attention", "8 neighbors", PURPLE_L, PURPLE)
    arrow(ax, 340, 112, 356, 112, color=INK2, ms=9, lw=1.2)
    part(356, 118, "Feed-forward", "each cell alone")
    ax.plot([460, 460, 240], [160, 178, 178], color=BLUE, lw=1.4, ls=(0, (4, 3)))
    arrow(ax, 240, 178, 240, 162, color=BLUE, ms=10, lw=1.4)
    arrow(ax, 486, 112, 500, 112, color=INK2, ms=10, lw=1.4)
    part(500, 88, "Readout", "32 → 1", AQUA_L, AQUA)
    arrow(ax, 588, 112, 602, 112, color=INK2, ms=10, lw=1.4)
    mini(604, 80, later, "generation T")
    save(fig, "56_life_architecture.png")


def llm_vs_life():
    """A language model next to the small Life models trained in life-loop/train.py at 24a3843,
    each drawn as its architecture with weight shapes (numbers in x numbers out per token).
    Left: Llama-3.2-1B, arch_args in meta-llama/llama-models models/sku_list.py (dim 2048,
    16 layers, 32 query heads and 8 key-value heads of width 64, vocab 128,256) and the SwiGLU
    width from models/llama3/model.py (4 * 2048 -> 5461 -> x1.5 -> rounded to 256 = 8192).
    The last token attends to itself and every earlier token.
    Right: LifeTransformer with LocalBlock: Embedding(2, 32), qkv Linear(32, 3 * 8) with one head,
    out Linear(8, 32), feed-forward 32 -> 64 -> 32, a final LayerNorm on the state, and a readout
    LayerNorm + Linear(32, 1) after every loop. A cell attends to the 8 cells around it on the
    wrapped board, not to itself (OFFSETS leaves out (0, 0)), and every cell updates at once."""
    W, H = 680, 876
    fig, ax = canvas(W, H)
    LIVE, DEAD, ATT = "#2f2f2c", GRAY_L, PURPLE
    text(ax, 20, 22, "Language model", size=15, weight="bold")
    text(ax, 360, 22, "Game of Life model", size=15, weight="bold")
    LX, RX = 175, 515                      # centre line of each column

    # ---- inputs: a causal row of word tokens, and a board whose centre cell reads 8 cells
    words = ["The", "capital", "of", "Korea", "is"]
    widths = [40, 66, 30, 58, 30]
    gap = 7
    x = LX - (sum(widths) + gap * (len(words) - 1)) / 2
    ty, th, centres = 112, 30, []
    for wd, w in zip(words, widths):
        last = wd == "is"
        box(ax, x, ty, w, th, PURPLE_L if last else PAPER, ATT if last else AXIS, wd, size=11.5,
            weight="bold" if last else "normal", r=4)
        centres.append(x + w / 2)
        x += w + gap
    for c in centres[:-1]:
        ax.add_patch(FancyArrowPatch((centres[-1], ty), (c, ty), arrowstyle="-|>", mutation_scale=9,
                                     color=ATT, lw=1.2, connectionstyle="arc3,rad=0.45",
                                     shrinkA=2, shrinkB=2))

    s = 20
    around = {(1 + di, 2 + dj) for di in (0, 1, 2) for dj in (-1, 0, 1)} - {(2, 2)}

    def board(bx, by, live, s, focus=False):
        for i in range(5):
            for j in range(5):
                fc = LIVE if (i, j) in live else (PURPLE_L if focus and (i, j) in around else DEAD)
                ax.add_patch(Rectangle((bx + j * s, by + i * s), s, s, fc=fc, ec=PAPER, lw=1.5))
        if focus:
            cx, cy = bx + 2.5 * s, by + 2.5 * s
            ax.add_patch(Rectangle((bx + 2 * s + 1.5, by + 2 * s + 1.5), s - 3, s - 3, fc="none", ec=ATT, lw=2))
            for i, j in around:
                tx, ty_ = bx + (j + .5) * s, by + (i + .5) * s
                ax.add_patch(FancyArrowPatch((cx, cy), (cx + .85 * (tx - cx), cy + .85 * (ty_ - cy)),
                                             arrowstyle="-|>", mutation_scale=8, color=ATT, lw=1.3,
                                             shrinkA=8, shrinkB=0))
    board(RX - 2.5 * s, 50, {(2, 1), (2, 2), (2, 3)}, s, focus=True)
    text(ax, LX, 162, "Attends to itself and all earlier tokens", size=10.5, ha="center", color=INK2)
    text(ax, RX, 162, "Attends to the 8 cells around it", size=10.5, ha="center", color=INK2)

    # ---- the two stacks, drawn row by row so matching parts line up
    BW = 236                                # width of a part

    def down(cx, y1, y2, color=INK2):
        arrow(ax, cx, y1, cx, y2, color=color, ms=10, lw=1.4)

    def part(cx, y, h, head, lines, ec=INK2, fc=PAPER, hc=INK):
        box(ax, cx - BW / 2, y, BW, h, fc, ec, None, lw=1.3)
        top = y + h / 2 - 9 * len(lines)
        text(ax, cx, top, head, size=11.5, weight="bold", ha="center", color=hc)
        for k, line in enumerate(lines):
            text(ax, cx, top + 18 * (k + 1), line, size=10.5, ha="center", color=INK2)
        return y + h

    def norm(cx, y):
        box(ax, cx - 32, y, 64, 20, PAPER, AXIS, "Norm", size=10, r=4)
        return y + 20

    def plus(cx, y):
        ax.add_patch(plt.Circle((cx, y + 9), 9, fc=PAPER, ec=INK2, lw=1.4))
        text(ax, cx, y + 8, "+", size=13, ha="center", weight="bold", color=INK2)
        return y + 18

    def residual(cx, y_from, y_plus):
        lx = cx - BW / 2 - 12
        ax.plot([cx, lx, lx], [y_from, y_from, y_plus + 9], color=MUTED, lw=1.2)
        arrow(ax, lx, y_plus + 9, cx - 9, y_plus + 9, color=MUTED, ms=9, lw=1.2)

    cols = [
        dict(cx=LX, c=ORANGE, light="#fdf3ee", emb="128,256 × 2,048", width="2,048 numbers per token",
             loop="Layer × 16, separate weights",
             attn=["Q 2,048 × 2,048 (32 heads)", "K, V 2,048 × 512 each (8 heads)", "O 2,048 × 2,048"],
             ff=["gate, up 2,048 × 8,192 each", "down 8,192 × 2,048"], final_norm=False,
             head="LM head", head_lines=["Norm, then 2,048 × 128,256"]),
        dict(cx=RX, c=BLUE, light="#f3f8fe", emb="2 × 32", width="32 numbers per cell",
             loop="Block × T, shared weights",
             attn=["Q 32 × 8 (1 head)", "K, V 32 × 8 each", "O 8 × 32"],
             ff=["32 × 64, then 64 × 32"], final_norm=True,
             head="Output head, after every loop", head_lines=["Norm, then 32 × 1"]),
    ]
    for col in cols:
        cx, c = col["cx"], col["c"]
        down(cx, 176, 196)
        y = part(cx, 196, 52, "Embedding", [col["emb"]], ec=GRAY, fc=GRAY_L)
        down(cx, y, y + 30)
        text(ax, cx + 8, y + 15, col["width"], size=10, color=INK2)
        top = y + 30
        bottom = top + 392
        box(ax, cx - BW / 2 - 26, top, BW + 52, bottom - top, col["light"], c, None, r=10, lw=1.8)
        text(ax, cx, top + 16, col["loop"], size=11, weight="bold", ha="center", color=c)
        y = top + 34
        start = y
        down(cx, y, y + 10); y += 10
        y = norm(cx, y); down(cx, y, y + 12); y += 12
        y = part(cx, y, 96, "Attention", col["attn"], ec=PURPLE)
        down(cx, y, y + 12); y += 12
        p1 = y; y = plus(cx, y); residual(cx, start + 4, p1)
        mid = y + 4
        down(cx, y, y + 14); y += 14
        y = norm(cx, y); down(cx, y, y + 12); y += 12
        y = part(cx, y, 64, "Feed-forward", col["ff"])
        down(cx, y, y + 12); y += 12
        p2 = y; y = plus(cx, y); residual(cx, mid, p2)
        if col["final_norm"]:
            down(cx, y, y + 12); y += 12
            y = norm(cx, y)
        down(cx, y, bottom + 26)
        y = part(cx, bottom + 26, 52, col["head"], col["head_lines"], ec=AQUA, fc=AQUA_L)
    out_y = bottom + 26 + 52 + 22
    down(LX, out_y - 22, out_y + 16)
    down(RX, out_y - 22, out_y)
    ax.plot([345, 345], [10, out_y + 92], color=GRID, lw=1)
    box(ax, LX - 32, out_y + 16, 64, 28, AQUA_L, AQUA, "Seoul", size=11.5, r=4)
    board(RX - 2.5 * 12, out_y, {(1, 2), (2, 2), (3, 2)}, 12)
    text(ax, LX, out_y + 78, "Predicts the next word", size=10.5, ha="center", color=INK2)
    text(ax, RX, out_y + 78, "Predicts every cell at once", size=10.5, ha="center", color=INK2)
    save(fig, "55_llm_vs_life.png")






def wipe_mechanism():
    W, H = 1500, 600
    fig, ax = canvas(W, H)
    title(ax, "The homing test: replace every hidden state at loop 8 with another question's",
          "Recipient “capital of France”, donor “capital of Japan”. Then keep looping on the recipient's own input.")
    rows = [("Reads once (Ouro)", False, ORANGE, ORANGE_L,
             [7, 8, 9, 12, 48], ["Paris", "Paris", "Tokyo", "Tokyo", "other"], "Ouro: 3 of 300 back home by loop 24"),
            ("Re-reads every loop (Recurrent Llama 4)", True, BLUE, BLUE_L,
             [7, 8, 9, 12, 48], ["Paris", "Paris", "Paris", "Paris", "Paris"], "277 of 300 home after one loop,\n300 of 300 by loop 24")]
    for r, (lab, reread, c, cl, loops, toks, outcome) in enumerate(rows):
        y = 125 + r * 225
        text(ax, 40, y, lab, size=13, weight="bold", color=c)
        xs = [40, 200, 560, 720, 880]
        for k, (x, lp, tkn) in enumerate(zip(xs, loops, toks)):
            box(ax, x, y + 25, 120, 60, cl, c, None)
            text(ax, x + 60, y + 43, f"loop {lp}", size=10.5, ha="center")
            col = BLUE if tkn == "Paris" else (RED if tkn == "Tokyo" else MUTED)
            text(ax, x + 60, y + 67, tkn, size=11.5, weight="bold", ha="center", color=col)
        box(ax, 360, y + 20, 160, 70, RED_L, RED, None)
        text(ax, 440, y + 40, "swap state:\nFrance → Japan", size=10.5, weight="bold", color=RED, ha="center")
        text(ax, 440, y + 76, "reads out Tokyo", size=9.5, color=RED, ha="center")
        arrow(ax, 160, y + 55, 200, y + 55, color=c)
        arrow(ax, 320, y + 55, 360, y + 55, color=c)
        arrow(ax, 520, y + 55, 560, y + 55, color=RED)
        arrow(ax, 680, y + 55, 720, y + 55, color=c, ls=":")
        arrow(ax, 840, y + 55, 880, y + 55, color=c, ls=":")
        if reread:
            ax.plot([100, 940], [y + 130, y + 130], color=PURPLE, lw=2)
            text(ax, 100, y + 150, "encoded input “The capital of France is”, added on every loop", size=10, color=PURPLE)
            for x in [100, 260, 620, 780, 940]:
                arrow(ax, x, y + 130, x, y + 86, color=PURPLE, lw=1.3)
        text(ax, 1040, y + 55, outcome, size=12, weight="bold", color=c)
    text(ax, 40, 565, "Tokens show the typical outcome for each model. Counts: 300 question pairs per model, every position swapped. "
                      "Huginn needed more loops (59 home after one, 297 by loop 24).", size=10, color=MUTED)
    save(fig, "22_wipe_mechanism.png")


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


def rule_copies():
    W, H = 1500, 560
    fig, ax = canvas(W, H)
    title(ax, "Eight copies of the rule, or one",
          "Life training: each batch draws a horizon of 1 to 8 generations, and only steps up to that horizon get a target.")
    ax2 = fig.add_axes([0.05, 0.12, 0.56, 0.62])
    k = np.arange(1, 9)
    share = (9 - k) / 8
    ax2.bar(k, share, color=ORANGE, width=0.7)
    for kk, s in zip(k, share):
        ax2.text(kk, s + 0.03, f"{s:.3g}", ha="center", fontsize=10, color=INK2)
    ax2.set_xticks(k, [f"L{i}" for i in k])
    ax2.set_ylim(0, 1.2)
    ax2.set_ylabel("Share of updates with a target")
    ax2.set_title("Regular: layer k has its own copy, trained on (9 − k)/8 of updates", fontsize=11.5, color=ORANGE, loc="left")
    ax2.grid(axis="y", color=GRID)
    text(ax, 960, 150, "Looped: one shared copy", size=12.5, weight="bold", color=BLUE)
    text(ax, 960, 185, "Every step of every board updates the\nsame weights: 4.5 gradient terms per\nupdate on average, all on one rule.", size=11, color=INK2, va="top")
    text(ax, 960, 300, "Measured at 4 training boards", size=12.5, weight="bold")
    text(ax, 960, 335, "A deep regular layer in every seed broke the\nrule on 15% to 28% of cells. The looped block\nstayed within 0.08%.\n\nTo pass 95% at generation 8: looped needed\n8 boards, regular needed 64.", size=11, color=INK2, va="top")
    save(fig, "29_rule_copies.png")


def state_split():
    """Two stacked depth charts on one distance scale, seed lines for 64 training boards.
    Reads life-layer-rules/state-split.json (written by state_split.py). Top: the distance between
    the average live cell and the average dead cell along the output head's direction, at each
    depth. Bottom: how far the average live cell moved from the previous depth, in all 32
    directions (96% to 98% of it outside the output head's direction). Thin lines are the four
    seeds, thick lines their mean."""
    data = json.loads((ROOT / "life-layer-rules" / "state-split.json").read_text())["fits"]
    seeds = (17, 29, 43, 71)
    arms = [("regular_every", "Regular layers", ORANGE), ("tied_every", "Loops", BLUE)]
    W, H = 680, 650
    fig, ax = canvas(W, H)
    depth = np.arange(1, 9)
    panels = [
        (24, "What the output head sees",
         "Distance between the average live and dead cell on the alive score", depth,
         lambda f: np.array(f["live_score"]) - np.array(f["dead_score"])),
        (336, "What the next layer or loop reads",
         "Distance the average live cell moved since the previous depth", depth[1:],
         lambda f: np.array(f["live_steps"])),
    ]
    for top, head, sub, xs, value in panels:
        text(ax, 20, top, head, size=12.5, weight="bold")
        text(ax, 20, top + 22, sub, size=10, color=INK2)
        axp = fig.add_axes([60 / W, 1 - (top + 240) / H, 490 / W, 175 / H])
        axp.set_xlim(.6, 8.4)
        axp.set_ylim(0, 10)
        axp.set_yticks([0, 5, 10])
        axp.set_xticks(depth)
        axp.tick_params(labelsize=10, length=0)
        axp.set_xlabel("Layer or loop", fontsize=10, color=INK2)
        for arm, label, color in arms:
            runs = np.array([value(data[f"{seed}-64-{arm}-16384-0.002"]) for seed in seeds])
            for run in runs:
                axp.plot(xs, run, color=color, lw=.9, alpha=.35)
            mean = runs.mean(0)
            axp.plot(xs, mean, color=color, lw=2.2, marker="o", ms=4.5,
                     markeredgecolor=PAPER, markeredgewidth=1)
            axp.text(8.55, mean[-1], label, color=INK, fontsize=10.5, va="center", clip_on=False)
        if top > 100:
            length = np.mean([data[f"{seed}-64-{arm}-16384-0.002"]["mean_live_norm"]
                              for seed in seeds for arm, _, _ in arms])
            axp.axhline(length, color=MUTED, lw=1, ls=(0, (4, 3)))
            axp.text(2.0, length + .35, "length of the average live cell", fontsize=9.5, color=MUTED, va="bottom")
    text(ax, 20, H - 14, "Both charts use the same distance scale. Thin lines are four training seeds, thick lines "
         "their average.", size=9, color=MUTED)
    save(fig, "15_state_split.png")


def hidden_states():
    """The 32 numbers of the average live cell after each layer or loop, seed 17, 64 boards.
    Reads live_mean from life-layer-rules/state-split.json. Each row is one depth and each column
    one of the 32 numbers. Within a model the columns keep one order, sorted by the value after
    depth 1, so row 1 runs smoothly from negative to positive and later rows show what changed.
    Purple is negative, amber positive, gray zero."""
    from matplotlib.colors import LinearSegmentedColormap
    data = json.loads((ROOT / "life-layer-rules" / "state-split.json").read_text())["fits"]
    cmap = LinearSegmentedColormap.from_list("signed", ["#7b5cc4", "#efefef", "#c98a00"])
    lim = 2.2
    W, H = 680, 500
    fig, ax = canvas(W, H)
    x0, cw, rh = 96, 17.6, 18
    panels = [("regular_every", "Regular model", "Layer", ORANGE, 22),
              ("tied_every", "Looped model", "Loop", BLUE, 240)]
    for arm, head, unit, color, top in panels:
        live = np.array(data[f"17-64-{arm}-16384-0.002"]["live_mean"])
        order = np.argsort(live[0])
        text(ax, 20, top, head, size=12.5, weight="bold", color=color)
        text(ax, x0, top + 22, f"32 numbers of the average live cell, in order of their value after {unit.lower()} 1",
             size=9.5, color=INK2)
        for k in range(8):
            y = top + 36 + k * rh
            text(ax, x0 - 10, y + rh / 2, f"{unit} {k + 1}", size=9.5, color=INK2, ha="right")
            for j, d in enumerate(order):
                v = np.clip(live[k, d], -lim, lim)
                ax.add_patch(Rectangle((x0 + j * cw, y), cw - 1, rh - 1,
                                       fc=cmap((v + lim) / (2 * lim)), ec="none"))
    by = H - 46
    steps = 120
    for i in range(steps):
        ax.add_patch(Rectangle((x0 + 120 + i * 2.4, by), 2.4, 10, fc=cmap(i / (steps - 1)), ec="none"))
    text(ax, x0 + 110, by + 5, "−2", size=9.5, color=INK2, ha="right")
    text(ax, x0 + 120 + 144, by + 24, "0", size=9.5, color=INK2, ha="center")
    text(ax, x0 + 130 + 288, by + 5, "+2", size=9.5, color=INK2)
    save(fig, "54_hidden_states.png")


def two_hop_lookup():
    W, H = 1500, 560
    fig, ax = canvas(W, H)
    title(ax, "A two-hop question needs two lookups in order",
          "“The capital of the country where the Eiffel Tower stands is” → France → Paris.")
    # regular stack
    y = 130
    text(ax, 40, y, "Regular stack: each layer runs once (first 20 layers shown)", size=12.5, weight="bold", color=ORANGE)
    for i in range(20):
        x = 40 + i * 58
        fc = ORANGE_L
        if 4 <= i <= 8:
            fc = "#f9c7b1"
        if 12 <= i <= 17:
            fc = "#f5a785"
        ax.add_patch(Rectangle((x, y + 25), 52, 44, fc=fc, ec=ORANGE, lw=0.8))
        text(ax, x + 26, y + 47, f"{i + 1}", size=9.5, ha="center", color=INK2)
    text(ax, 40 + 6.5 * 58, y + 90, "lookup 1 resolves\n“France” (≈ layers 5–9)", size=10, ha="center", color=INK2, va="top")
    text(ax, 40 + 15 * 58, y + 90, "lookup 2 reads\n“France → Paris”\n(≈ layers 13–18)", size=10, ha="center", color=INK2, va="top")
    text(ax, 40, y + 175, "If “France” resolves late, the state has already passed the layers that store the second fact.\n"
                         "Biran et al. found failed two-hop answers resolved the first hop later; copying a later state back fixed up to 66%.",
         size=10.5, color=INK2)
    # loop
    y = 370
    text(ax, 40, y, "Loop: every loop passes the same fact layers again", size=12.5, weight="bold", color=BLUE)
    for lp in range(3):
        x = 40 + lp * 330
        box(ax, x, y + 25, 280, 50, BLUE_L, BLUE, f"loop {lp + 1}: " + ["finds France", "France → Paris", "…"][lp], size=11)
        if lp < 2:
            arrow(ax, x + 280, y + 50, x + 330, y + 50, color=BLUE)
    text(ax, 1060, y + 50, "The hypothesis we tested: the second\nlookup runs on a later loop.", size=11, color=INK2)
    text(ax, 40, y + 115, "First 20 layers of a 7B–13B Llama model. Layer ranges from Biran et al., Table 2.", size=10, color=MUTED)
    save(fig, "35_two_hop_lookup.png")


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


# ---------------------------------------------------------------- 12 hook: one prompt + one score chart
def completion_hook():
    """Narrow, vertical layout so it reads at phone width: the prompt grid on top, the score chart below."""
    import textwrap
    summary = json.loads((ROOT / "sibling-completions" / "summary.json").read_text())
    row = next(r for r in summary["display"] if r["text"] == "The capital of France is")
    points = summary["panels"]["sample"]["points"]
    n = summary["panels"]["sample"]["n"]
    depths = ["1", "8", "128"]
    W, H = 680, 940
    fig, ax = canvas(W, H)
    # top: one prompt, three depths, two models side by side
    x0, y0 = 20, 36
    text(ax, x0, y0, "Prompt", size=12, color=MUTED)
    text(ax, x0 + 70, y0, "“The capital of France is”", size=14, weight="bold")
    lab_w, gap = 104, 12
    col_w = (W - 2 * x0 - lab_w - gap) / 2
    cols = [("llama4", "Looped Llama", BLUE), ("regular", "Regular Llama", ORANGE)]
    for j, (_, name, c) in enumerate(cols):
        cx = x0 + lab_w + j * (col_w + gap)
        text(ax, cx, y0 + 46, name, size=13.5, weight="bold", color=c)
        ax.plot([cx, cx + col_w], [y0 + 64, y0 + 64], color=c, lw=2)
    rh = 100
    for i, d in enumerate(depths):
        yy = y0 + 78 + i * (rh + 10)
        text(ax, x0, yy + rh / 2, f"{d} pass" + ("" if d == "1" else "es"), size=12, weight="bold", color=INK2)
        for j, (key, _, _) in enumerate(cols):
            cell = row["cells"][key][d]
            ok = cell["correct"]
            cx = x0 + lab_w + j * (col_w + gap)
            box(ax, cx, yy, col_w, rh, AQUA_L if ok else RED_L, None, r=8)
            text(ax, cx + 12, yy + 20, "✓ correct" if ok else "✗ wrong", size=11.5, weight="bold",
                 color="#11704e" if ok else RED, family=["DejaVu Sans"])
            words = "\n".join(textwrap.wrap(cell["completion"].strip(), 24))
            text(ax, cx + 12, yy + 38, words, size=12, family=["Menlo", "DejaVu Sans Mono"], color=INK,
                 va="top")
    # bottom: score on 80 digit questions
    yc = y0 + 78 + 3 * (rh + 10) + 40
    text(ax, x0, yc, f"Correct answers on {n} one-digit questions", size=14, weight="bold")
    text(ax, x0, yc + 28, "arithmetic, lookup, sorting and list indexing", size=12, color=INK2)
    top, bottom = yc + 60, H - 80
    ax2 = fig.add_axes([0.09, 1 - bottom / H, 0.78, (bottom - top) / H])
    xs = [1, 2, 8, 32, 128]
    for key, name, c in cols:
        ys = [points[key][str(d)]["completion"]["correct"] for d in xs]
        ax2.plot(xs, ys, color=c, lw=2.8, marker="o", ms=7, clip_on=False, zorder=3)
        ax2.text(150, ys[-1], f"{ys[-1]}", color=c, fontsize=14, weight="bold", va="center")
        lx, ly = (8, 57) if key == "llama4" else (1.15, 24)
        ax2.text(lx, ly, name, color=c, fontsize=12.5, weight="bold", va="center",
                 ha="center" if key == "llama4" else "left")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(xs, [str(x) for x in xs])
    ax2.minorticks_off()
    ax2.set_xlim(0.85, 128)
    ax2.set_ylim(0, n)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_xlabel("passes through the middle six layers", fontsize=12)
    ax2.tick_params(length=0, labelsize=12)
    save(fig, "12_completion_panel.png")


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
SIBLINGS = {  # pinned in experiments/loop-transformer/mac-setup/models.json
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


def chains_and_episodes():
    """Four-hop A2Episode with seed 1729."""
    fig, ax = canvas(680, 160)
    text(ax, 20, 22, "Four hops from order to depot", size=13, weight="bold")
    nodes = [("Order", 857), ("Customer", 463), ("Account", 505), ("Region", 479), ("Depot", 567)]
    for i, (kind, value) in enumerate(nodes):
        x = 20 + 134 * i
        box(ax, x, 46, 103, 60, BLUE_L, BLUE, f"{kind}\n{value}", size=12)
        if i < len(nodes) - 1:
            arrow(ax, x + 107, 76, x + 129, 76)
    text(ax, 20, 135, "Required call", color=INK2)
    text(ax, 132, 135, "book_shipment(857, 567)", size=12, weight="bold")
    save(fig, "50_chains_and_episodes.png")


def agent_result_graphs():
    episodes = json.loads((ROOT / "agent-episodes/summary.json").read_text())
    accuracy = json.loads((ROOT / "agent-derived-calls/summary.json").read_text())["accuracy"]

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

    fig, (chain, purchase) = plt.subplots(1, 2, figsize=(6.8, 3.45))
    fig.subplots_adjust(left=.085, right=.98, bottom=.31, top=.89, wspace=.38)
    hops = [1, 2, 3, 4, 6]
    tasks = [1, 2, 4, 8]
    panel(chain, "Correct shipment bookings", "Hops to depot", hops)
    panel(purchase, "Successful purchase episodes", "Tasks per episode", tasks)
    for n, color, marker in [(2, ORANGE, "s"), (4, BLUE, "o")]:
        series(chain, hops, [accuracy[f"ouro26 chain hidden {h} {n}"] for h in hops],
               f"{n} loops", color, marker)
        series(purchase, tasks, [episodes["a3"]["cells"][f"ouro26 fixed @{n} T={t}"]["success"] for t in tasks],
               f"{n} loops", color, marker)
    handles, labels = chain.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10)
    save(fig, "52_chain_episode_accuracy.png")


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


# ---------------------------------------------------------------- 27 Rule 110, phone width
def rule110():
    """Phone-width redraw of figures.py's rule110.png: three grids for ring 0 of seed 17 on top,
    the wrong-cell share over all 64 rings and 4 seeds below. Logits are rounded at zero."""
    base = ROOT / "dynamics-classes" / "raw"
    truth = np.load(base / "rule110.npz")["truth"] >= 0.5  # (step, ring, cell)
    seeds = [17, 29, 43, 71]
    pred = {arm: np.stack([np.load(base / f"rule110-{s}-{arm}/outputs.npz")["outputs"] >= 0 for s in seeds])
            for arm in ("looped", "regular")}
    wrong = {arm: (pred[arm] != truth[None]).mean(axis=(0, 2, 3)) * 100 for arm in pred}
    steps = truth.shape[0]
    W, H = 680, 860
    fig, ax = canvas(W, H)
    alive = np.array(matplotlib.colors.to_rgb("#26313a"))
    dead = np.array(matplotlib.colors.to_rgb("#f3f2ee"))
    red = np.array(matplotlib.colors.to_rgb(RED))
    ring = 0
    panels = [("True rule", INK, truth[:, ring]), ("Looped", BLUE, pred["looped"][0, :, ring]),
              ("Regular", ORANGE, pred["regular"][0, :, ring])]
    left, gw, gap, top, gh = 64, 192, 14, 56, 380
    for j, (name, color, cells) in enumerate(panels):
        x0 = left + j * (gw + gap)
        text(ax, x0 + gw / 2, top - 14, name, size=14, weight="bold", color=color, ha="center", va="baseline")
        g = fig.add_axes([x0 / W, 1 - (top + gh) / H, gw / W, gh / H])
        rgb = np.where(cells[..., None], alive, dead)
        rgb[cells != truth[:, ring]] = red
        g.imshow(rgb, aspect="auto", interpolation="nearest", extent=(-0.5, 63.5, steps + 0.5, 0.5))
        g.axhline(8.5, color=PAPER, lw=4)
        g.axhline(8.5, color=INK, lw=1.6)
        g.set_xticks([])
        g.set_yticks([1, 8, 24, 48, 72] if j == 0 else [])
        g.tick_params(length=0, labelsize=12, labelcolor=INK2)
        for side in g.spines.values():
            side.set_visible(False)
    text(ax, 18, top + gh / 2, "Step", size=12, color=INK2, ha="center", rotation=90)
    ky = top + gh + 22
    ax.plot([left, left + 22], [ky, ky], color=INK, lw=1.8)
    text(ax, left + 30, ky, "last trained step", size=12, color=INK2)
    box(ax, left + 2 * (gw + gap), ky - 7, 14, 14, RED, r=2)
    text(ax, left + 2 * (gw + gap) + 22, ky, "wrong cell", size=12, color=INK2)

    ct = ky + 56
    text(ax, 20, ct, "Wrong cells, all 64 rings × 4 seeds", size=14, weight="bold")
    pt, pb = ct + 30, H - 56
    a = fig.add_axes([left / W, 1 - pb / H, (W - left - 24) / W, (pb - pt) / H])
    a.axvspan(0.5, 8.5, color=GRAY_L, lw=0)
    a.text(4.5, 57, "trained", fontsize=11.5, color=INK2, ha="center", va="top")
    x = np.arange(1, steps + 1)
    a.plot(x, wrong["regular"], color=ORANGE, lw=2.8)
    a.plot(x, wrong["looped"], color=BLUE, lw=3.0)
    a.text(71, wrong["regular"][-1] + 3, f"Regular: {wrong['regular'][-1]:.0f}% at step 72", fontsize=13,
           weight="bold", color=ORANGE, ha="right", va="bottom")
    a.text(71, 3, "Looped: 0 wrong at every step", fontsize=13, weight="bold", color=BLUE, ha="right",
           va="bottom")
    a.set_xlim(0.5, 72.5)
    a.set_ylim(-1.5, 60)
    a.set_xticks([1, 8, 24, 48, 72])
    a.set_yticks([0, 20, 40, 60], labels=["0%", "20%", "40%", "60%"])
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.tick_params(length=0, labelsize=12, labelcolor=INK2)
    a.set_xlabel("Step", fontsize=12, color=INK2)
    save(fig, "27_rule110.png")


# ---------------------------------------------------------------- 28 Life rule per layer, phone width
LIFE_RULE = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], float)


def life_layer_rules(seed=17):
    """Phone-width redraw of life-layer-rules/life-layer-rules.png from its summary.json.
    Top: the share of cells each layer predicts alive, by cell state and live neighbors, for one seed.
    Gray: fewer than 20 cells. Bottom: cells that break the rule per layer, 4 training boards, every seed."""
    from matplotlib.colors import LinearSegmentedColormap
    fits = json.loads((ROOT / "life-layer-rules" / "summary.json").read_text())["fits"]

    def key(s, size, arm):
        return f"{s}-{size}-{arm}-16384-0.002"

    def table(fit):
        rows = [LIFE_RULE]
        for layer in fit["layers"]:
            cells = np.array(layer["case_cells"], float)
            alive = np.array(layer["case_alive"], float)
            rows.append(np.where(cells >= 20, alive / np.maximum(cells, 1), np.nan))
        return np.array(rows)

    W, H = 680, 826
    fig, ax = canvas(W, H)
    cmap = LinearSegmentedColormap.from_list("alive", ["#f7f5ef", "#26313a"])
    cmap.set_bad(PAPER)
    panels = [("Regular", "64 boards", ORANGE, key(seed, 64, "regular_every")),
              ("Regular", "4 boards", ORANGE, key(seed, 4, "regular_every")),
              ("Looped", "4 boards", BLUE, key(seed, 4, "tied_every"))]
    left, pw, gap, top, ph = 74, 184, 14, 64, 252
    for j, (name, boards, color, k) in enumerate(panels):
        x0 = left + j * (pw + gap)
        text(ax, x0 + pw / 2, top - 40, f"{name}, {boards}", size=13.5, weight="bold", color=color,
             ha="center")
        text(ax, x0 + pw * 0.25, top - 14, "dead cell", size=11, color=INK2, ha="center")
        text(ax, x0 + pw * 0.75, top - 14, "live cell", size=11, color=INK2, ha="center")
        g = fig.add_axes([x0 / W, 1 - (top + ph) / H, pw / W, ph / H])
        data = table(fits[k])
        g.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for r_, c_ in zip(*np.where(np.isnan(data))):
            g.add_patch(Rectangle((c_ - 0.5, r_ - 0.5), 1, 1, fc=PAPER, ec=GRAY, hatch="////", lw=0))
        g.axhline(0.5, color=PAPER, lw=4)
        g.axvline(8.5, color=PAPER, lw=4)
        g.set_xticks([0, 3, 6, 9, 12, 15], labels=["0", "3", "6", "0", "3", "6"])
        rows = ["rule"] + [str(i) for i in range(1, 9)]
        g.set_yticks(range(9), labels=rows if j == 0 else [""] * 9)
        g.tick_params(length=0, labelsize=11.5, labelcolor=INK2)
        for side in g.spines.values():
            side.set_visible(False)
    text(ax, 22, top + ph / 2, "Layer or loop", size=12, color=INK2, ha="center", rotation=90)
    text(ax, left + 1.5 * pw + gap, top + ph + 36, "Live neighbors", size=12, color=INK2, ha="center")
    ly = top + ph + 68
    for i, v in enumerate((0.0, 0.5, 1.0)):
        box(ax, left + i * 18, ly - 7, 16, 14, matplotlib.colors.to_hex(cmap(v)), AXIS, r=1, lw=0.6)
    text(ax, left + 62, ly, "share predicted alive, 0 to 100%", size=11.5, color=INK2)
    ax.add_patch(Rectangle((left + 330, ly - 7), 16, 14, fc=PAPER, ec=GRAY, hatch="////", lw=0.6))
    text(ax, left + 354, ly, "fewer than 20 cells", size=11.5, color=INK2)

    ct = ly + 52
    text(ax, 20, ct, "Cells that break the rule, 4 boards, 4 seeds", size=14, weight="bold")
    pt, pb = ct + 30, H - 92
    a = fig.add_axes([left / W, 1 - pb / H, (W - left - 24) / W, (pb - pt) / H])
    x = np.arange(1, 9)
    peaks, looped_max = {}, 0.0
    for arm, color in (("regular_every", ORANGE), ("tied_every", BLUE)):
        for s in (17, 29, 43, 71):
            layers = fits[key(s, 4, arm)]["layers"]
            err = [100 * (1 - l["correct_cells"] / max(l["eligible_cells"], 1)) for l in layers]
            a.plot(x, err, color=color, lw=2.4, marker="o", ms=5.5, mec=PAPER, mew=1, alpha=0.9, zorder=3)
            if arm == "regular_every":
                peaks[s] = (int(np.argmax(err)) + 1, max(err))
            else:
                looped_max = max(looped_max, max(err))
    a.text(5.75, 29, "Regular", fontsize=13, weight="bold", color=ORANGE, ha="right", va="center")
    a.text(1, 2.2, f"Looped: at most {looped_max:.2f}%", fontsize=13, weight="bold", color=BLUE, va="bottom")
    a.set(xticks=x, xlim=(0.7, 8.4), ylim=(-1, 31))
    a.set_yticks([0, 10, 20, 30], labels=["0%", "10%", "20%", "30%"])
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.tick_params(length=0, labelsize=12, labelcolor=INK2)
    a.set_xlabel("Layer or loop", fontsize=12, color=INK2)
    text(ax, 20, H - 26, "Counted only where the previous step was right on the cell and its 8 neighbors.",
         size=11, color=INK2)
    save(fig, "28_life_layer_rules.png")
    return peaks


# ---------------------------------------------------------------- 30 Life with few training boards
def life_small_banks():
    """Phone-width redraw of figures.py's life-small-banks.png from life-small-banks/summary.json.
    Held-out boards exactly right, out of 4 seeds × 64 boards; dots are single seeds."""
    d = json.loads((ROOT / "life-small-banks" / "summary.json").read_text())
    sizes, seeds = d["sizes"], d["seeds"]
    arms = [("tied_every", "Looped", BLUE), ("regular_every", "Regular", ORANGE)]
    x = np.log2(sizes)
    W, H = 680, 470
    fig, ax = canvas(W, H)
    text(ax, 20, 28, "Looped", size=13.5, weight="bold", color=BLUE)
    text(ax, 98, 28, "one shared block", size=12, color=INK2)
    text(ax, 280, 28, "Regular", size=13.5, weight="bold", color=ORANGE)
    text(ax, 362, 28, "8 layers, a target at each", size=12, color=INK2)
    left, pw, gap, top, bottom = 70, 280, 16, 92, H - 70
    totals = {}
    for j, (gen, title_) in enumerate((("8", "Generation 8 (trained)"), ("32", "Generation 32 (4× past training)"))):
        x0 = left + j * (pw + gap)
        text(ax, x0, top - 22, title_, size=13.5, weight="bold")
        a = fig.add_axes([x0 / W, 1 - bottom / H, pw / W, (bottom - top) / H])
        if gen == "8":
            a.axhline(95, color=MUTED, lw=1.2, ls=(0, (3, 3)), zorder=1)
        for k, (arm, _, color) in enumerate(arms):
            total = np.array([d["totals_out_of_256"][arm][str(s)][gen] for s in sizes]) / 256 * 100
            totals[(gen, arm)] = total
            off = (k - 0.5) * 0.12
            for s in sizes:
                vals = np.array([d["fits"][f"{sd}-{s}-{arm}-16384-0.002"][gen] for sd in seeds]) / 64 * 100
                a.scatter(np.full(len(vals), np.log2(s) + off), vals, s=26, color=color, alpha=0.4,
                          edgecolor="none", zorder=2)
            a.plot(x + off, total, color=color, lw=2.8, marker="o", ms=7.5, mec=PAPER, mew=1.5, zorder=3)
        a.set_xticks(x, labels=[str(s) for s in sizes])
        a.set_xlim(x[0] - 0.4, x[-1] + 0.4)
        a.set_ylim(-4, 106)
        a.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"] if j == 0 else [])
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0, labelsize=12, labelcolor=INK2)
        if gen == "8":
            for xc, yc, color in ((np.log2(8) - 0.06, totals[("8", "tied_every")][1], BLUE),
                                  (np.log2(64) + 0.06, totals[("8", "regular_every")][-1], ORANGE)):
                a.scatter([xc], [yc], s=240, facecolor="none", edgecolor=color, linewidth=2, zorder=4)
            a.text(x[-1] + 0.1, 64, "First at 95%:", fontsize=12, color=INK2, ha="right", va="center")
            a.text(x[-1] + 0.1, 52, "Looped, 8 boards", fontsize=12.5, weight="bold", color=BLUE, ha="right",
                   va="center")
            a.text(x[-1] + 0.1, 40, "Regular, 64 boards", fontsize=12.5, weight="bold", color=ORANGE,
                   ha="right", va="center")
        else:
            peak = totals[("32", "tied_every")]
            i = int(np.argmax(peak))
            a.text(x[i] + 0.15, peak[i] + 5, f"{round(peak[i] * 256 / 100)} of 256", fontsize=12, color=BLUE,
                   va="bottom")
    text(ax, 18, (top + bottom) / 2, "Held-out boards exactly right", size=12, color=INK2, ha="center",
         rotation=90)
    text(ax, left + pw / 2, bottom + 34, "Distinct training boards", size=12, color=INK2, ha="center")
    text(ax, W - 20, bottom + 34, "dashed: 95%   dots: single seeds", size=11, color=INK2, ha="right")
    save(fig, "30_life_small_banks.png")
    return {k: np.round(v, 1).tolist() for k, v in totals.items()}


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


def _half_up(v, places=1):
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(v)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def maze_size():
    """Post figure 61: exact solutions on 9x9 and 17x17 mazes, and 17x17 path F1.

    Reads figures/test-summary.json inside maze/evidence/maze-results.zip. Looped and
    regular-8 arms average three seeds; the 32-layer regular model is seed 1729 only.
    """
    from zipfile import ZipFile
    with ZipFile(ROOT / "maze" / "evidence" / "maze-results.zip") as z:
        rows = json.loads(z.read("figures/test-summary.json"))
    get = {(r["arm"], r["size"]): r for r in rows}
    arms = [("tied · four loops", "Looped, 4 loops", BLUE),
            ("tied · extra loops", "Looped, 16 loops", BLUE),
            ("untied", "Regular, 8 layers", ORANGE),
            ("deep", "Regular, 32 layers", ORANGE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=100, sharey=True,
                                 gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.12))
    fig.subplots_adjust(left=0.215, right=0.97, top=0.84, bottom=0.17)
    ys = np.arange(len(arms))[::-1]
    for y, (arm, name, c) in zip(ys, arms):
        e9, e17 = 100 * get[arm, 9]["exact"], 100 * get[arm, 17]["exact"]
        f17 = get[arm, 17]["f1"]
        a1.plot([e17, e9], [y, y], color=c, lw=2, alpha=.45, zorder=1)
        a1.scatter([e9], [y], s=60, fc=PAPER, ec=c, lw=2, zorder=3)
        a1.scatter([e17], [y], s=60, color=c, zorder=3)
        a1.text(e17 - 4, y, f"{_half_up(e17)}%", ha="right", va="center", fontsize=11.5, color=c,
                weight="bold")
        a2.barh(y, f17, height=.55, color=c, alpha=.85)
        a2.text(f17 + .02, y, f"{f17:.2f}", va="center", fontsize=11.5, color=c, weight="bold")
    a1.set_yticks(ys)
    a1.set_yticklabels([n for _, n, _ in arms], fontsize=12)
    a1.tick_params(axis="y", length=0)
    for lab, (_, _, c) in zip(a1.get_yticklabels(), arms):
        lab.set_color(c)
    a1.set_xlim(-28, 108)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xticklabels(["0", "25", "50", "75", "100%"])
    a2.set_xlim(0, 1.15)
    a2.set_xticks([0, .5, 1])
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=11)
        ax.spines["left"].set_visible(False)
    a1.set_title("Mazes solved exactly", fontsize=12.5, pad=24)
    a2.set_title("Path F1 on 17×17", fontsize=12.5, pad=24)
    a1.scatter([2], [3.72], s=40, fc=PAPER, ec=INK2, lw=1.6, clip_on=False)
    a1.text(6, 3.72, "9×9, trained size", fontsize=10.5, color=INK2, va="center")
    a1.scatter([62], [3.72], s=40, color=INK2, clip_on=False)
    a1.text(66, 3.72, "17×17", fontsize=10.5, color=INK2, va="center")
    a1.set_ylim(-.5, 3.85)
    save(fig, "61_maze_size.png")


def maze_repeat():
    """Post figure 62: 17x17 path F1 at 8 and at 32 layer calls for three 8-call stacks.

    Reads panels.maze.transfer in repeat-control/summary.json. Kept share is the
    mean over eight seeds of each seed's score32 / score8.
    """
    s = json.loads((ROOT / "repeat-control" / "summary.json").read_text())
    arms = s["panels"]["maze"]["transfer"]["arms"]
    dark = "#c4501f"
    rows = [("regular_last", "Regular, last pair repeated", ORANGE),
            ("tied", "Fully looped", BLUE),
            ("regular_middle", "Regular, middle pair repeated", dark)]
    fig, ax = plt.subplots(figsize=(7.4, 2.9), dpi=100)
    fig.subplots_adjust(left=0.34, right=0.82, top=0.86, bottom=0.2)
    ys = np.arange(len(rows))[::-1]
    for y, (key, name, c) in zip(ys, rows):
        a = arms[key]
        s8, s32, kept = a["score8"]["mean"], a["score32"]["mean"], a["retention"]["mean"]
        ax.annotate("", xy=(s32, y), xytext=(s8, y),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=16,
                                    shrinkA=6, shrinkB=5))
        ax.scatter([s8], [y], s=70, fc=PAPER, ec=c, lw=2, zorder=3)
        ax.scatter([s32], [y], s=70, color=c, zorder=3)
        ax.text(1.04, y, f"kept {100 * kept:.0f}%", va="center", fontsize=12.5, color=c,
                weight="bold", clip_on=False)
    ax.set_yticks(ys)
    ax.set_yticklabels([n for _, n, _ in rows], fontsize=12)
    for lab, (_, _, c) in zip(ax.get_yticklabels(), rows):
        lab.set_color(c)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("Path F1 on 17×17 mazes", fontsize=12)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(-.5, 2.75)
    ax.scatter([.02], [2.6], s=40, fc=PAPER, ec=INK2, lw=1.6, clip_on=False)
    ax.text(.045, 2.6, "8 layer calls, trained depth", fontsize=10.5, color=INK2, va="center")
    ax.scatter([.66], [2.6], s=40, color=INK2, clip_on=False)
    ax.text(.685, 2.6, "32 layer calls", fontsize=10.5, color=INK2, va="center")
    save(fig, "62_maze_repeat.png")


def maze_state_change():
    """Post figure 63: the looped maze model's state change and exact paths per loop.

    Reads cone_stop.stop.overall in maze-mechanism/summary.json (tied arm, 17x17 boards,
    pooled seeds). Relative change is ||h_t - h_{t-1}|| / ||h_{t-1}|| per board, averaged.
    """
    s = json.loads((ROOT / "maze-mechanism" / "summary.json").read_text())
    rows = s["cone_stop"]["stop"]["overall"]
    loops = list(range(1, 17))
    chg = [100 * rows[f"pair{t}_relative_change"]["tied"]["mean"] for t in loops]
    ex = [rows[f"pair{t}_exact"]["tied"] for t in loops]
    exm = [100 * e["mean"] for e in ex]
    lo = [100 * e["ci95"][0] for e in ex]
    hi = [100 * e["ci95"][1] for e in ex]
    best = int(np.argmax(exm))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 5.0), dpi=100, sharex=True)
    fig.subplots_adjust(left=0.12, right=0.95, top=0.92, bottom=0.11, hspace=0.42)
    a1.axvline(loops[best], color=MUTED, lw=1.2, ls="--", zorder=1)
    a2.axvline(loops[best], color=MUTED, lw=1.2, ls="--", zorder=1)
    a1.plot(loops, exm, color=BLUE, lw=2.6, marker="o", ms=5, zorder=3)
    a1.fill_between(loops, lo, hi, color=BLUE, alpha=.15, lw=0)
    a1.text(loops[best] + .3, exm[best] + 6, f"most exact paths at loop {loops[best]}",
            fontsize=11, color=INK2, va="bottom")
    a2.plot(loops, chg, color=BLUE, lw=2.6, marker="o", ms=5, zorder=3)
    a2.text(16.3, chg[-1] + 12, f"{chg[-1]:.0f}% at loop 16", fontsize=11, color=INK2, ha="right")
    a1.set_title("17×17 mazes solved exactly", fontsize=12.5, pad=8)
    a2.set_title("Change in the hidden state from the previous loop", fontsize=12.5, pad=8)
    a1.set_ylim(0, 50)
    a1.set_yticks([0, 25, 50])
    a2.set_ylim(0, 210)
    a2.set_yticks([0, 100, 200])
    for ax in (a1, a2):
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11)
        ax.set_xlim(.5, 16.5)
    a2.set_xticks([1, 4, 8, 12, 16])
    a2.set_xlabel("Loop", fontsize=12)
    save(fig, "63_maze_state_change.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[name]()
        raise SystemExit
    completion_hook()
    architecture_overview()
    architecture_detail()
    stored_vs_compute()
    layers_and_loops()
    reread_vs_once()
    training_unrolled()
    training_choices()
    running_deeper()
    ladders()
    layer_inputs()
    llm_vs_life()
    life_overview()
    wipe_mechanism()
    state_swap()
    input_interventions()
    rule_copies()
    two_hop_lookup()
    two_hop_by_loop()
    retrieval_tests()
    booking_task()
    tool_result_facts()
    chains_and_episodes()
    agent_result_graphs()
    tool_call_depth()
    moe_in_loop()
    rule110()
    life_layer_rules()
    life_small_banks()
