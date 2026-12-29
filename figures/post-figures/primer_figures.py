"""Draw the post's diagrams and some of its result charts from saved results. Nothing here runs a model.

    python primer_figures.py                  # every figure below, into out/
    python primer_figures.py booking_task     # one figure by function name

The other post figure scripts import the colors, type sizes and helpers defined here.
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
REPO = HERE.parents[1]
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# One color, one meaning, in every figure the post uses:
#   orange = a regular model          blue = a looped model, and Huginn, Recurrent Llama, Parcae and MoEUT by name
#   plum = Ouro, and read-once models when they are compared with re-reading ones
#   purple = layers that run once (prelude, coda) and the encoded input; also probes and MoE parts
#   green = LM head and correct values    red = losses and wrong values    gray = input and hidden state
# The _L colors fill boxes and the _D colors are for text. Plum is dark enough to be its own text color, and it
# stays apart from the others for deuteranopic and protanopic readers, which a gold did not.
# In comparisons, regular comes first (left or top), then read-once, then re-reading.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_L, ORANGE_L, AQUA_L = "#d7e6f8", "#fbe0d4", "#d3f0e5"
RED, RED_L = "#d03b3b", "#f6d6d6"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, PAPER = "#e1e0d9", "#c3c2b7", "#ffffff"
GRAY_L, GRAY = "#efeee9", "#a8a69e"
PURPLE, PURPLE_L = "#7b5cc4", "#e6defa"
PLUM, PLUM_L, PLUM_D = "#a3246f", "#f5dfeb", "#5c0f3d"  # PLUM_D: Ouro-2.6B next to Ouro-1.4B
ORANGE_D, BLUE_D, AQUA_D = "#c4501f", "#1f5fae", "#11704e"
MONO = ["Menlo", "DejaVu Sans Mono"]

# Type sizes in points. Every post figure is drawn at 200 dpi and shown at half its pixel width, so the
# same number gives the same size on the page in every figure.
HEAD, PANEL, BODY, NOTE, SMALL = 14, 13, 12, 11.5, 10.5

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
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "savefig.facecolor": PAPER,
})


def canvas(w, h):
    """A figure whose data coordinates are pixels at 100 per inch, origin top-left."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def center_line(y, s, size):
    """Center one line on its capital letters, so labels with and without descenders share a baseline."""
    return (y, "center") if "\n" in s else (y + 0.5 * size, "baseline")


def box(ax, x, y, w, h, fc, ec=None, text=None, color=INK, size=11, weight="normal", r=6, lw=1.2, ha="center", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or fc, lw=lw, **kw))
    if text is not None:
        tx = x + w / 2 if ha == "center" else x + 10
        ty, va = center_line(y + h / 2, text, size)
        ax.text(tx, ty, text, ha=ha, va=va, color=color, fontsize=size, weight=weight,
                linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.6, style="-|>", ls="-", rad=0.0, ms=14):
    if ls != "-" and not rad:
        # Dash the line only. Dashes on the head's outline make its edges ragged.
        length = np.hypot(x2 - x1, y2 - y1)
        head = 0.4 * ms * 100 / 72  # the "-|>" head is 0.4 × ms points long, and the canvas has 100 pixels per inch
        bx, by = x2 - (x2 - x1) * head / length, y2 - (y2 - y1) * head / length
        ax.plot([x1, bx], [y1, by], color=color, lw=lw, ls=ls, dash_capstyle="butt")
        x1, y1, ls = bx, by, "-"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def text(ax, x, y, s, size=11, color=INK, weight="normal", ha="left", va="center", style="normal", **kw):
    if va == "center" and "rotation" not in kw:
        y, va = center_line(y, s, size)
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, style=style,
            linespacing=1.35, **kw)


def trim_top(path, margin=40):
    """Drop the empty band above the first drawn row, keeping a small margin."""
    from PIL import Image
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image).astype(int)
    drawn = (np.abs(pixels - pixels[0, 0]).max(axis=2) > 12).any(axis=1)
    top = max(0, int(np.argmax(drawn)) - margin)
    image.crop((0, top, image.width, image.height)).save(path)


# diagrams cropped to an even margin on all four sides; charts keep their canvas
TIGHT = {f"{name}.png" for name in (
    "01_architecture_overview", "02_layers_and_loops", "03_architecture_detail", "04_stored_vs_compute",
    "06_reread_vs_once", "07_training_unrolled", "08_training_choices", "11_retrieval_tests",
    "13_tool_result_facts", "17_regular_passes", "20_state_swap", "22_input_interventions",
    "25_moe_layer", "26_moe_in_loop", "30_written_steps_setup")}


def trim_sides(path, margin=16, max_width=1360):
    """Crop to the drawing plus an even margin, never wider than max_width. The width stays even,
    because the post's `width` is half the pixel width."""
    from PIL import Image
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image).astype(int)
    drawn = np.abs(pixels - pixels[0, 0]).max(axis=2) > 12
    ys, xs = np.where(drawn.any(axis=1))[0], np.where(drawn.any(axis=0))[0]
    body = image.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    width = min(max_width, body.width + 2 * margin + body.width % 2)
    out = Image.new("RGB", (width, body.height + 2 * margin), image.getpixel((0, 0)))
    out.paste(body, ((width - body.width) // 2, margin))
    out.save(path)
    print(f"{Path(path).name}: {image.width}x{image.height} -> {out.width}x{out.height}, post width {width // 2}")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    if name in TIGHT:
        trim_sides(OUT / name)
    else:
        trim_top(OUT / name)
    print("wrote", OUT / name)


def line(ax, x, y, color, marker="o", ls="-", **kw):
    """One measured series: the same width, marker and white marker edge in every chart."""
    ax.plot(x, y, color=color, lw=2.8, ls=ls, marker=marker, ms=7, mec=PAPER, mew=1.3, **{"zorder": 3, **kw})


def ring(ax, x, y, color, label=None, offset=(0, -15), ha="center"):
    """Mark the depth a model was trained at. Every line chart in the post uses this ring."""
    ax.plot(x, y, marker="o", ms=15, mfc="none", mec=color, mew=2, ls="none", zorder=4, clip_on=False)
    if label:
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=NOTE, color=INK2, ha=ha,
                    va="top" if offset[1] < 0 else "bottom" if offset[1] > 0 else "center", annotation_clip=False)


def chart(ax, xlabel=None, ylabel=None):
    """Axis styling shared by the charts: horizontal grid lines and the shared type sizes."""
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=BODY)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12.5)


# ---------------------------------------------------------------- figure 01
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

    text(ax, rx, 36, "Regular transformer", size=HEAD, weight="bold", color=ORANGE_D)
    text(ax, lx, 36, "Looped transformer", size=HEAD, weight="bold", color=BLUE_D)
    for cx, x in ((rc, rx), (lc, lx)):
        box(ax, x, ry(0), bw, bh, GRAY_L, GRAY, "embedding", size=BODY)
        box(ax, x, ry(7), bw, bh, AQUA_L, AQUA, "LM head", size=BODY)
        for i in range(7):
            arrow(ax, cx, ry(i) + bh, cx, ry(i + 1), ms=11)
    for i in range(6):
        box(ax, rx, ry(i + 1), bw, bh, shades[i], ORANGE, f"layer {i + 1}", size=BODY)
    # loop column: the block (layers A and B) unrolled three times
    for p in range(3):
        y0 = ry(1 + 2 * p)
        ax.add_patch(FancyBboxPatch((lx - 10, y0 - 5), bw + 20, step + bh + 10,
                                    boxstyle="round,pad=0,rounding_size=8", fc="none", ec=BLUE,
                                    lw=1.6, ls=(0, (4, 3))))
        text(ax, lx - 20, y0 + (step + bh) / 2, f"block\n(loop {p + 1})", size=BODY, color=BLUE_D, weight="bold", ha="right")
        for k, name in enumerate("AB"):
            fc, tc = blues[name]
            box(ax, lx, y0 + k * step, bw, bh, fc, BLUE, f"layer {name}", size=BODY, color=tc)
    # brace on the right: the three loops are one block run 3 times
    bx, b0, b1 = lx + bw + 22, ry(1) - 5, ry(6) + bh + 5
    ax.plot([bx, bx + 8, bx + 8, bx], [b0, b0, b1, b1], color=BLUE, lw=1.6)
    text(ax, bx + 20, (b0 + b1) / 2, "same block, run 3 times", size=BODY, color=BLUE_D, rotation=-90,
         ha="center", weight="bold")
    # one label under each column
    yt = ry(7) + bh + 30
    text(ax, rx, yt, "6 layers, run once", size=BODY, weight="bold")
    text(ax, lx, yt, "2 layers, run 3 times", size=BODY, weight="bold")
    save(fig, "01_architecture_overview.png")


# ---------------------------------------------------------------- figure 02
def layers_and_loops():
    """Two panels with the same rows and columns, so a reader compares them cell by cell.
    Top, a regular stack of six layers with their own weights. Bottom, a block of layers A
    and B run three times. Both make six layer passes and a hidden state after each one;
    only the weights differ."""
    W, H = 610, 500
    fig, ax = canvas(W, H)
    toks = ["The", "capital", "of", "Korea", "is"]
    rh, rg = 22, 6                       # row height and gap
    sw = 14                              # hidden-state square
    lw_, seg = 22, 58                    # layer bar width, one layer + state step
    x_tok, x_h0 = 16, 78
    shades = ["#fbe0d4", "#f8c9b3", "#f5b598", "#f19d78", "#ee8558", "#eb6834"]
    blues = {"A": (BLUE_L, INK), "B": ("#8fb8e8", INK)}

    def panel(y0, head, color, dark, light, layers):
        text(ax, x_tok, y0, head, size=HEAD, weight="bold", color=dark)
        top = y0 + 46
        rows = [top + i * (rh + rg) for i in range(len(toks))]
        bottom = rows[-1] + rh
        for t, ry in zip(toks, rows):
            text(ax, x_tok, ry + rh / 2, t, size=SMALL, weight="bold")
        xs = [x_h0 + k * seg for k in range(len(layers) + 1)]          # state columns
        for k, x in enumerate(xs):
            text(ax, x + sw / 2, top - 15, f"h{'₀₁₂₃₄₅₆'[k]}", size=NOTE, color=INK2, ha="center")
            for ry in rows:
                fc, ec = (GRAY_L, GRAY) if k == 0 else (light, color)
                ax.add_patch(FancyBboxPatch((x, ry + (rh - sw) / 2), sw, sw, boxstyle="round,pad=0,rounding_size=3",
                                            fc=fc, ec=ec, lw=1))
        # names the h row, set apart from h₆ so it does not read as part of it
        text(ax, xs[-1] + sw + 24, top - 15, "hidden states", size=NOTE, color=INK2)
        for k, (name, fc, tc) in enumerate(layers):
            lx = xs[k] + sw + (seg - sw - lw_) / 2
            box(ax, lx, top - 4, lw_, bottom - top + 8, fc, color, name, size=NOTE, weight="bold", color=tc, r=5)
            for ry in rows:
                arrow(ax, xs[k] + sw + 2, ry + rh / 2, lx - 1, ry + rh / 2, color=INK2, lw=1.1, ms=8)
                arrow(ax, lx + lw_ + 1, ry + rh / 2, xs[k + 1] - 2, ry + rh / 2, color=INK2, lw=1.1, ms=8)
        # only the last row goes to the head
        hx, hy = xs[-1] + sw + 14, rows[-1] + rh / 2
        arrow(ax, xs[-1] + sw + 2, hy, hx, hy, ms=9)
        box(ax, hx, hy - 15, 70, 30, AQUA_L, AQUA, "LM head", size=SMALL)
        arrow(ax, hx + 70, hy, hx + 84, hy, ms=9)
        text(ax, hx + 87, hy, "Seoul", size=NOTE, weight="bold", color=AQUA_D)
        return xs, top, bottom

    reg = [(str(i + 1), shades[i], INK) for i in range(6)]
    panel(28, "Regular: 6 layers, each with its own weights", ORANGE, ORANGE_D, "#fdf1eb", reg)
    loop = [(n, *blues[n]) for n in "ABABAB"]
    xs, top, bottom = panel(256, "Looped: layers A and B run 3 times", BLUE, BLUE_D, "#eef4fc", loop)
    for p in range(3):                                                   # loop braces
        xa, xb = xs[2 * p] + sw + 4, xs[2 * p + 2] - 4
        yb = bottom + 10
        ax.plot([xa, xa, xb, xb], [yb, yb + 6, yb + 6, yb], color=BLUE, lw=1.4)
        text(ax, (xa + xb) / 2, yb + 20, f"loop {p + 1}", size=NOTE, color=BLUE_D, weight="bold", ha="center")
    save(fig, "02_layers_and_loops.png")


# ---------------------------------------------------------------- figure 03
def architecture_detail():
    """The two Llama-3.2-1B models from the same parent, drawn at phone width. The regular model is
    one stack of 16 layers; the looped model has a prelude, an adapter, a shared core that runs
    for 4 loops and a coda. Boxes line up so the 16 regular layers sit beside prelude, core and coda."""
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
    rx, rw = 248, 180
    rc = rx + rw / 2
    text(ax, rx, 24, "Recurrent Llama (1.39B)", size=HEAD, weight="bold", color=BLUE_D)
    y = 50
    box(ax, rx, y, rw, 34, GRAY_L, GRAY, "embedding", size=BODY)
    emb_y = y
    down(rc, y + 34, y + 34 + gap); y += 34 + gap
    pre_y = y
    two_line(rx, y, rw, 52, PURPLE_L, PURPLE, "prelude · 4 layers", "run once")
    down(rc, y + 52, y + 52 + gap); y += 52 + gap
    ad_y = y
    box(ax, rx, y, rw, 34, "#ffffff", BLUE, "adapter", size=BODY)
    down(rc, y + 34, y + 34 + gap); y += 34 + gap
    core_y = y
    two_line(rx, y, rw, 58, BLUE_L, BLUE, "core · 6 layers", "shared weights", hc=BLUE_D, lw=2)
    down(rc, y + 58, y + 58 + gap + 6); y += 58 + gap + 6
    two_line(rx, y, rw, 52, PURPLE_L, PURPLE, "coda · 4 layers", "run once")
    coda_end = y + 52
    down(rc, y + 52, y + 52 + gap); y += 52 + gap
    head_y = y
    box(ax, rx, y, rw, 34, AQUA_L, AQUA, "LM head", size=BODY)
    # loop-back from core to adapter (inner line) and the encoded input into the adapter on every
    # loop (outer line); both enter the adapter from the right and do not cross
    lbx = rx + rw + 16
    ax.plot([rx + rw, lbx, lbx], [core_y + 29, core_y + 29, ad_y + 24], color=BLUE, lw=2)
    arrow(ax, lbx, ad_y + 24, rx + rw, ad_y + 24, color=BLUE, lw=2, ms=11)
    text(ax, lbx + 8, (ad_y + 24 + core_y + 29) / 2, "× 4 loops", size=PANEL, weight="bold", color=BLUE_D)
    ex = rx + rw + 30
    ax.plot([rx + rw, ex, ex], [pre_y + 26, pre_y + 26, ad_y + 10], color=PURPLE, lw=1.6)
    arrow(ax, ex, ad_y + 10, rx + rw, ad_y + 10, color=PURPLE, lw=1.6, ms=10)
    for dy, s in ((-8.5, "encoded input,"), (8.5, "every loop")):    # tighter than text()'s line spacing
        text(ax, ex + 8, (pre_y + 26 + ad_y + 10) / 2 + dy, s, size=10.5, color=PURPLE)
    yb = head_y + 34 + 30
    text(ax, rx, yb, "14 stored layers", size=12, weight="bold")
    text(ax, rx, yb + 22, "4 + 6 × 4 + 4 = 32 layer passes", size=NOTE, color=INK2)

    # left column: the regular Llama, 16 layers beside prelude to coda
    lx, lw_ = 24, 180
    lc = lx + lw_ / 2
    text(ax, lx, 24, "Regular Llama (1.50B)", size=HEAD, weight="bold", color=ORANGE_D)
    box(ax, lx, emb_y, lw_, 34, GRAY_L, GRAY, "embedding", size=BODY)
    down(lc, emb_y + 34, pre_y)
    two_line(lx, pre_y, lw_, coda_end - pre_y, ORANGE_L, ORANGE, "16 layers", "own weights, run once")
    down(lc, coda_end, head_y)
    box(ax, lx, head_y, lw_, 34, AQUA_L, AQUA, "LM head", size=BODY)
    text(ax, lx, yb, "16 stored layers", size=12, weight="bold")
    text(ax, lx, yb + 22, "16 layer passes", size=NOTE, color=INK2)
    save(fig, "03_architecture_detail.png")


# ---------------------------------------------------------------- figure 04
SIBLINGS = {  # same revisions as weight-values/models.json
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
    assert counts, f"figure 04 reads the checkpoint files, so download {repo} at {revision} first ({snap} is empty)"
    return counts


def stored_vs_compute():
    """Stored weights and layer passes per token for three models: the regular Llama (16 layers),
    the looped Llama at 4 loops, and a regular model with 32 layers, the depth that matches the
    looped Llama's passes. Counts come from the siblings' safetensors headers; the 32-layer model
    is 32 Llama layers plus the regular model's embedding, final norm and LM head."""
    try:
        reg = stored_parameters(*SIBLINGS["regular"])
        loop = stored_parameters(*SIBLINGS["looped"])
        per_layer = sum(v for k, v in reg.items() if k.startswith("model.layers.0."))
        outside = reg["model.embed_tokens.weight"] + reg["lm_head.weight"] + reg["model.norm.weight"]
        stored = {"regular": sum(reg.values()), "looped": sum(loop.values()), "deep": 32 * per_layer + outside}
    except AssertionError:  # checkpoints not in the local cache: the rounded counts an earlier run read from them
        stored = {"regular": 1.50e9, "looped": 1.39e9, "deep": 2.47e9}

    # One square per layer pass, in the order a token runs them. Squares of the same color reuse the
    # same stored layer, so the row length is the computation and the number of colors is the storage.
    # Every stored layer needs its own shade, so the coda continues the prelude's ramp instead of reusing it.
    from matplotlib.colors import LinearSegmentedColormap as Ramp
    oranges = Ramp.from_list("regular", [ORANGE_L, ORANGE, "#7d2c0c"])
    blues_ = Ramp.from_list("core", [BLUE_L, BLUE, "#123b70"])
    purples = Ramp.from_list("once", [PURPLE_L, PURPLE, "#35206b"])
    rows = [
        ("Regular Llama", ORANGE_D, [oranges(i / 15) for i in range(16)], 16, 16, stored["regular"], None),
        ("Recurrent Llama at 4 loops", BLUE_D,
         [purples(i / 7) for i in range(4)] + [blues_(i / 5) for i in range(6)] * 4
         + [purples((4 + i) / 7) for i in range(4)], 32, 14, stored["looped"], (4, 6, 4)),
        ("Llama with 32 layers (hypothetical)", INK2, [oranges(i / 31) for i in range(32)], 32, 32,
         stored["deep"], None),
    ]
    W, H = 672, 270
    fig, ax = canvas(W, H)
    x0, sq, g = 16, 12, 3
    y = 24
    for name, color, colors, passes, n_stored, n_weights, loops in rows:
        text(ax, x0, y, name, size=HEAD, weight="bold", color=color)
        yy = y + 16
        for k, c in enumerate(colors):
            ax.add_patch(Rectangle((x0 + k * (sq + g), yy), sq, sq * 2, fc=c, ec="none"))
        if loops:  # bracket the prelude, each run of the core and the coda
            pre, core, coda = loops
            parts = [("prelude", pre, PURPLE)] + [(f"loop {lp + 1}", core, BLUE) for lp in range(4)] + [("coda", coda, PURPLE)]
            start = 0
            for label, n, c in parts:
                xa = x0 + start * (sq + g)
                xb = xa + n * (sq + g) - g
                ax.plot([xa, xa, xb, xb], [yy + 2 * sq + 4, yy + 2 * sq + 9, yy + 2 * sq + 9, yy + 2 * sq + 4],
                        color=c, lw=1.2)
                text(ax, (xa + xb) / 2, yy + 2 * sq + 20, label, size=SMALL,
                     color=BLUE_D if c == BLUE else PURPLE, ha="center")
                start += n
        tx = x0 + 32 * (sq + g) + 14
        # the size is the main comparison, so it is the bold line
        text(ax, tx, yy + sq - 9, f"{n_weights / 1e9:.2f}B weights", size=BODY, weight="bold")
        text(ax, tx, yy + sq + 9, f"{n_stored} layers, {passes} passes", size=SMALL, color=INK2)
        y += 96 if loops else 82
    save(fig, "04_stored_vs_compute.png")


# ---------------------------------------------------------------- figure 05
def weight_values():
    """Post figure 05: median distance from the regular sibling layer by trained depth, core against control."""
    summary = json.loads((REPO / "weight-values/results/summary.json").read_text())
    looped = ["llama4", "llama8", "llama16", "llama32"]
    depth = [4, 8, 16, 32]

    def distance(group):
        """Pooled median relative distance per checkpoint, ||W - S|| / ||S||."""
        return [summary["distance"][n]["pooled"][group] for n in looped]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    # The core starts below the prelude and coda and ends above, so the start labels go on opposite sides.
    series = [("core_median", BLUE, BLUE_D, "Core", -15),
              ("control_median", PURPLE, PURPLE, "Prelude\nand coda", 15)]
    for group, color, dark, label, start_dy in series:
        y = distance(group)
        line(ax, depth, y, color)
        ax.annotate(f"{y[0]:.3f}", (depth[0], y[0]), xytext=(0, start_dy), textcoords="offset points",
                    ha="center", va="center", color=dark, fontsize=PANEL, fontweight="bold")
        ax.annotate(f"{label}\n{y[-1]:.3f}", (depth[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color=dark, fontsize=PANEL, fontweight="bold",
                    bbox=dict(fc=PAPER, ec="none", pad=1))
    ax.set_xscale("log", base=2)
    ax.set_xticks(depth, [str(d) for d in depth])
    ax.set_xlim(3.4, 52)
    ax.set_ylim(0.598, 0.642)
    ax.set_yticks([0.60, 0.61, 0.62, 0.63, 0.64])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
    chart(ax, "Recurrent Llama model, by average loops in training", "Median distance from regular Llama")
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.14, top=0.965)
    fig.savefig(OUT / "05_weight_values.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "05_weight_values.png")


# ---------------------------------------------------------------- figure 06
def reread_vs_once():
    """Two columns that flow downward on the same rows: a read-once loop and a re-reading loop."""
    W, H = 480, 540
    fig, ax = canvas(W, H)
    lx, rx, top, w = 20, 200, 78, 130
    column_head(ax, lx, "Read once", "Ouro, MoEUT", PLUM)
    column_head(ax, rx, "Re-read every loop", "Huginn, Recurrent Llama, Parcae", BLUE_D)
    flow(ax, lx, top, [(0, "input", GRAY_L, GRAY)] + [(1 + k, f"loop {k}", PLUM_L, PLUM) for k in (1, 2, 3)]
         + [(6, "LM head", AQUA_L, AQUA)], w)
    flow(ax, rx, top, [(0, "input", GRAY_L, GRAY), (1, "prelude", PURPLE_L, PURPLE)]
         + [(1 + k, f"loop {k}", BLUE_L, BLUE) for k in (1, 2, 3)]
         + [(5, "coda", PURPLE_L, PURPLE), (6, "LM head", AQUA_L, AQUA)], w)
    input_line(ax, rx, top, 1, (2, 3, 4), "encoded\ninput", w=w)
    save(fig, "06_reread_vs_once.png")


# ---------------------------------------------------------------- figure 07
def training_unrolled():
    """Two columns that flow downward on the same rows, like figure 06: four layers with one update each,
    against a shared block run four times, whose four gradients merge into one update. Gray arrows are the forward
    pass. Red arrows are the backward pass, from the loss up through the boxes and out to each gradient."""
    W, H = 580, 510
    fig, ax = canvas(W, H)
    sub = "₁₂₃₄"
    bw, bh, step = 132, 42, 62
    regular_x, loop_x, top = 12, 322, 60
    row = [top + k * step for k in range(6)]

    def column(x, looped):
        c, cl = (BLUE, BLUE_L) if looped else (ORANGE, ORANGE_L)
        cx = x + bw / 2
        box(ax, x, row[0], bw, bh, GRAY_L, GRAY, "h₀", size=BODY)
        for k in range(4):
            unit = f"block(h{'₀₁₂₃'[k]}, θ)" if looped else f"layer(h{'₀₁₂₃'[k]}, θ{sub[k]})"
            box(ax, x, row[1 + k], bw, bh, cl, c, f"h{sub[k]} = {unit}", size=BODY)
        box(ax, x, row[5], bw, bh, RED_L, RED, "loss L", size=BODY, weight="bold")
        for k in range(5):
            arrow(ax, cx - 14, row[k] + bh, cx - 14, row[k + 1])
            if k:                                       # the backward pass stops at the first layer or loop
                arrow(ax, cx + 14, row[k + 1], cx + 14, row[k] + bh, color=RED)

    text(ax, regular_x, 30, "Regular transformer", size=HEAD, weight="bold", color=ORANGE_D)
    text(ax, loop_x, 30, "Looped transformer", size=HEAD, weight="bold", color=BLUE_D)
    column(regular_x, False)
    column(loop_x, True)

    # regular: each layer gets its own gradient and its own update
    ux, uw = regular_x + bw + 30, 116
    for k in range(4):
        y = row[1 + k] + bh / 2
        arrow(ax, regular_x + bw + 2, y, ux - 1, y, color=RED)
        box(ax, ux, y - 18, uw, 36, ORANGE_L, ORANGE, f"θ{sub[k]} ← θ{sub[k]} − η·g{sub[k]}", size=NOTE)

    # looped: each use gives a gradient, and all four merge into one update
    gx, bus = loop_x + bw + 44, loop_x + bw + 84
    ub_y, ub_h = row[5] + bh + 28, 46
    for k in range(4):
        y = row[1 + k] + bh / 2
        arrow(ax, loop_x + bw + 2, y, gx - 14, y, color=RED)
        text(ax, gx, y, f"g{sub[k]}", size=PANEL, color=BLUE_D, weight="bold", ha="center")
        ax.plot([gx + 18, bus], [y, y], color=BLUE, lw=1.6)
    ax.plot([bus, bus], [row[1] + bh / 2, ub_y - 14], color=BLUE, lw=1.6)
    arrow(ax, bus, ub_y - 14, bus, ub_y, color=BLUE, lw=1.6)
    box(ax, loop_x, ub_y, bus - loop_x + 22, ub_h, BLUE_D, BLUE_D, "θ ← θ − η·(g₁ + g₂ + g₃ + g₄)", color="white",
        size=BODY, weight="bold")

    # legend, in the empty space under the regular column
    for k, (c, label) in enumerate([(INK2, "forward pass"), (RED, "backward pass, from L to each g")]):
        y = ub_y + 10 + k * 26
        arrow(ax, regular_x, y, regular_x + 26, y, color=c)
        text(ax, regular_x + 36, y, label, size=NOTE, color=INK2)
    save(fig, "07_training_unrolled.png")


# ---------------------------------------------------------------- figure 08
def training_choices():
    """Two stacked rows: a loss on the last loop only, and a loss at every loop as in Ouro."""
    W, H = 520, 290
    fig, ax = canvas(W, H)
    x0, bw, gap = 14, 96, 30
    for r, (lab, every, c, cl) in enumerate([("Final loss: only the last loop is graded", False, BLUE, BLUE_L),
                                             ("Loss at every loop: each loop is graded (Ouro)", True, PLUM, PLUM_L)]):
        yy = 30 + r * 140
        text(ax, x0, yy, lab, size=PANEL, weight="bold")
        for k in range(4):
            x = x0 + k * (bw + gap)
            box(ax, x, yy + 20, bw, 42, cl, c, f"loop {k + 1}", size=BODY)
            if k < 3:
                arrow(ax, x + bw, yy + 41, x + bw + gap, yy + 41)
            if every or k == 3:
                box(ax, x + (bw - 70) / 2, yy + 82, 70, 32, RED_L, RED, "loss", size=BODY, weight="bold")
                arrow(ax, x + bw / 2, yy + 62, x + bw / 2, yy + 82, color=RED, lw=1.4)
    save(fig, "08_training_choices.png")


# ---------------------------------------------------------------- figure 09
def booking_task():
    """One booking prompt from agent-tool-depth/tasks.py (seed 1729, item 0, one ID from a
    lookup, failed service check) and the call it requires, with why each value is used."""
    W, H = 600, 324
    fig, ax = canvas(W, H)
    mono = MONO
    text(ax, 8, 20, "Example booking prompt and the required call", size=HEAD, weight="bold")

    def segs(x, y, parts, size=11):
        """Draw one monospace line whose parts have their own colors. Each color is a full-length
        string with the other parts blanked to spaces, so the columns line up exactly."""
        full = "".join(p_[0] for p_ in parts)
        start = 0
        for s_, color, weight in parts:
            line = " " * start + s_ + " " * (len(full) - start - len(s_))
            ax.text(x, y, line, fontsize=size, family=mono, color=color, weight=weight, va="center")
            start += len(s_)

    box(ax, 8, 44, 337, 182, GRAY_L, GRAY_L, r=8)
    text(ax, 20, 64, "Prompt", size=NOTE, weight="bold", color=INK2)
    rows = [
        ([("Request: Parcel: ", INK, "normal"), ("-", INK, "normal"), ("  Depot: ", INK, "normal"), ("146", AQUA_D, "bold")],
         "Depot given, parcel missing"),
        ([("lookup_parcel -> ", INK, "normal"), ("769", AQUA_D, "bold")],
         "Parcel is missing, so use this"),
        ([("lookup_depot  -> ", INK, "normal"), ("613", MUTED, "normal")],
         "Depot is given, so ignore this"),
        ([("check_service(air) -> ", INK, "normal"), ("UNAVAILABLE", RED, "bold")],
         "Air is unavailable, so book rail"),
    ]
    for i, (parts, why) in enumerate(rows):
        y = 98 + i * 34
        segs(20, y, parts)
        arrow(ax, 350, y, 366, y, color=GRAY, lw=1.2, ms=9)
        text(ax, 371, y, why, size=NOTE, color=INK2)
    text(ax, 20, 254, "Required call", size=NOTE, weight="bold", color=INK2)
    box(ax, 8, 268, 584, 40, AQUA_L, AQUA, r=8)
    segs(20, 288, [('{"name":"', INK, "normal"), ("book_rail", AQUA_D, "bold"), ('","arguments":{"parcel":', INK, "normal"),
                   ("769", AQUA_D, "bold"), (',"depot":', INK, "normal"), ("146", AQUA_D, "bold"), ("}}", INK, "normal")])
    save(fig, "09_booking_task.png")


# ---------------------------------------------------------------- figure 10
def tool_call_depth():
    """Percent of 192 booking calls that are exact at each loop count, from booking-calls/results/estimates.csv."""
    import csv
    rows = list(csv.DictReader(open(REPO / "retrieval/booking-calls/results/estimates.csv")))
    def exact(model, setting):
        for r in rows:
            if (r["model"], r["setting"], r["contrast"], r["stratum"], r["metric"]) == (model, str(setting), "value", "all", "exact"):
                return float(r["mean"]) * 100
        raise KeyError((model, setting))
    loops = [1, 2, 3, 4, 8]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.965, bottom=0.15)
    shift = {("ouro14", 1): -5, ("ouro14", 2): -12, ("ouro14", 3): 14, ("ouro26", 2): 10}  # keeps labels off the lines
    series = [("ouro26", "Ouro-2.6B", PLUM_D), ("ouro14", "Ouro-1.4B", PLUM)]
    for key, label, color in series:
        ys = [exact(key, l) for l in loops]
        line(ax, loops, ys, color)
        ring(ax, 4, ys[3], color)
        for l, v in zip(loops, ys):
            ax.annotate(f"{int(v + 0.5)}%", (l, v), xytext=(shift.get((key, l), 0), (12 if l == 4 else 9) if (key == "ouro26") == (l > 2) else (-20 if l == 4 else -17)), textcoords="offset points",
                        ha="center", fontsize=NOTE, color=color, weight="bold")
        # model names sit on the line between 4 and 8 loops, on the same side as that line's percentages
        above = key == "ouro26"
        ax.annotate(label, (6.1, (ys[3] + ys[4]) / 2), xytext=(0, 9 if above else -11), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", fontsize=PANEL, weight="bold", color=color)
    ax.text(4, 55.5, "trained depth", fontsize=NOTE, color=INK2, ha="center")
    ax.set_xticks(loops)
    ax.set_xlim(0.35, 8.4)
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 20, 40, 60], labels=["0%", "20%", "40%", "60%"])
    chart(ax, "Loops", "Exact booking calls")
    fig.savefig(OUT / "10_tool_call_depth.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "10_tool_call_depth.png")


# ---------------------------------------------------------------- figure 11
def retrieval_tests():
    """How the two-hop test separates recall from combining: one two-hop question and its two
    one-hop facts, each asked as its own prompt."""
    W, H = 552, 276
    fig, ax = canvas(W, H)
    # the two-hop question
    box(ax, 20, 20, 512, 62, PURPLE_L, PURPLE, r=8)
    text(ax, 32, 40, "Two-hop question", size=NOTE, weight="bold", color=PURPLE)
    text(ax, 32, 63, "The capital of the country where the Eiffel Tower stands is", size=12)
    text(ax, 470, 63, "Paris", size=PANEL, weight="bold", color=AQUA_D)
    # split into the two facts
    arrow(ax, 110, 84, 110, 124, color=INK2)
    arrow(ax, 442, 84, 442, 124, color=INK2)
    text(ax, 276, 104, "also asked as two separate prompts", size=NOTE, color=INK2, ha="center")
    for x, w, dx, head, prompt, ans in [(20, 246, 170, "Fact 1", "The Eiffel Tower is in", "France"),
                                        (278, 254, 193, "Fact 2", "The capital of France is", "Paris")]:
        box(ax, x, 128, w, 62, GRAY_L, GRAY, r=8)
        text(ax, x + 12, 148, head, size=NOTE, weight="bold", color=INK2)
        text(ax, x + 12, 171, prompt, size=12)
        text(ax, x + dx, 171, ans, size=PANEL, weight="bold", color=AQUA_D)  # right after the prompt
    # the two measurements
    text(ax, 20, 226, "Recall", size=PANEL, weight="bold")
    text(ax, 120, 226, "Are both facts right?", size=12, color=INK2)
    text(ax, 20, 256, "Combining", size=PANEL, weight="bold")
    text(ax, 120, 256, "When both facts are right, is the two-hop answer right?", size=12, color=INK2)
    save(fig, "11_retrieval_tests.png")


# ---------------------------------------------------------------- figure 12
def two_hop_by_loop():
    d = json.loads((REPO / "retrieval/two-hop-facts/results/diagnostics.json").read_text())["two-hop-raw-thf3/ouro26/twohopfact"]
    loops = [1, 2, 3, 4, 6, 8]
    both = [100 * d["both_on_eligible"][str(l)] for l in loops]
    twohop = [19.2, 45.5, 65.3, 73.1, 69.5, 65.3]  # results table in retrieval/two-hop-facts/README.md
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    fig.subplots_adjust(left=0.155, right=0.985, top=0.985, bottom=0.15)
    line(ax, loops, both, AQUA)
    line(ax, loops, twohop, PURPLE)
    ring(ax, 4, both[3], AQUA, "trained depth", offset=(0, 11))
    ring(ax, 4, twohop[3], PURPLE)
    # each label sits beside its own line between 4 and 8 loops, so the chart needs no right margin
    lab = dict(fontsize=PANEL, weight="bold")
    ax.text(8.25, 95.7, "Both facts correct", color=AQUA_D, ha="right", va="center", **lab)
    ax.text(8.25, 56, "Two-hop answer correct", color=PURPLE, ha="right", va="center", **lab)
    ax.set_xticks(loops)
    ax.set_xlim(0.6, 8.4)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20), labels=[f"{v}%" for v in range(0, 101, 20)])
    chart(ax, "Loops", "Questions")
    fig.savefig(OUT / "12_two_hop_by_loop.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "12_two_hop_by_loop.png")


# ---------------------------------------------------------------- figure 13
def tool_result_facts():
    """Sofia Boutella item from agent-episodes/a1_items.json, with distractors collapsed."""
    fig, ax = canvas(588, 248)
    text(ax, 20, 22, "Which calling code does Sofia Boutella’s birth country use?", size=HEAD, weight="bold")
    text(ax, 20, 62, 'search_person("Sofia Boutella")', size=11, family=MONO)
    arrow(ax, 40, 78, 40, 96)
    box(ax, 20, 101, 244, 93, GRAY_L, GRAY)
    text(ax, 32, 121, "Five person records", size=NOTE, color=INK2, weight="bold")
    text(ax, 32, 147, "Sofia Boutella  →  Algeria", color=AQUA_D, weight="bold", size=PANEL)
    text(ax, 32, 174, "Four other people", size=NOTE, color=INK2)
    arrow(ax, 269, 147, 302, 147)
    box(ax, 308, 101, 260, 93, GRAY_L, GRAY)
    text(ax, 320, 124, 'search_country("Algeria")', size=11, family=MONO)
    text(ax, 320, 163, "Calling code in record", size=BODY)
    text(ax, 556, 163, "+213", size=PANEL, weight="bold", color=AQUA_D, ha="right")
    arrow(ax, 328, 197, 328, 220)
    text(ax, 345, 223, 'answer("+213")', size=11, family=MONO)
    save(fig, "13_tool_result_facts.png")


# ---------------------------------------------------------------- figure 14
def agent_result_graphs():
    episodes = json.loads((REPO / "retrieval/agent-episodes/results/summary.json").read_text())

    def panel(ax, heading, xlabel, ticks):
        ax.set_title(heading, fontsize=PANEL, color=PLUM)
        ax.set(xticks=ticks, ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        chart(ax, xlabel)
        ax.tick_params(axis="x", pad=8)  # clear of the markers that sit on the axis at 0%

    def series(ax, xs, ys, label, color, marker, ls="-"):
        line(ax, xs, ys, color, marker, ls, label=label, clip_on=False)

    loops = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.7))
    fig.subplots_adjust(left=.085, right=.98, bottom=.31, top=.89, wspace=.3)
    for ax, model, name in zip(axes, ["ouro14", "ouro26"], ["Ouro-1.4B", "Ouro-2.6B"]):
        panel(ax, name, "Loops (trained depth: 4)", loops)
        for decision, label, color, marker in [
            ("D1", "Select birth record", AQUA, "o"),
            ("E", "Retry name", INK2, "s"),
            ("CF", "Use conflicting record", PURPLE, "^"),
        ]:
            ys = [episodes["a1"]["points"][f"{model} d=4 {decision} @{n}"] for n in loops]
            series(ax, loops, ys, label, color, marker)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=BODY, columnspacing=1.4)
    save(fig, "14_tool_decision_accuracy.png")


# ---------------------------------------------------------------- figure 16
def nanbeige_depth_limit():
    """Post figure 16: Nanbeige's exact courier bookings and valid JSON answers by loop count.

    Reads the courier rows (`w6`) of nanbeige-passes/results/estimates.csv. Both scores are 0% at 1, 3 and 4 loops,
    where two lines would overlap, so the scores are drawn as paired bars."""
    import csv
    loops = [1, 2, 3, 4]
    with open(REPO / "trained-range/nanbeige-passes/results/estimates.csv") as f:
        rate = {(r["metric"], int(r["passes"])): float(r["mean"]) for r in csv.DictReader(f)
                if (r["family"], r["condition"], r["comparison"]) == ("w6", "all", "rate")}
    show = lambda v: f"{int(v + 0.5)}%"  # whole percents, as in figure 10
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.2)
    width = 0.36
    for side, metric, name, color, dark, ha in ((-1, "valid_json", "Valid JSON", "#b9b8b1", INK2, "right"),
                                                (1, "exact", "Exact calls", BLUE, BLUE_D, "left")):
        for k in loops:
            v = rate[metric, k]
            x = k + side * (width / 2 + 0.015)
            ax.bar(x, v, width, color=color, zorder=3)
            ax.annotate(show(v), (x, v), xytext=(0, 3), textcoords="offset points", fontsize=NOTE, weight="bold",
                        color=dark, ha="center", va="bottom")
        # each name sits beside its own bar at the trained depth, the only loop count above zero
        ax.text(2 + side * (width + 0.08), rate[metric, 2] * 0.75, name, fontsize=PANEL, weight="bold", color=dark, ha=ha,
                va="center")
    ax.set_xticks(loops, labels=["1", "2 (trained depth)", "3", "4"])
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 20, 40, 60], labels=["0%", "20%", "40%", "60%"])
    chart(ax, "Loops")
    ax.tick_params(axis="x", length=0)
    fig.savefig(OUT / "16_nanbeige_depth_limit.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "16_nanbeige_depth_limit.png")


# ---------------------------------------------------------------- figure 17
FLOW_W, FLOW_H, FLOW_STEP = 200, 42, 64  # box size and row step shared by figures 06, 20 and 22; 06 passes a smaller width


def flow(ax, x, top, items, w=FLOW_W):
    """One column of boxes joined by gray arrows. items: (row, label, fill, edge) or (row, label, fill, edge, options)."""
    cx, previous = x + w / 2, None
    for row, label, fc, ec, *options in items:
        kw = {"size": BODY, "h": FLOW_H, **(options[0] if options else {})}
        y = top + row * FLOW_STEP - (kw["h"] - FLOW_H) / 2
        if previous is not None:
            arrow(ax, cx, previous, cx, y)
        h = kw.pop("h")
        box(ax, x, y, w, h, fc, ec, label, **kw)
        previous = y + h
    return cx, previous


def column_head(ax, x, name, models, color):
    text(ax, x, 30, name, size=HEAD, weight="bold", color=color)
    text(ax, x, 54, models, size=NOTE, color=INK2)


def input_line(ax, x, top, source, targets, label, ls="-", w=FLOW_W):
    """The purple line that carries the input from its row into the loop rows, on the right of a column."""
    right, bus = x + w, x + w + 26
    mid = [top + k * FLOW_STEP + FLOW_H / 2 for k in (source, *targets)]
    ax.plot([right, bus, bus], [mid[0], mid[0], mid[-1]], color=PURPLE, lw=2, ls=ls, solid_capstyle="round")
    for y in mid[1:]:
        arrow(ax, bus, y, right, y, color=PURPLE, lw=2, ls=ls)
    text(ax, bus + 10, (mid[0] + mid[1]) / 2, label, size=NOTE, color=PURPLE)


def regular_passes():
    """Post figure 17: what extra passes mean for the regular Llama sibling.

    The 16-layer model runs layers 1-6 and 13-16 once. Each extra pass runs layers 7-12
    again, with the same weights, before layers 13-16 (regular-layer-choice/PREREGISTRATION.md,
    rule middle6 = layers 7-12, one-based).
    """
    W, H = 680, 270
    fig, ax = canvas(W, H)
    text(ax, 16, 20, "Regular Llama with layers 7 to 12 repeated", size=HEAD, weight="bold")
    bw, bh, gap, x0 = 74, 46, 22, 108
    rows = [(60, "1 pass", ["once", "rep", "last"]),
            (178, "3 passes", ["once", "rep", "rep", "rep", "last"])]
    labels = {"once": "Layers\n1–6", "rep": "Layers\n7–12", "last": "Layers\n13–16"}
    for y, name, blocks in rows:
        text(ax, 16, y + bh / 2, name, size=PANEL, weight="bold")
        for i, kind in enumerate(blocks):
            x = x0 + i * (bw + gap)
            if kind == "rep":
                box(ax, x, y, bw, bh, ORANGE_L, ORANGE, labels[kind], size=NOTE, lw=1.6)
            else:
                box(ax, x, y, bw, bh, GRAY_L, GRAY, labels[kind], size=NOTE, lw=1.2)
            if i:
                arrow(ax, x - gap + 3, y + bh / 2, x - 3, y + bh / 2, ms=11)
        end = x0 + len(blocks) * (bw + gap) - gap
        arrow(ax, end + 3, y + bh / 2, end + gap, y + bh / 2, ms=11)
        text(ax, end + gap + 6, y + bh / 2, "answer", size=12, color=INK2)
        yb = y + bh + 8
        for i in range(blocks.count("rep")):
            x = x0 + (i + 1) * (bw + gap)
            ax.plot([x, x, x + bw, x + bw], [yb, yb + 6, yb + 6, yb], color=ORANGE, lw=1.4)
            text(ax, x + bw / 2, yb + 20, f"pass {i + 1}", size=11.5, color=ORANGE_D, ha="center",
                 weight="bold")
    save(fig, "17_regular_passes.png")


# ---------------------------------------------------------------- figure 20
def state_swap():
    """Post figure 20: the path-independence swap in a read-once and a re-reading model, on the rows of figure 06."""
    W, H = 560, 590
    fig, ax = canvas(W, H)
    lx, rx, top, w = 20, 248, 78, 192
    column_head(ax, lx, "Read once", "Ouro", PLUM)
    column_head(ax, rx, "Re-read every loop", "Huginn, Recurrent Llama", BLUE_D)
    prompt = (0, "“The capital of France is”", GRAY_L, GRAY, {"size": NOTE})
    swap = (3, "swap in the loop-8 state\nof “The capital of Japan is”", RED_L, RED, {"size": SMALL, "h": 52, "color": RED})
    left = flow(ax, lx, top, [prompt, (2, "loops 1 to 8", PLUM_L, PLUM), swap, (4, "loops 9 to 64", PLUM_L, PLUM),
                              (6, "LM head", AQUA_L, AQUA)], w=w)
    right = flow(ax, rx, top, [prompt, (1, "prelude", PURPLE_L, PURPLE), (2, "loops 1 to 8", BLUE_L, BLUE), swap,
                               (4, "loops 9 to 64", BLUE_L, BLUE), (5, "coda", PURPLE_L, PURPLE),
                               (6, "LM head", AQUA_L, AQUA)], w=w)
    for (cx, y), answer, color in ((left, "Tokyo, later wrong", RED), (right, "Paris", AQUA_D)):
        arrow(ax, cx, y, cx, y + 22)
        text(ax, cx, y + 38, answer, size=PANEL, weight="bold", color=color, ha="center")
    input_line(ax, rx, top, 1, (2, 4), "encoded\n“France”", w=w)
    save(fig, "20_state_swap.png")


# ---------------------------------------------------------------- figure 22
def input_interventions():
    """Post figure 22: adding the input to Ouro and removing the re-read input from Recurrent Llama 4, on the
    rows of figure 20."""
    W, H = 660, 528
    fig, ax = canvas(W, H)
    lx, rx, top = 20, 340, 78
    column_head(ax, lx, "Adding the input", "Ouro, trained to read once", PLUM)
    column_head(ax, rx, "Removing the input", "Recurrent Llama 4, trained to re-read", BLUE_D)
    left = flow(ax, lx, top, [(0, "input", GRAY_L, GRAY), (1, "embedding", GRAY_L, GRAY),
                              (2, "loops 1 to 8", PLUM_L, PLUM), (3, "loops 9 to 64", PLUM_L, PLUM),
                              (5, "LM head", AQUA_L, AQUA)])
    right = flow(ax, rx, top, [(0, "input", GRAY_L, GRAY), (1, "prelude", PURPLE_L, PURPLE),
                               (2, "loops 1 to 8", BLUE_L, BLUE), (3, "loops 9 to 64", BLUE_L, BLUE),
                               (4, "coda", PURPLE_L, PURPLE), (5, "LM head", AQUA_L, AQUA)])
    # Ouro: input embeddings times alpha, added to the state before every loop.
    input_line(ax, lx, top, 1, (2, 3), "input × α,\nadded", ls=(0, (4, 2)))
    # Recurrent Llama 4: the encoded input reaches loops 1 to 8, zeros reach loops 9 to 64.
    input_line(ax, rx, top, 1, (2,), "encoded\ninput")
    zx, zy = rx + FLOW_W + 22, top + 3 * FLOW_STEP + FLOW_H / 2
    box(ax, zx, zy - 14, 50, 28, PAPER, MUTED, "zeros", size=NOTE, color=INK2, lw=1, ls=(0, (3, 2)))
    arrow(ax, zx, zy, rx + FLOW_W, zy, color=MUTED, lw=2, ls=(0, (3, 2)))
    for cx, y in (left, right):
        arrow(ax, cx, y, cx, y + 22)
        text(ax, cx, y + 38, "wrong by loop 64", size=PANEL, weight="bold", color=RED, ha="center")
    save(fig, "22_input_interventions.png")


# ---------------------------------------------------------------- figure 24
def tracing_attention():
    """Post figure 24: attention from the question onto each line of an 8-hop chain, regular against looped.

    Rows are the chain's lines and columns are layers or loops. Names x8 to x1 stand for the random names in the
    test programs. The models are the seed-17 pair trained on 16,384 programs in tracing-inside/summary.json."""
    from matplotlib.colors import LinearSegmentedColormap
    s = json.loads((REPO / "one-rule/tracing-inside/summary.json").read_text())
    lines = [f"x{j} = x{j - 1}" for j in range(8, 1, -1)] + ["x1 = 7"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.75), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.925, bottom=0.215, wspace=0.07)
    for ax, key, unit, head, shades, dark in (
            (axes[0], "17-16384-regular", "Layer", "Regular: 8 separate layers", ["#fdf6f2", ORANGE, "#9a3a14"], ORANGE_D),
            (axes[1], "17-16384-looped", "Loop", "Looped: 1 layer run 8 times", ["#f4f8fd", BLUE, "#184f96"], BLUE_D)):
        cmap = LinearSegmentedColormap.from_list(unit, shades)
        grid = np.array(s[key]["attention8"]["grid"]).T        # [line, layer or loop]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for j in range(8):
            for k in range(8):
                if j == k or grid[j, k] >= 0.05:
                    ax.text(k, j, f"{100 * grid[j, k]:.0f}", ha="center", va="center", fontsize=NOTE,
                            weight="bold" if j == k else "normal", color="white" if grid[j, k] > 0.5 else INK)
        for k in range(8):
            ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec=INK, lw=1.5, clip_on=False, zorder=3))
        for side in ax.spines.values():
            side.set(visible=True, color=GRID)
        ax.set_xticks(range(8), [str(i + 1) for i in range(8)])
        ax.set_yticks(range(8), lines)
        ax.grid(False)
        ax.tick_params(labelsize=BODY)
        ax.set_xlabel(unit, fontsize=12.5)
        ax.set_title(head, fontsize=PANEL, color=dark, pad=8)
    for label in axes[0].get_yticklabels():
        label.set(family=MONO, fontsize=11)
    axes[0].set_ylabel("Lines to follow, for question x8", fontsize=12.5)
    fig.patches.append(Rectangle((0.03, 0.063), 0.03, 0.03, transform=fig.transFigure, fc="none", ec=INK, lw=1.5))
    fig.text(0.072, 0.066, "the correct line to read at this step", fontsize=NOTE)
    fig.text(0.03, 0.017, "Numbers: how much of the question's attention each line gets, in percent", fontsize=NOTE,
             color=INK2)
    fig.savefig(OUT / "24_tracing_attention.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "24_tracing_attention.png")


# ---------------------------------------------------------------- figure 25
def expert_grid(ax, x, y, chosen, color, first=1, eb=34, eg=4):
    """Sixteen experts in a 4 × 4 grid, numbered from `first`, with the chosen numbers filled in."""
    for i in range(16):
        r, c = divmod(i, 4)
        on = first + i in chosen
        box(ax, x + c * (eb + eg), y + r * (eb + eg), eb, eb, color if on else "#f4f4f1",
            color if on else AXIS, f"E{first + i}", size=11, color="white" if on else MUTED,
            weight="bold" if on else "normal", r=4)
    return 4 * eb + 3 * eg

ROUTER, ROUTER_L = INK2, GRAY_L


def plus(ax, x, y, r=9, color=INK):
    """The point where a layer part's output is added to the token's hidden state."""
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=1.5, zorder=3))
    for dx, dy in ((r * 0.55, 0), (0, r * 0.55)):
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=1.6, zorder=4)


def moe_layer():
    """Post figure 25: where a mixture of experts sits in a language model, in three zoom levels.
    Top, the whole model. Middle, one layer, where the outputs of attention and of the MLP are each
    added to the hidden state. Bottom, the MLP slot filled by one MLP or by a router and experts.
    Normalization is left out. The expert picks and the scores 0.7 and 0.3 are illustrative."""
    W, H = 680, 592
    fig, ax = canvas(W, H)
    slot, slot_l = PURPLE, PURPLE_L

    def zoom(x1, x2, y, xa, xb, y2):
        for u, v in ((x1, xa), (x2, xb)):
            ax.plot([u, v], [y, y2], color=MUTED, lw=1.1, ls=(0, (4, 3)), zorder=1.5)

    # 1. the whole model
    cy, h = 66, 40
    parts = [("“is”", 40, None, None), ("embedding", 92, GRAY_L, GRAY), ("layer 1", 70, "white", AXIS),
             ("layer 2", 70, GRAY_L, INK2), ("…", 24, None, None), ("layer N", 70, "white", AXIS),
             ("LM head", 80, AQUA_L, AQUA), ("Seoul", 52, None, None)]
    x, gap, place = 12, 22, {}
    for i, (name, w, fc, ec) in enumerate(parts):
        if fc:
            box(ax, x, cy - h / 2, w, h, fc, ec, name, size=12)
        else:
            text(ax, x + w / 2, cy, name, size=13, weight="bold", ha="center",
                 color=AQUA_D if name == "Seoul" else INK)
        place[name] = (x, x + w)
        if i < len(parts) - 1:
            arrow(ax, x + w + 3, cy, x + w + gap - 3, cy, ms=11)
        x += w + gap

    # 2. one layer
    top, ph = 124, 142
    zoom(*place["layer 2"], cy + h / 2, 12, W - 12, top)
    box(ax, 12, top, W - 24, ph, "#faf9f6", INK2, r=8, lw=1.4)
    text(ax, 24, top + 18, "One layer", size=HEAD, weight="bold")
    cy = top + 92
    box(ax, 26, cy - 24, 74, 48, GRAY_L, GRAY, "hidden\nstate", size=12)
    box(ax, 164, cy - 24, 96, 48, "white", INK2, "attention", size=BODY)
    plus(ax, 296, cy)
    box(ax, 366, cy - 24, 112, 48, slot_l, slot, "MLP or MoE", size=12, weight="bold", color=slot, lw=1.8)
    plus(ax, 514, cy)
    box(ax, 572, cy - 24, 82, 48, GRAY_L, GRAY, "new\nstate", size=12)
    for u, v in ((100, 164), (260, 287), (305, 366), (478, 505), (523, 572)):
        arrow(ax, u + 2, cy, v - 2, cy, ms=11)
    for u, v in ((132, 296), (334, 514)):               # the state also skips past each part
        ax.plot([u, u, v], [cy, cy - 42, cy - 42], color=INK2, lw=1.6)
        arrow(ax, v, cy - 42, v, cy - 10, ms=11)
        text(ax, (u + v) / 2, cy - 53, "state kept", size=11.5, color=INK2, ha="center")

    # 3. what fills the slot
    top2, ph2 = 318, 254
    zoom(366, 478, cy + 24, 12, W - 12, top2)
    lw_, rx = 184, 208
    box(ax, 12, top2, lw_, ph2, "#f6f2fd", slot, r=8, lw=1.4)
    text(ax, 24, top2 + 19, "One MLP", size=PANEL, weight="bold", color=slot)
    box(ax, rx, top2, W - 12 - rx, ph2, "#f6f2fd", slot, r=8, lw=1.4)
    text(ax, rx + 12, top2 + 19, "MoE: a router and 16 experts", size=PANEL, weight="bold", color=slot)
    gy, gw = top2 + 48, 148
    cy = gy + gw / 2
    box(ax, 30, gy, gw, gw, slot, slot, "MLP", size=16, weight="bold", color="white")
    text(ax, 104, gy + gw + 26, "all of it runs", size=12, color=INK2, ha="center")
    box(ax, rx + 10, cy - 40, 92, 80, ROUTER_L, ROUTER, "router\nscores 16,\nkeeps top 2", size=11)
    gx = rx + 124
    arrow(ax, rx + 102, cy, gx - 3, cy, ms=11)
    expert_grid(ax, gx, gy, (3, 12), slot)
    text(ax, gx + gw / 2, gy + gw + 26, "2 run, 14 do not", size=12, color=INK2, ha="center")
    ox = gx + gw + 22
    arrow(ax, gx + gw + 3, cy, ox - 3, cy, ms=11)
    box(ax, ox, cy - 40, W - 24 - ox, 80, "white", slot, "weighted sum\n0.7 × E3 output\n+ 0.3 × E12 output", size=11.5)
    save(fig, "25_moe_layer.png")


# ---------------------------------------------------------------- figure 26
def moe_in_loop():
    """Post figure 26: one token through three layer passes of a regular MoE and of a looped MoE.
    The loop has layers A and B, as in figure 02, so loop 2 starts from h2. The first and third
    passes are drawn in full and the second is a small box. The plus is where the experts' output
    joins the state that attention produced. Expert picks are illustrative."""
    W, H = 680, 650
    fig, ax = canvas(W, H)
    pw, ph, st, gap, mid = 225, 218, 28, 12, 32   # panel, state box, arrow gap, middle layer box
    subs = "₀₁₂₃"

    def row(y0, head, stats, color, dark, light, first_pass, middle, third_pass, loops=None):
        text(ax, 10, y0, head, size=HEAD, weight="bold", color=dark)
        top = y0 + 24
        cy = top + 34 + 74

        def state(x, k):
            box(ax, x, cy - 20, st, 40, GRAY_L, GRAY, f"h{subs[k]}", size=13)
            return x + st

        def step(x):
            arrow(ax, x + 1, cy, x + gap - 1, cy, ms=9)
            return x + gap

        def panel(px, name, att, router, first, chosen):
            box(ax, px, top, pw, ph, light, color, r=8, lw=1.4)
            text(ax, px + 10, top + 17, name, size=PANEL, weight="bold", color=dark)
            gy, bw = top + 34, 64
            box(ax, px + 6, gy, bw, 58, "white", color, att, size=10.5)
            box(ax, px + 6, gy + 90, bw, 58, ROUTER_L, ROUTER, router, size=10.5)
            arrow(ax, px + 38, gy + 60, px + 38, gy + 88, ms=10)
            gx = px + 79
            gw = expert_grid(ax, gx, gy + 11, chosen, dark, first, eb=28, eg=3)
            sx, yb = px + pw - 12, gy + 174      # add point, and the row the kept state runs along
            arrow(ax, gx + gw + 1, cy, sx - 9, cy, ms=7)
            plus(ax, sx, cy, r=8)
            ax.plot([px + 38, px + 74.5, px + 74.5, sx], [cy, cy, yb, yb], color=INK2, lw=1.4)
            arrow(ax, sx, yb, sx, cy + 9, lw=1.4, ms=10)
            text(ax, gx + gw / 2, gy + gw + 25, "picks " + ", ".join(f"E{e}" for e in chosen), size=12,
                 weight="bold", color=dark, ha="center")
            return px + pw

        x1 = step(state(10, 0))
        x = step(panel(x1, *first_pass))
        x = step(state(x, 1))
        box(ax, x, top, mid, ph, light, color, r=6, lw=1.4)
        ax.text(x + mid / 2, cy, middle, fontsize=11.5, weight="bold", color=dark, ha="center", va="center",
                rotation=-90)
        xm = x + mid
        x3 = step(state(step(xm), 2))
        x = step(panel(x3, *third_pass))
        state(x, 3)
        ys = top + ph + 20
        if loops:
            yb = top + ph + 8
            for xa, xb, name in ((x1, xm, "loop 1"), (x3, x3 + pw, "loop 2, first layer")):
                ax.plot([xa, xa, xb, xb], [yb, yb + 6, yb + 6, yb], color=color, lw=1.4)
                text(ax, (xa + xb) / 2, yb + 20, name, size=11.5, weight="bold", color=dark, ha="center")
            ys += 32
        text(ax, 10, ys, stats, size=BODY, color=INK)

    row(28, "Regular MoE: each layer has its own router and experts",
        "Stores 3 routers and 48 experts. Makes 6 expert runs in these 3 layer passes.",
        ORANGE, ORANGE_D, "#fdf1eb",
        ("Layer 1", "attention\n1", "router\n1", 1, (3, 12)), "Layer 2 (E17 to E32)",
        ("Layer 3", "attention\n3", "router\n3", 33, (38, 41)))
    row(328, "Looped MoE: layers A and B repeat",
        "Stores 2 routers and 32 experts. Makes 6 expert runs in these 3 layer passes.",
        BLUE, BLUE_D, "#eef4fc",
        ("Layer A", "attention\nA", "router\nA", 1, (3, 12)), "Layer B (E17 to E32)",
        ("Layer A again", "attention\nA", "router\nA", 1, (6, 12)), loops=True)
    save(fig, "26_moe_in_loop.png")


# stored_vs_compute is last because it needs the two Llama checkpoints in the local Hugging Face cache
FIGURES = [architecture_overview, layers_and_loops, architecture_detail, weight_values, reread_vs_once,
           training_unrolled, training_choices, booking_task, tool_call_depth, retrieval_tests, two_hop_by_loop,
           tool_result_facts, agent_result_graphs, nanbeige_depth_limit, regular_passes, state_swap,
           input_interventions, tracing_attention, moe_layer, moe_in_loop, stored_vs_compute]

if __name__ == "__main__":
    import sys
    chosen = {f.__name__: f for f in FIGURES}
    for name in sys.argv[1:] or chosen:
        chosen[name]()
