"""Animated walk through the looped Life Transformer for posts/2026/40_en_loop_transformers.md.

Borrows two techniques from well-known Transformer animations: tokens drawn as unfilled circles
that fill once attention has mixed in other tokens (Google Research blog, August 2017), and each
step's output fed into the next step (Jay Alammar, The Illustrated Transformer). The architecture
strip follows LifeTransformer and LocalBlock in life-loop/train.py at 24a3843: an embedding, one
block with shared weights run T times, and a readout after every loop. Boards follow the Life rule
on an 8 x 8 wrapped board; the trained models read 16 x 16 boards.

    uv run --no-project --with matplotlib --with pillow --with numpy \
        python experiments/loop-transformer/post-figures/life_gif.py
"""
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

from primer_figures import (AQUA, AQUA_L, AXIS, BLUE, BLUE_L, GRAY_L, GRID, INK, INK2, MUTED, OUT,
                            PAPER, PURPLE, PURPLE_L, arrow, box, canvas, text)

W, H = 680, 640
SIDE = 8
LIVE, GRAY = "#2f2f2c", "#a8a69e"
BX, BY, CELL = 40, 150, 40           # main board: the model's state, one circle per cell
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
FOCUS = (2, 1)                       # dead in generation 0 with 3 live neighbors, born in generation 1


def life_step(board):
    near = sum(np.roll(board, (dy, dx), axis=(0, 1)) for dy, dx in OFFSETS)
    return ((near == 3) | ((board == 1) & (near == 2))).astype(np.uint8)


def generations(n):
    board = np.zeros((SIDE, SIDE), np.uint8)
    for y, x in ((1, 2), (2, 3), (3, 1), (3, 2), (3, 3)):   # a glider
        board[y, x] = 1
    out = [board]
    for _ in range(n):
        out.append(life_step(out[-1]))
    return out


def center(y, x):
    return BX + (x + .5) * CELL, BY + (y + .5) * CELL


def mini_board(ax, x0, y0, board, s=12):
    for y in range(SIDE):
        for x in range(SIDE):
            fc = PAPER if board is None else (LIVE if board[y, x] else GRAY_L)
            ax.add_patch(Rectangle((x0 + x * s, y0 + y * s), s, s, fc=fc, ec=PAPER if board is not None else GRID,
                                   lw=1))


def frame(caption, sub, *, state, ring, fill, active=None, loop=1, readout=None, gen0=None,
          focus=False, mesh=False, back=False):
    """state: None (empty grid), 'ring', 'mixed' or 'filled'. ring/fill: boards for colors."""
    fig, ax = canvas(W, H)
    text(ax, 40, 30, caption, size=17, weight="bold")
    text(ax, 40, 60, sub, size=12.5, color=INK2)

    # ---- main board: what each cell holds inside the model
    text(ax, BX, 132, "Inside the model: 32 numbers per cell", size=11, color=INK2)
    ax.add_patch(Rectangle((BX, BY), SIDE * CELL, SIDE * CELL, fc=PAPER, ec=GRID, lw=1))
    for k in range(1, SIDE):
        ax.plot([BX + k * CELL] * 2, [BY, BY + SIDE * CELL], color=GRID, lw=.8)
        ax.plot([BX, BX + SIDE * CELL], [BY + k * CELL] * 2, color=GRID, lw=.8)
    if mesh:
        for y in range(SIDE):
            for x in range(SIDE):
                for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < SIDE and 0 <= xx < SIDE:
                        (x1, y1), (x2, y2) = center(y, x), center(yy, xx)
                        ax.plot([x1, x2], [y1, y2], color=PURPLE, lw=.9, alpha=.35, zorder=1)
    if focus:
        fy, fx = FOCUS
        for dy, dx in OFFSETS:
            ax.add_patch(Rectangle((BX + (fx + dx) * CELL + 1, BY + (fy + dy) * CELL + 1), CELL - 2, CELL - 2,
                                   fc=PURPLE_L, ec="none", zorder=1.2))
        ax.add_patch(Rectangle((BX + fx * CELL + 1.5, BY + fy * CELL + 1.5), CELL - 3, CELL - 3, fc="none",
                               ec=PURPLE, lw=2.4, zorder=4))
        fcx, fcy = center(fy, fx)
        for dy, dx in OFFSETS:
            nx, ny = center(fy + dy, fx + dx)
            ax.add_patch(FancyArrowPatch((nx, ny), (fcx, fcy), arrowstyle="-|>", mutation_scale=13, color=PURPLE,
                                         lw=2, shrinkA=11, shrinkB=11, zorder=5))
    if state:
        for y in range(SIDE):
            for x in range(SIDE):
                cx, cy = center(y, x)
                edge = LIVE if ring[y, x] else GRAY
                if state == "ring":
                    fc = LIVE if ring[y, x] else PAPER
                elif state == "mixed":
                    fc = PURPLE_L
                else:
                    fc = LIVE if fill[y, x] else PAPER
                ax.add_patch(Circle((cx, cy), 11, fc=fc, ec=edge, lw=2, zorder=3))
    # legend
    ly = BY + SIDE * CELL + 30
    items = [(LIVE, LIVE, "encodes alive"), (PAPER, GRAY, "encodes dead"),
             (PURPLE_L, INK2, "after attention: neighbors mixed in")]
    for i, (fc, ec, label) in enumerate(items):
        lx = BX + (i % 2) * 170
        yy = ly + (i // 2) * 26
        ax.add_patch(Circle((lx + 8, yy), 7, fc=fc, ec=ec, lw=1.5))
        text(ax, lx + 22, yy, label, size=10.5, color=INK2)
    text(ax, BX, H - 22, "Board drawn at 8 × 8. The models read 16 × 16 boards.", size=10, color=MUTED)

    # ---- architecture strip
    cx = 530
    text(ax, 482, 116, "Input board", size=10.5, color=INK2)
    mini_board(ax, 482, 126, gen0)
    text(ax, 590, 174, "Generation 0", size=10, color=MUTED)
    arrow(ax, cx, 224, cx, 244, color=INK2, ms=10, lw=1.4)

    def stage(name, y, h, label, sub=None, on_fc=BLUE_L, on_ec=BLUE):
        on = active == name
        box(ax, 430, y, 200, h, on_fc if on else PAPER, on_ec if on else AXIS, None, lw=2.4 if on else 1.1)
        if sub:
            text(ax, cx, y + h / 2 - 8, label, size=11.5, weight="bold", ha="center", color=INK if on else INK2)
            text(ax, cx, y + h / 2 + 9, sub, size=10, ha="center", color=INK2 if on else MUTED)
        else:
            text(ax, cx, y + h / 2, label, size=11.5, weight="bold", ha="center", color=INK if on else INK2)

    stage("embed", 246, 34, "Embedding, 2 × 32")
    arrow(ax, cx, 280, cx, 300, color=INK2, ms=10, lw=1.4)
    box(ax, 412, 300, 236, 150, "#f3f8fe", BLUE, None, r=10, lw=1.6)
    text(ax, cx, 316, f"Block, loop {loop}" if loop else "Block × T", size=11, weight="bold", ha="center",
         color=BLUE)
    stage("attn", 332, 46, "Attention", "8 neighbors per cell", on_fc=PURPLE_L, on_ec=PURPLE)
    arrow(ax, cx, 378, cx, 392, color=INK2, ms=9, lw=1.2)
    stage("ff", 392, 46, "Feed-forward", "each cell alone")
    if back:
        ax.plot([412, 398, 398], [430, 430, 322], color=BLUE, lw=2.4, ls=(0, (4, 3)))
        arrow(ax, 398, 322, 428, 322, color=BLUE, ms=11, lw=2.4)
    else:
        ax.plot([412, 398, 398], [430, 430, 322], color=AXIS, lw=1.1, ls=(0, (4, 3)))
        arrow(ax, 398, 322, 428, 322, color=AXIS, ms=9, lw=1.1)
    arrow(ax, cx, 450, cx, 468, color=INK2, ms=10, lw=1.4)
    stage("read", 468, 34, "Readout, 32 → 1", on_fc=AQUA_L, on_ec=AQUA)
    arrow(ax, cx, 502, cx, 518, color=INK2, ms=10, lw=1.4)
    mini_board(ax, 482, 520, readout[1] if readout else None)
    if readout:
        text(ax, 590, 568, f"Generation {readout[0]}", size=10, color=INK2)

    buf = BytesIO()
    fig.savefig(buf, dpi=150, format="png")
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def main():
    g = generations(4)
    frames = []

    def add(ms, *args, **kw):
        frames.append((frame(*args, **kw), ms))

    add(1600, "A board goes in", "Each cell is one token, dead or alive", state=None, ring=g[0], fill=g[0],
        gen0=g[0], loop=0)
    add(2000, "Embedding", "Each cell becomes 32 numbers: the dead row or the alive row",
        state="ring", ring=g[0], fill=g[0], gen0=g[0], active="embed", loop=0)
    add(2600, "Attention: a cell reads its 8 neighbors", "Its query is compared with their 8 keys only",
        state="ring", ring=g[0], fill=g[0], gen0=g[0], active="attn", focus=True)
    add(2200, "Every cell does this at once", "Attention is the only step where cells share information",
        state="mixed", ring=g[0], fill=g[0], gen0=g[0], active="attn", mesh=True)
    add(2200, "Feed-forward: each cell updates alone", "Now its 32 numbers encode generation 1",
        state="filled", ring=g[0], fill=g[1], gen0=g[0], active="ff")
    add(2000, "Readout after the loop", "32 numbers become one alive score per cell",
        state="filled", ring=g[0], fill=g[1], gen0=g[0], active="read", readout=(1, g[1]))
    add(2400, "The same block runs again", "Loop 2 starts from the 32 numbers, not from the board",
        state="filled", ring=g[1], fill=g[1], gen0=g[0], readout=(1, g[1]), loop=2, back=True)
    for t in (2, 3):
        add(1100, f"Loop {t}: attention", "Every cell reads its 8 neighbors",
            state="mixed", ring=g[t - 1], fill=g[t - 1], gen0=g[0], active="attn", mesh=True, loop=t,
            readout=(t - 1, g[t - 1]))
        add(1100, f"Loop {t}: feed-forward", f"Each cell now encodes generation {t}",
            state="filled", ring=g[t - 1], fill=g[t], gen0=g[0], active="ff", loop=t, readout=(t - 1, g[t - 1]))
        add(1300, f"Loop {t}: readout", f"Loop {t} gives generation {t}",
            state="filled", ring=g[t - 1], fill=g[t], gen0=g[0], active="read", loop=t, readout=(t, g[t]))
    add(3000, "T loops give generation T", "One loop moves information one cell, like one Life step",
        state="filled", ring=g[3], fill=g[3], gen0=g[0], loop=0, readout=(3, g[3]))

    images, durations = zip(*frames)
    montage = Image.new("RGB", (images[0].width, images[0].height * len(images)))
    for i, im in enumerate(images):
        montage.paste(im, (0, i * im.height))
    palette = montage.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path = OUT / "57_life_loop_architecture.gif"
    paletted[0].save(path, save_all=True, append_images=paletted[1:], duration=list(durations), loop=0,
                     optimize=True)
    if len(sys.argv) > 1:                       # optional folder for checking single frames
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(images):
            im.save(folder / f"frame-{i:02d}.png")
    print("wrote", path, len(images), "frames")


if __name__ == "__main__":
    main()
