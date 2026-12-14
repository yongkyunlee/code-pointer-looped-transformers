"""Animated walk through one Life cell's attention, with the trained model's own numbers.

Reads the seed-17 tied_every checkpoint from life-loop/life-loop-results.zip and the model code in
life-loop/train.py at 24a3843. At loop 1 every cell holds one of the two embedding rows, so there are
only two keys and two values (dead and alive), and the attention output for a cell depends only on its
own state and how many of its 8 neighbors are alive. The focus cell is dead with 3 live neighbors.

    uv run --no-project --with torch --with matplotlib --with pillow --with numpy \
        python experiments/loop-transformer/post-figures/life_attention_gif.py [frame-folder]
"""
import math
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

from primer_figures import (AXIS, INK, INK2, MUTED, ORANGE, OUT, PAPER, PURPLE, PURPLE_L, ROOT, arrow, box,
                            canvas, text)

sys.path.insert(0, str(ROOT / "life-loop"))
import train as life  # noqa: E402

W, H = 680, 424
STEPS = ["Linear 32 → 24", "q · k / √8", "softmax", "weighted sum", "Linear 8 → 32"]
LIVE, GRAY = "#2f2f2c", "#a8a69e"
NEIGHBORS = [[0, 0, 1], [0, None, 0], [0, 1, 1]]    # 3 x 3 around the focus cell; None is the cell itself


def numbers():
    with ZipFile(ROOT / "life-loop" / "life-loop-results.zip") as z:
        payload = torch.load(BytesIO(z.read("jobs/17-tied_every/checkpoint.pt")), map_location="cpu",
                             weights_only=True)
    model = life.LifeTransformer("tied_every")
    model.load_state_dict(payload["weights"], strict=True)
    block = model.blocks[0]
    with torch.no_grad():
        z = block.qkv(block.norm1(model.cells.weight)).numpy()       # rows: dead, alive
    q, k, v = z[:, :8], z[:, 8:16], z[:, 16:]
    score = q @ k.T / math.sqrt(8)                                    # [center, neighbor]

    def mix(center, n):
        e_live, e_dead = math.exp(score[center, 1]), math.exp(score[center, 0])
        total = n * e_live + (8 - n) * e_dead
        w_live, w_dead = e_live / total, e_dead / total
        return w_live, w_dead, n * w_live

    return q, k, v, score, mix


def strip(ax, x, y, values, scale, cw=36, h=26):
    for i, val in enumerate(values):
        tone = min(abs(val) / scale, 1)
        fc = PURPLE if val >= 0 else ORANGE
        ax.add_patch(Rectangle((x + i * cw, y), cw - 2, h, fc=fc, alpha=.15 + .6 * tone, ec="none"))
        text(ax, x + i * cw + (cw - 2) / 2, y + h / 2, f"{val:.1f}".replace("-0.0", "0.0").replace("-", "−"), size=9.5, ha="center", color=INK)


def frame(caption, labels, right, step):
    fig, ax = canvas(W, H)
    text(ax, 40, 30, caption, size=17, weight="bold")
    gx, gy, c = 40, 76, 76
    for r in range(3):
        for col in range(3):
            x, y = gx + col * c, gy + r * c
            alive = NEIGHBORS[r][col]
            ax.add_patch(Rectangle((x, y), c, c, fc=PURPLE_L if alive is not None else PAPER, ec=PAPER, lw=3))
            ax.add_patch(Circle((x + c / 2, y + 24), 10, fc=LIVE if alive else PAPER, ec=LIVE if alive else GRAY,
                                lw=2))
            label = labels.get("center" if alive is None else ("live" if alive else "dead"), "")
            text(ax, x + c / 2, y + 54, label, size=12, ha="center", weight="bold" if alive is None else "normal",
                 color=INK if alive is None else INK2)
    ax.add_patch(Rectangle((gx + c + 2, gy + c + 2), c - 4, c - 4, fc="none", ec=PURPLE, lw=2.4))
    right(ax)
    text(ax, 40, 326, "Attention", size=11, weight="bold", color=PURPLE)
    box(ax, 170, 338, 340, 66, PAPER, AXIS, None, r=8, lw=1, ls=(0, (3, 2)))
    text(ax, 180, 350, "scaled dot-product attention", size=9.5, color=MUTED)
    xs = [(40, 112), (180, 92), (286, 92), (392, 108), (528, 112)]
    for i, (name, (x, w)) in enumerate(zip(STEPS, xs)):
        on = i == step
        box(ax, x, 362, w, 32, PURPLE_L if on else PAPER, PURPLE if on else AXIS, None, lw=2.2 if on else 1.1)
        text(ax, x + w / 2, 378, name, size=10, ha="center", weight="bold" if on else "normal",
             color=INK if on else MUTED)
    for x1, x2 in ((152, 179), (272, 285), (378, 391), (500, 527)):
        arrow(ax, x1, 378, x2, 378, color=AXIS, ms=8, lw=1.1)
    buf = BytesIO()
    fig.savefig(buf, dpi=150, format="png")
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def main():
    q, k, v, score, mix = numbers()
    w_live, w_dead, share = mix(0, 3)
    frames = []
    SX = 362

    def vectors(ax, rows, y0=84):
        for i, (name, vals, scale) in enumerate(rows):
            y = y0 + i * 40
            text(ax, 300, y + 13, name, size=11, color=INK2)
            strip(ax, SX, y, vals, scale)

    qkv_rows = [("q of c", q[0], 1), ("k, live", k[1], 1), ("k, dead", k[0], 1), ("v, live", v[1], 3.2),
                ("v, dead", v[0], 3.2)]

    frames.append((frame("Query, keys and values", {"center": "q", "live": "k, v", "dead": "k, v"},
                         lambda ax: vectors(ax, qkv_rows), 0), 3600))

    def f2(ax):
        vectors(ax, qkv_rows[:3])
        text(ax, 300, 228, f"live:  q · k / √8 = {score[0, 1]:.2f}".replace("-", "−"), size=12.5, color=INK)
        text(ax, 300, 256, f"dead:  q · k / √8 = {score[0, 0]:.2f}".replace("-", "−"), size=12.5, color=INK)
    frames.append((frame("Scores", {"center": "c", "live": f"{score[0, 1]:.2f}".replace("-", "−"),
                                    "dead": f"{score[0, 0]:.2f}".replace("-", "−")}, f2, 1), 3000))

    def f3(ax):
        base = 300
        for i, (name, w, n) in enumerate((("live", w_live, 3), ("dead", w_dead, 5))):
            y = 96 + i * 56
            text(ax, base, y + 12, f"{n} {name}", size=11, color=INK2)
            ax.add_patch(Rectangle((base + 70, y), w * 1200, 24, fc=PURPLE, alpha=.7, ec="none"))
            text(ax, base + 70 + .165 * 1200, y + 12, f"{w:.3f}", size=11.5, color=INK)
        ax.plot([base + 70 + .125 * 1200] * 2, [86, 220], color=MUTED, lw=1, ls=(0, (3, 3)))
        text(ax, base + 70 + .125 * 1200, 234, "even: 0.125", size=10, ha="center", color=MUTED)
        text(ax, base, 272, f"3 × {w_live:.3f} + 5 × {w_dead:.3f} = 1", size=12.5, color=INK)
    frames.append((frame("Softmax weights", {"center": "c", "live": f"{w_live:.3f}", "dead": f"{w_dead:.3f}"}, f3, 2),
                   3000))

    def f4(ax):
        out = 3 * w_live * v[1] + 5 * w_dead * v[0]
        vectors(ax, [("v, live", v[1], 3.2), ("v, dead", v[0], 3.2), ("output", out, 3.2)])
        text(ax, 300, 228, f"{share:.0%} v_live + {1 - share:.0%} v_dead", size=12.5, color=INK)
    frames.append((frame("Weighted sum of values", {"center": "c", "live": f"× {w_live:.3f}",
                                                     "dead": f"× {w_dead:.3f}"}, f4, 3), 3600))

    def f5(ax):
        base, scale = 266, 160
        for n in range(9):
            sh = mix(0, n)[2]
            x, hot = 300 + n * 37, n == 3
            ax.add_patch(Rectangle((x, base - sh * scale), 28, sh * scale, fc=PURPLE, alpha=.85 if hot else .4,
                                   ec="none"))
            text(ax, x + 14, base - sh * scale - 12, f"{sh:.0%}", size=9.5, ha="center",
                 weight="bold" if hot else "normal", color=INK if hot else INK2)
            text(ax, x + 14, base + 14, str(n), size=10.5, ha="center", weight="bold" if hot else "normal",
                 color=INK if hot else INK2)
        ax.plot([296, 632], [base, base], color=AXIS, lw=1)
        text(ax, 300, 300, "live neighbors around c", size=10.5, color=INK2)
    frames.append((frame("Share of v_live in the output", {"center": "c"}, f5, 3), 4000))

    images, durations = zip(*frames)
    montage = Image.new("RGB", (images[0].width, images[0].height * len(images)))
    for i, im in enumerate(images):
        montage.paste(im, (0, i * im.height))
    palette = montage.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path = OUT / "58_life_attention_math.gif"
    paletted[0].save(path, save_all=True, append_images=paletted[1:], duration=list(durations), loop=0,
                     optimize=True)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(images):
            im.save(folder / f"attn-{i:02d}.png")
    print("wrote", path, len(images), "frames")


if __name__ == "__main__":
    main()
