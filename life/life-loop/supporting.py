"""Render the Life alignment and recipe panels from the audited summary."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


PAPER = "#FBFAF6"
INK = "#192D30"
GRAY = "#4C6262"
GRID = "#CED8D4"
MATCH = "#B34B23"
PALETTE = ["#305B83", "#A7441B", "#086D64", "#7D568C"]
SEEDS = (17, 29, 43, 71)
ARMS = (
    ("tied_fixed", "Looped · fixed four", "Loss at loop 4"),
    ("tied_final", "Looped · random depth", "Final loss"),
    ("tied_every", "Looped · random depth", "Loss at every loop"),
    ("tied_gate", "Gated · random depth", "Loss at every loop"),
    ("regular_final", "Regular · eight layers", "Final loss"),
    ("regular_every", "Regular · eight layers", "Loss at every layer"),
)


@lru_cache(maxsize=None)
def face(size, style="regular"):
    family = "Georgia" if style == "display" else "Arial"
    suffix = " Bold" if style == "bold" else ""
    names = [f"/System/Library/Fonts/Supplemental/{family}{suffix}.ttf",
             ("DejaVuSerif" if style == "display" else "DejaVuSans")
             + ("-Bold" if style == "bold" else "") + ".ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install DejaVu or Arial/Georgia fonts to render the figures")


def label(draw, x, y, text, size=24, color=INK, style="regular", anchor="lt"):
    draw.text((x, y), text, font=face(size, style), fill=color, anchor=anchor)


def color_at(value):
    stops = ["#F1F4EF", "#B7D6C3", "#68AFA4", "#257C78", "#124B55"]
    v = max(0., min(1., value)) * (len(stops) - 1)
    i = min(int(v), len(stops) - 2)
    a, b = ImageColor.getrgb(stops[i]), ImageColor.getrgb(stops[i + 1])
    return tuple(round(lo + (hi - lo) * (v - i)) for lo, hi in zip(a, b))


def render_alignment(matrices, path):
    im = Image.new("RGB", (960, 1274), PAPER)
    draw = ImageDraw.Draw(im)
    label(draw, 39, 31, "Life generations at each exit", 48, style="display")
    label(draw, 41, 99, "Every run asks for generation 8. Each row reads one loop or layer.", 25, GRAY)
    label(draw, 41, 145, "Live-cell F1", 22, style="bold")
    for i in range(218):
        draw.line((182 + i, 147, 182 + i, 167), fill=color_at(i / 217))
    label(draw, 182, 174, "0", 18)
    label(draw, 400, 174, "1", 18, anchor="rt")
    draw.rectangle((464, 146, 489, 169), outline=MATCH, width=3)
    label(draw, 502, 145, "Generation equals exit number", 22)
    for row, (reader, reader_name) in enumerate([
            ("native", "Native output head"),
            ("probe", "Linear reader fitted at exit 1")]):
        top = 224 + row * 497
        draw.line((40, top - 14, 918, top - 14), fill=GRID, width=2)
        label(draw, 40, top + 3, reader_name, 31, style="bold")
        for col, (arm, name, unit) in enumerate([
                ("tied_final", "Looped Transformer", "Loop"),
                ("regular_final", "Regular Transformer", "Layer")]):
            x, y, cell = 104 + col * 460, top + 120, 37
            label(draw, x, top + 59, name, 27)
            label(draw, x - 12, y - 17, unit, 19, GRAY, anchor="rb")
            matrix = np.asarray(matrices[arm, reader])
            if matrix.shape != (8, 8) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid alignment matrix for {arm}, {reader}")
            for d in range(8):
                label(draw, x - 13, y + (d + .5)*cell, str(d+1), 19, GRAY, anchor="rm")
                for g in range(8):
                    left, upper = x + g*cell, y + d*cell
                    draw.rectangle((left, upper, left+cell-2, upper+cell-2),
                                   fill=color_at(matrix[d, g]))
                    if d == g:
                        draw.rectangle((left, upper, left+cell-2, upper+cell-2),
                                       outline=MATCH, width=3)
            for g in range(8):
                label(draw, x + (g + .5)*cell, y + 8*cell + 5, str(g+1), 19, GRAY, anchor="mt")
            label(draw, x + 4*cell, y + 8*cell + 31, "True generation", 20, anchor="mt")
    draw.line((40, 1205, 918, 1205), fill=GRID, width=2)
    label(draw, 40, 1228, "64 held-out boards per seed. Four seeds. Final-only training at random depths.", 22, GRAY)
    im.save(path, optimize=True)


def render_recipes(by_fit, path):
    im = Image.new("RGB", (960, 1488), PAPER)
    draw = ImageDraw.Draw(im)
    label(draw, 40, 33, "Live-cell F1 across depth", 48, style="display")
    label(draw, 40, 108, "Live-cell F1 against the generation at the same loop or layer.", 25, GRAY)
    label(draw, 41, 164, "Training seed", 23, style="bold")
    for i, (seed, color) in enumerate(zip(SEEDS, PALETTE)):
        x = 225 + i * 116
        draw.line((x, 175, x + 28, 175), fill=color, width=4)
        label(draw, x + 37, 164, str(seed), 22)
    label(draw, 40, 219, "Glider lengths count consecutive correct frames from the start, in seed order.", 23, GRAY)
    for i, (arm, name, objective) in enumerate(ARMS):
        col, row = i % 2, i // 2
        left, top = 40 + 465 * col, 300 + 368 * row
        draw.line((left, top - 19, left + 416, top - 19), fill=GRID, width=2)
        label(draw, left, top, name, 28, style="bold")
        label(draw, left, top + 40, objective, 24, GRAY)
        x1, x2 = left + 48, left + 394
        y1, y2 = top + 95, top + 239
        steps = 8 if arm.startswith("regular") else 32

        def x(depth):
            return x1 + (x2 - x1) * math.log2(depth) / math.log2(steps)

        def y(score):
            return y2 - score * (y2 - y1)

        for tick in (0., .5, 1.):
            draw.line((x1, y(tick), x2, y(tick)), fill=GRID, width=2)
            label(draw, x1-10, y(tick), f"{tick:g}", 19, GRAY, anchor="rm")
        # Grey indicates extra loops past the maximum seen in training.
        trained = 4 if arm == "tied_fixed" else 8
        if trained < steps:
            draw.rectangle((x(trained), y1, x2, y2), fill="#E8EDEA")
            for tick in (0., .5, 1.):
                draw.line((x(trained), y(tick), x2, y(tick)), fill=GRID, width=2)
        for seed, color in zip(SEEDS, PALETTE):
            values = np.asarray(by_fit[arm, seed]["f1"], dtype=float)
            if values.shape != (steps,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid F1 trajectory for {arm}/{seed}")
            draw.line([(x(j), y(v)) for j, v in enumerate(values, 1)], fill=color, width=3)
        for step in (1, 2, 4, 8, 16, 32):
            if step <= steps:
                label(draw, x(step), y2 + 6, str(step), 18, GRAY, anchor="mt")
        vals = [by_fit[arm, s] for s in SEEDS]
        prefix = " / ".join(str(v["glider"]) for v in vals)
        label(draw, left, top + 277, f"Glider lengths   {prefix}", 21)
        n_rules = sum(v["rule_correct"] == 512 for v in vals)
        label(draw, left, top + 309, f"All 512 updates right at exit 1   {n_rules}/4 seeds", 20, GRAY)
    draw.line((40, 1385, 918, 1385), fill=GRID, width=2)
    label(draw, 40, 1409, "Shading begins at the maximum training depth. The x-axis marks block calls.", 22, GRAY)
    label(draw, 40, 1444, "The glider test continues for up to 256 loops or 8 regular layers.", 22, GRAY)
    im.save(path, optimize=True)


def render(summary, dest):
    fits = summary["fits"]
    matrices = {}
    for arm in ("tied_final", "regular_final"):
        for reader in ("native", "probe"):
            matrices[arm, reader] = np.mean([
                fits[f"{s}-{arm}"]["generation_alignment"][reader]["f1"] for s in SEEDS
            ], axis=0)
    by_fit = {}
    for arm, _, _ in ARMS:
        for seed in SEEDS:
            job = fits[f"{seed}-{arm}"]
            by_fit[arm, seed] = dict(
                f1=[v["f1"] for v in job["soup_curves"]["native"]],
                glider=job["patterns"]["native"]["glider"]["prefix"],
                rule_correct=job["rule"]["native"]["correct"])
    dest.mkdir(parents=True, exist_ok=True)
    render_alignment(matrices, dest / "generation-alignment.png")
    render_recipes(by_fit, dest / "training-recipes.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_text()), args.output_dir)
