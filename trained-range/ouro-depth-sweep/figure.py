"""Render the answer grid and preset last-prompt-token trajectories from Kaggle raw rows."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit import GRID, IDS, LABELS, REFERENCE, SEEDS, load, project
from prompts import PROMPTS, TRACE_DEPTH


PAPER, INK, MUTED = "#fcfbf7", "#1b3037", "#50646a"
COLORS = {"correct": "#24786c", "wrong": "#d6dadd", "repetitive": "#e7ac4f", "broken": "#a6455d"}
LABEL_TEXT = {"correct": "Correct", "wrong": "Other word / number", "repetitive": "Repetitive", "broken": "Broken / empty"}
TITLES = {"ouro": "Ouro-1.4B", "huginn": "Huginn-0125", "qwen": "Qwen2.5-1.5B"}
SEED = SEEDS[0]
SHORT = (
    "France · capital", "Japan · capital", "Italy · capital", "Gold · symbol", "Oxygen · symbol",
    "Largest planet", "Planet nearest the Sun", "First month of the year", "Day after Tuesday",
    "Opposite of north", "7 + 5", "9 + 8", "12 + 7", "16 − 9", "20 − 6", "13 − 5",
    "6 × 7", "8 × 3", "18 ÷ 3", "20 ÷ 4",
)


def font(size, bold=False):
    names = ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else ["Arial.ttf", "DejaVuSans.ttf"]
    for directory in [Path("/System/Library/Fonts/Supplemental"), Path("/usr/share/fonts/truetype/dejavu")]:
        for name in names:
            path = directory / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def draw_text(draw, xy, text, size, *, bold=False, color=INK, anchor=None):
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def grid_figure(data, destination):
    # All checkpoints use the same ordering of prompt rows; the native or
    # reference column has an outline so early and extended depths remain visible.
    canvas = Image.new("RGB", (1890, 1300), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw_text(draw, (50, 35), "Ouro falls from 19 correct answers at four loops to one at 32", 54, bold=True)
    draw_text(draw, (52, 110), "Twenty short prompts at seed 17. Colors show the frozen scoring rule for the generated answer.", 29)
    x = 52
    for key in LABELS:
        draw.rounded_rectangle((x, 174, x+27, 201), radius=4, fill=COLORS[key])
        text = LABEL_TEXT[key]
        draw_text(draw, (x+40, 171), text, 25)
        x += 80 + draw.textlength(text, font=font(25))
    draw.rounded_rectangle((x, 172, x+28, 203), radius=2, outline=INK, width=3)
    draw_text(draw, (x+40, 171), "Reference depth", 25)
    panel_specs = [("ouro", "plain", "Looped · loops"), ("huginn", "plain", "Looped · loops"),
                   ("qwen", "plain", "Regular · plain"), ("qwen", "damped", "Regular · damped")]
    card_x, cell_w, gap = 345, 60, 32
    cell_h, y0 = 38, 354
    for model, arm, desc in panel_specs:
        grid = GRID[model]
        draw_text(draw, (card_x, 238), TITLES[model], 30, bold=True)
        draw_text(draw, (card_x, 279), desc, 22, color=MUTED)
        for j, depth in enumerate(grid):
            left = card_x + cell_w*j
            draw_text(draw, (left+(cell_w-3)/2, 321), str(depth), 22, bold=depth == REFERENCE[model], anchor="mt")
            for i, pid in enumerate(IDS):
                y = y0 + cell_h*i + (12 if i >= 10 else 0)
                label = data[model]["generation"][arm, SEED, pid, depth]["label"]
                draw.rounded_rectangle((left, y, left+cell_w-5, y+cell_h-5), radius=3, fill=COLORS[label])
            correct = sum(data[model]["generation"][arm, SEED, pid, depth]["label"] == "correct" for pid in IDS)
            draw_text(draw, (left+(cell_w-3)/2, 1144), str(correct), 24, bold=True, anchor="mt")
            if depth == REFERENCE[model]:
                for first, last, dy in [(0, 10, 0), (10, 20, 12)]:
                    draw.rounded_rectangle((left-2, y0+first*cell_h-2+dy,
                                            left+cell_w-3, y0+last*cell_h-3+dy), radius=5, outline=INK, width=3)
        card_x += cell_w*len(grid) + gap
    for i, label in enumerate(SHORT):
        y = y0 + cell_h*i + (12 if i >= 10 else 0)
        draw_text(draw, (52, y+5), label, 24)
    draw_text(draw, (52, 1139), "Correct out of 20", 24, bold=True)
    draw_text(draw, (52, 1200), "Outlines mark Ouro’s 4 training loops, Huginn’s reference of 32 loops, and Qwen’s native single pass.", 25)
    draw_text(draw, (52, 1240), "Qwen counts passes through the middle 14 layers. Damping scales the update in extra passes by ½.", 25, color=MUTED)
    canvas.save(destination)


def orbit_figure(data, destination):
    canvas = Image.new("RGB", (1610, 840), PAPER)
    draw = ImageDraw.Draw(canvas)
    pid = IDS[0]
    draw_text(draw, (50, 36), "The prompt’s final token at successive depths", 47, bold=True)
    draw_text(draw, (52, 105), f"“{PROMPTS[pid]['text']}”   ·   Seed {SEED}   ·   First two principal components", 27)
    for j, model in enumerate(("ouro", "huginn", "qwen")):
        left = 52 + j*510
        dataset = data[model]
        kind = "layer" if model == "qwen" else "trace"
        stop = 28 if model == "qwen" else TRACE_DEPTH[model]
        rows = [dataset[kind]["plain", SEED, pid, depth] for depth in range(1, stop+1)]
        points, fraction = project(dataset["states"][[r["state_index"] for r in rows]])
        max_span = np.ptp(points, axis=0).max()
        scale = 362 / max(max_span, 1e-9)
        points -= (points.max(axis=0) + points.min(axis=0)) / 2
        xy = [(left+230+px*scale, 461-py*scale) for px, py in points]
        draw_text(draw, (left, 191), TITLES[model], 32, bold=True)
        draw_text(draw, (left, 235), f"{stop} {'native layers' if kind == 'layer' else 'loops'}", 24, color=MUTED)
        draw.rounded_rectangle((left, 274, left+460, 648), radius=8, outline="#d5dbd8", width=2)
        draw.line(xy, fill="#859f9b", width=2)
        for x, y in xy:
            draw.ellipse((x-2, y-2, x+2, y+2), fill="#748e8e")
        x, y = xy[0]
        draw.ellipse((x-7, y-7, x+7, y+7), fill=PAPER, outline=INK, width=3)
        x, y = xy[-1]
        draw.rectangle((x-5, y-5, x+5, y+5), fill=INK)
        if kind == "trace":
            ref = REFERENCE[model]
            flip = next((i for i in range(ref, stop) if rows[i]["top_id"] != rows[i-1]["top_id"]), None)
            if flip is not None:
                x, y = xy[flip]
                draw.ellipse((x-9,y-9,x+9,y+9), outline="#c05840", width=3)
            flip_label = "No post-reference token flip" if flip is None else f"First post-reference token flip at loop {flip+1}"
            draw_text(draw, (left, 704), flip_label, 20, color="#94422f")
        draw_text(draw, (left, 666), f"{fraction:.0%} of state variance in this view", 22)
    draw_text(draw, (52, 766), "Open circle = first state. Square = last state. Each model uses its own axes and scale.", 25, color=MUTED)
    canvas.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = load(args.archive)
    args.directory.mkdir(parents=True, exist_ok=True)
    grid_figure(data, args.directory / "answer-depth-grid.png")
    orbit_figure(data, args.directory / "state-trajectories.png")
