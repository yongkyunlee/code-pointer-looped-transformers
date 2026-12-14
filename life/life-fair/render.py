"""Render the Life comparison from the raw Kaggle predictions and audit summary."""
import argparse
import csv
from functools import lru_cache
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43, 71)
DISPLAY_SEED = 17
DISPLAY_BOARDS = ("glider", "blinker", "random_00")
ARMS = ("regular_every", "tied_every", "tied_gate")
NAMES = ("Regular", "Looped", "Looped, gated")
END = 32
TRAIN_END = 8

PAPER = "#FBFAF6"
INK = "#19302F"
SUB = "#445958"
LINE = "#BCC9C2"
DEAD = "#E8ECE6"
GRID = "#D6DED6"
LIVE = "#176C65"
ERROR = "#A43918"
PALE_ERROR = "#F4D5C7"
SEED_COLORS = ("#006B68", "#A54416", "#784798", "#2859A1")


@lru_cache(maxsize=None)
def face(size, style):
    family = "Georgia" if style == "title" else "Arial"
    name = family + (" Bold" if style == "bold" else "")
    fallback = "DejaVuSerif" if style == "title" else "DejaVuSans"
    for path in (f"/System/Library/Fonts/Supplemental/{name}.ttf",
                 fallback + ("-Bold" if style == "bold" else "") + ".ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise RuntimeError("Install DejaVu Sans and DejaVu Serif to render the figures.")


def text(draw, x, y, value, size=21, ink=INK, style="regular", anchor="lt"):
    draw.text((x, y), value, font=face(size, style), fill=ink, anchor=anchor)


def decode(value):
    packed = np.frombuffer(bytes.fromhex(value), dtype=np.uint8)
    return np.unpackbits(packed, bitorder="big").reshape(16, 16).astype(bool)


def targets(initial):
    current = initial
    frames = []
    for _ in range(END):
        neighbors = sum(np.roll(current, (r, c), axis=(0, 1)).astype(np.uint8)
                        for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0))
        current = (neighbors == 3) | (current & (neighbors == 2))
        frames.append(current)
    return np.stack(frames)


def load_display(archive, summary):
    truth, model = {}, {}
    with ZipFile(archive) as z:
        with z.open("boards.csv") as f:
            for row in csv.DictReader(TextIOWrapper(f, encoding="utf-8")):
                board = row["board_id"]
                if board in DISPLAY_BOARDS:
                    truth[board] = targets(decode(row["input_hex"]))
        with z.open("predictions.csv") as f:
            for row in csv.DictReader(TextIOWrapper(f, encoding="utf-8")):
                board = row["board_id"]
                if board not in DISPLAY_BOARDS:
                    continue
                key = (board, row["arm"], int(row["seed"]), int(row["generation"]))
                if key in model:
                    raise ValueError(f"Duplicate prediction {key}")
                model[key] = decode(row["prediction_hex"])

    exact = {}
    for board in DISPLAY_BOARDS:
        for arm in ARMS:
            for seed in SEEDS:
                trajectory = np.stack([model[board, arm, seed, g] for g in range(1, END + 1)])
                exact[board, arm, seed] = (truth[board] == trajectory).all(axis=(1, 2))
            counts = np.sum([exact[board, arm, seed] for seed in SEEDS], axis=0)
            if counts.tolist() != summary["display"][board][arm]["exact_seeds"]:
                raise ValueError(f"Frame counts disagree with audit for {board}, {arm}")
    return truth, model, exact


def cell(draw, x, y, step, target, predicted):
    inside = (x + 1, y + 1, x + step - 1, y + step - 1)
    if target and predicted:
        draw.rectangle(inside, fill=LIVE)
    elif target:
        draw.rectangle(inside, fill=PALE_ERROR, outline=ERROR, width=2)
    elif predicted:
        draw.rectangle(inside, fill=PALE_ERROR)
        d = step - 2
        draw.line((x + 2, y + 2, x + d, y + d), fill=ERROR, width=2)
        draw.line((x + d, y + 2, x + 2, y + d), fill=ERROR, width=2)


def board_panel(draw, x, y, target, predicted, step=11):
    size = 16 * step
    draw.rectangle((x, y, x + size, y + size), fill=DEAD, outline=GRID)
    for i in range(1, 16):
        draw.line((x + i * step, y, x + i * step, y + size), fill=GRID)
        draw.line((x, y + i * step, x + size, y + i * step), fill=GRID)
    for r, c in zip(*np.nonzero(target | predicted)):
        cell(draw, x + int(c) * step, y + int(r) * step, step, target[r, c], predicted[r, c])


def film_frame(generation, truth, model, counts):
    im = Image.new("RGB", (980, 1010), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 28, 22, "Game of Life inside three Transformers", 43, style="title")
    text(d, 29, 81, "Training scored each loop or layer on a target board, up to generation 8.", 23, SUB)
    d.line((28, 125, 952, 125), fill=LINE, width=2)
    text(d, 28, 143, f"Generation {generation} of {END}", 29, style="bold")
    past = generation > TRAIN_END
    phase = "Beyond training depth" if past else "Within training depth"
    text(d, 952, 148, phase, 24, ERROR if past else LIVE, "bold", "rt")
    starts = (148, 353, 558, 763)
    for left, heading, action in zip(starts, ("Life rule", *NAMES), (
            "Correct board", "Repeat layer 8" if past else f"Layer {generation} of 8",
            f"Loop {generation}", f"Loop {generation}")):
        text(d, left, 197, heading, 26, style="bold")
        text(d, left, 231, action, 20, ERROR if past and heading == "Regular" else SUB)
    for i, (board, name) in enumerate(zip(DISPLAY_BOARDS, ("Glider", "Blinker", "Random"))):
        y = 271 + i * 205
        target = truth[board][generation - 1]
        text(d, 28, y + 14, name, 24, style="bold")
        if i == 2:
            text(d, 28, y + 47, "Board 1", 19, SUB)
        board_panel(d, starts[0], y, target, target)
        for left, arm in zip(starts[1:], ARMS):
            predicted = model[board, arm, DISPLAY_SEED, generation]
            board_panel(d, left, y, target, predicted)
            n = counts[board][arm]["exact_seeds"][generation - 1]
            text(d, left + 88, y + 180, f"Right in {n} of 4 runs", 19, anchor="mt")
    d.line((28, 893, 952, 893), fill=LINE, width=2)
    for x, name, target, pred in (
            (28, "Correct live", True, True), (217, "Missed live", True, False),
            (405, "Extra live", False, True)):
        cell(d, x, 906, 17, target, pred)
        text(d, x + 27, 905, name, 19)
    text(d, 28, 944, "Each model was trained 4 separate times. A board is right only if every cell matches.", 19, SUB)
    text(d, 28, 970, "Boards drawn are from run 1. The gated loop learns how much of each loop's update to keep.", 19, SUB)
    return im


def animation(out, truth, model, counts):
    frames = [film_frame(g, truth, model, counts) for g in range(1, END + 1)]
    durations = [1750 if g in (1, TRAIN_END, TRAIN_END + 1, END) else
                 850 if g < TRAIN_END else 380 for g in range(1, END + 1)]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, disposal=1, optimize=True)
    with Image.open(out) as gif:
        if gif.n_frames != END:
            raise ValueError("GIF encoder dropped a generation")


def random_chart(out, curves):
    im = Image.new("RGB", (1100, 910), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 36, 25, "Whole-board accuracy on 64 random starts", 43, style="title")
    text(d, 37, 84, "Each line follows one training seed on the same 64 boards. Shading starts after generation 8.",
         22, SUB)
    text(d, 37, 136, "Training seed", 21, style="bold")
    for i, (seed, color) in enumerate(zip(SEEDS, SEED_COLORS)):
        x = 208 + 128 * i
        d.line((x, 146, x + 33, 146), fill=color, width=4)
        text(d, x + 42, 135, str(seed), 21)
    for i, (metric, heading) in enumerate((("exact", "Correct at this generation"),
                                           ("exact_through", "Correct at every generation so far"))):
        y = 199 + i * 317
        text(d, 36, y, heading, 29, style="bold")
        for j, (arm, name) in enumerate(zip(ARMS, NAMES)):
            x1 = 96 + j * 347
            x2, y1, y2 = x1 + 251, y + 91, y + 238
            text(d, x1, y + 49, name, 23, style="bold")
            def xx(g):
                return x1 + (g - 1) / (END - 1) * (x2 - x1)

            def yy(f):
                return y2 - f * (y2 - y1)

            d.rectangle((xx(8.5), y1, x2, y2), fill="#E8EEEA")
            for prob in (0, .5, 1):
                d.line((x1, yy(prob), x2, yy(prob)), fill=LINE, width=1)
                text(d, x1 - 8, yy(prob), f"{round(100 * prob)}%", 16, SUB, anchor="rm")
            for g in (1, 8, 16, 24, 32):
                d.line((xx(g), y2, xx(g), y2 + 4), fill=LINE)
                text(d, xx(g), y2 + 8, str(g), 17, SUB, anchor="mt")
            for seed, color in zip(SEEDS, SEED_COLORS):
                scores = curves[arm][metric]["by_seed"][str(seed)]
                if len(scores) != END or not all(0 <= v <= 1 for v in scores):
                    raise ValueError(f"Invalid random-board series {metric}/{arm}/{seed}")
                d.line([(xx(g), yy(v)) for g, v in enumerate(scores, 1)], fill=color, width=3)
    text(d, 550, 813, "Life generation", 21, SUB, anchor="mt")
    d.line((36, 853, 1064, 853), fill=LINE, width=2)
    text(d, 36, 871, "At generations 9–32, the regular model repeats layer 8. Looped models reuse their shared block.",
         21, SUB)
    im.save(out, optimize=True)


def pattern_chart(out, exact):
    im = Image.new("RGB", (1115, 718), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 24, "Glider and blinker correctness by generation", 43, style="title")
    text(d, 33, 84, "Each row follows one trained model. A single wrong cell makes the whole board wrong.", 22, SUB)
    for x, label, color in ((32, "Exact board", LIVE), (224, "Wrong board", PALE_ERROR)):
        d.rectangle((x, 136, x + 18, 152), fill=color)
        text(d, x + 27, 134, label, 20)
    d.line((474, 130, 474, 157), width=3, fill=INK)
    text(d, 489, 134, "End of training range", 20)
    stride = 13
    for i, (board, name) in enumerate((("glider", "Glider"), ("blinker", "Blinker"))):
        left = 166 + i * 484
        text(d, left, 194, name, 27, style="bold")
        for g in (1, 8, 16, 24, 32):
            x = left + (g - .5) * stride
            text(d, x, 233, str(g), 16, SUB, anchor="mt")
        for j, (arm, model_name) in enumerate(zip(ARMS, NAMES)):
            top = 260 + j * 128
            if i == 0:
                for line, word in enumerate(model_name.split()):
                    text(d, 32, top - 2 + 25 * line, word, 20, style="bold")
            for k, seed in enumerate(SEEDS):
                y = top + k * 24
                text(d, left - 10, y + 10, str(seed), 16, SUB, anchor="rm")
                for index, good in enumerate(exact[board, arm, seed]):
                    x = left + index * stride
                    d.rectangle((x, y, x + stride - 2, y + 18), fill=LIVE if good else PALE_ERROR)
            x = left + TRAIN_END * stride - 1
            d.line((x, top - 4, x, top + 3 * 24 + 22), fill=INK, width=3)
    text(d, 32, 655, "Numbers beside the rows identify training seeds. Columns mark generations 1 through 32.",
         20, SUB)
    text(d, 32, 685, "After generation 8, the regular model repeats its final layer and the looped models keep looping.",
         20, SUB)
    im.save(out, optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE / "life-fair-results.zip")
    p.add_argument("--summary", type=Path, default=HERE / "summary.json")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    s = json.loads(args.summary.read_text())
    if list(SEEDS) != s["seeds"] or s["generations"] != list(range(1, END + 1)):
        raise ValueError("Unexpected model seeds or generation range")
    truth, model, exact = load_display(args.archive, s)
    args.out.mkdir(exist_ok=True, parents=True)
    animation(args.out / "life-fair.gif", truth, model, s["display"])
    random_chart(args.out / "random-boards.png", s["curves"])
    pattern_chart(args.out / "pattern-trajectories.png", exact)


if __name__ == "__main__":
    main()
