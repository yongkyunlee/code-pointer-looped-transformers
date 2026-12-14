"""Animate the preregistered glider and the two final-loss models' native readouts."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from audit import boards, truth
from supporting import face, INK, GRAY, PAPER

LIVE = "#086D64"
SPURIOUS = "#B74320"
MISSING = "#904422"
CELL = 17
LEFT = (32, 341, 650)
TOP = 200
END = 256


def label(draw, x, y, content, size, style="regular", fill=INK):
    draw.text((x, y), content, font=face(size, style), fill=fill, anchor="lt")


def lattice(draw, left, actual, predicted):
    for row, col in np.ndindex(actual.shape):
        x = left + col * CELL
        y = TOP + row * CELL
        box = (x, y, x + CELL - 1, y + CELL - 1)
        live, called = actual[row, col], predicted[row, col]
        draw.rectangle(box, fill=("#D9E7DD" if live and not called else "#F0F2EB"), outline="#DFE4DB")
        if called:
            draw.rectangle((x+1, y+1, x+CELL-2, y+CELL-2), fill=LIVE if live else SPURIOUS)
        elif live:
            draw.rectangle((x+2, y+2, x+CELL-3, y+CELL-3), outline=MISSING, width=2)


def compare_line(actual, predicted):
    extra = int((predicted & ~actual).sum())
    missed = int((~predicted & actual).sum())
    return "Exact board" if not (extra or missed) else f"{missed} missed  ·  {extra} extra"


def frame(boards_true, tied, regular, generation, seed_counts):
    im = Image.new("RGB", (958, 632), PAPER)
    draw = ImageDraw.Draw(im)
    label(draw, 32, 23, "A glider inside two Transformers", 46, "display")
    label(draw, 34, 82, "Trained on generations 1–8 with final loss. Regular model asked for generation 8. Seed 17.", 20, fill=GRAY)
    for left, name in zip(LEFT, ("Game of Life", "Looped Transformer", "Regular Transformer")):
        label(draw, left, 129, name, 26, "bold")
    subheads = (f"Generation {generation}",
                f"Loop {generation}" if generation else "Input board",
                f"Layer {generation} of 8" if 0 < generation <= 8 else
                ("Input board" if generation == 0 else "Stack ends at layer 8"))
    for left, sub in zip(LEFT, subheads):
        label(draw, left, 167, sub, 21, fill=GRAY)
    target = boards_true[generation]
    model_boards = (target, tied[generation], regular[generation] if generation <= 8 else None)
    for j, (left, pred) in enumerate(zip(LEFT, model_boards)):
        if pred is None:
            draw.rectangle((left, TOP, left+16*CELL-1, TOP+16*CELL-1), fill="#EDF0E9")
            label(draw, left+20, TOP+112, "All 8 layers have run.", 22)
            label(draw, left+20, TOP+146, "No further layer to read.", 19, fill=GRAY)
            continue
        lattice(draw, left, target, pred)
        status = "5 live cells" if j == 0 else ("Input board" if not generation else compare_line(target, pred))
        label(draw, left, 485, status, 21, "bold", GRAY if j==0 else INK)
        if j and generation:
            exact = seed_counts[j - 1][generation]
            label(draw, left, 519, f"Exact in {exact} of 4 seeds", 20, fill=GRAY)
    draw.line((32, 558, 922, 558), fill="#C8D3CA", width=2)
    for x, name, color, outline in [(34, "Correct live cell", LIVE, False),
                                    (267, "Missed live cell", MISSING, True),
                                    (497, "Extra live cell", SPURIOUS, False)]:
        draw.rectangle((x, 580, x+17, 597), fill=None if outline else color, outline=color, width=2)
        label(draw, x+26, 577, name, 20)
    label(draw, 733, 577, "16 × 16 periodic grid", 19, fill=GRAY)
    return im


def make(archive, output):
    with ZipFile(archive) as raw:
        series, seed_counts = [], []
        start = None
        for arm, depth in (("tied_final", END), ("regular_final", 8)):
            correct = np.zeros(depth + 1, dtype=int)
            for seed in (17, 29, 43, 71):
                with np.load(BytesIO(raw.read(f"jobs/{seed}-{arm}/eval.npz")), allow_pickle=False) as data:
                    initial = data["pattern_input"][0]
                    if start is None:
                        start = initial.copy()
                        true = truth(start[None], END)[:, 0].astype(bool)
                    elif not np.array_equal(initial, start):
                        raise ValueError("Models saw different gliders")
                    masks = boards(data, "pattern_native", depth, 3)[:, 0]
                    predicted = np.concatenate((initial[None].astype(bool), masks))
                    correct += (predicted == true[:depth + 1]).all(axis=(1, 2))
                    if seed == 17:
                        series.append(predicted)
            seed_counts.append(correct)
    # Single-generation frames through 32, then labeled samples, including late wraparound.
    indices = [*range(33), 45, 63, 80, 103, 127, 159, 191, 224, 255, END]
    images = [frame(true, *series, n, seed_counts) for n in indices]
    durations = [1300 if t == 0 else 1700 if t in (8,9,END) else 620 if t < 9 else 300 for t in indices]
    images[0].save(output, save_all=True, append_images=images[1:], duration=durations, loop=0,
                   disposal=2, optimize=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    make(args.archive, args.output)

