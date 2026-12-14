"""Render held-out board zero and exact path accuracy from the downloaded Kaggle run."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import make_maze


INK = "#192E31"
SECONDARY = "#41585B"
PAPER = "#FAF9F4"
WALL = "#263F42"
FLOOR = "#EFEEE6"
PATH = "#64BDAC"
MISSED = "#F2CA77"
EXTRA = "#CC79A7"
RULE = "#CFD6CF"


def read(path):
    return json.loads(path.read_text())


def font(size, bold=False, serif=False):
    family = "Georgia" if serif else "Arial"
    suffix = " Bold" if bold else ""
    mac = Path("/System/Library/Fonts/Supplemental") / f"{family}{suffix}.ttf"
    dejavu = "DejaVuSerif" if serif else "DejaVuSans"
    linux = f"{dejavu}{'-Bold' if bold else ''}.ttf"
    for source in [mac, linux]:
        try:
            return ImageFont.truetype(str(source), size)
        except OSError:
            continue
    raise RuntimeError("Install DejaVu fonts to render the publication figure.")


def evidence(root):
    seeds = read(root / "run.json")["seeds"]
    if len(set(seeds)) != 3 or len(seeds) != 3:
        raise ValueError("The figure requires three paired training seeds.")
    reference = make_maze(17, "test", 0)
    predictions = {}
    scores = {}
    for seed in seeds:
        for kind in ("tied", "untied"):
            directory = root / "test" / f"{seed}-{kind}"
            rows = read(directory / "rows.json")
            for size in (9, 17):
                depths = [8, 2 * (size - 1)] if kind == "tied" else [8]
                for blocks in depths:
                    group = [r for r in rows if (r["size"], r["arm"], r["blocks"]) == (size, kind, blocks)]
                    if len(group) != 128 or {r["index"] for r in group} != set(range(128)):
                        raise ValueError(f"Incomplete held-out comparison for {seed}/{size}/{kind}/{blocks}.")
                    if any(r["exact"] not in (0, 1) for r in group):
                        raise ValueError("Invalid exact solve flag.")
                    scores.setdefault((size, kind, blocks), []).append(sum(r["exact"] for r in group))
            if seed != seeds[0]:
                continue
            for e in read(directory / "example-zero.json"):
                if e["size"] != 17 or e["arm"] != kind:
                    continue
                if not (np.array_equal(e["grid"], reference.grid) and np.array_equal(e["path"], reference.path)):
                    raise ValueError("Stored example does not match the prespecified board.")
                mask = np.asarray(e["predicted"], dtype=bool)
                row = next(r for r in rows if (r["size"], r["arm"], r["blocks"], r["index"]) ==
                           (17, kind, e["blocks"], 0))
                if (mask.shape != reference.path.shape or (mask & ~reference.path).sum() != row["extra"]
                        or (reference.path & ~mask).sum() != row["missed"]):
                    raise ValueError("Stored mask differs from the per-maze scores.")
                predictions[kind, e["blocks"]] = mask
    return seeds[0], reference, predictions, scores


def render(root, output):
    seed, maze, predictions, scores = evidence(root)
    img = Image.new("RGB", (1632, 1068), PAPER)
    d = ImageDraw.Draw(img)
    face = {k: font(*v) for k, v in {"title": (66, False, True), "section": (38, True),
            "label": (31, True), "body": (28,), "note": (25,), "cell": (16, True)}.items()}
    def text(x, y, content, style="body", fill=INK, anchor="lt"):
        d.text((x,y), content, font=face[style], fill=fill, anchor=anchor)
    left = 62
    text(left, 46, "Shortest paths on larger mazes", "title")
    text(left, 136, "Both Transformers trained on 9×9 mazes with eight block applications.", fill=SECONDARY)
    d.line((left, 193, 1570, 193), fill=RULE, width=2)

    panels = [
        ("Shortest path", "17×17 reference", maze.path),
        ("Looped · 4 loops", "8 block applications", predictions["tied", 8]),
        ("Looped · 16 loops", "32 block applications", predictions["tied", 32]),
        ("Regular · 8 layers", "8 block applications", predictions["untied", 8]),
    ]
    for j, (title, subtitle, mask) in enumerate(panels):
        x = left + j * 382
        text(x, 222, title, "label")
        text(x, 265, subtitle, "note", SECONDARY)
        y, cell = 315, 20
        for r, c in np.ndindex(maze.grid.shape):
            tile, gold, selected = maze.grid[r, c], maze.path[r, c], mask[r, c]
            color = PATH if selected and gold else EXTRA if selected else MISSED if gold else FLOOR if tile else WALL
            px, py = x + c*cell, y + r*cell
            d.rectangle((px, py, px+cell-1, py+cell-1), fill=color)
            if tile in (2, 3):
                text(px+cell//2, py+cell//2, "S" if tile == 2 else "E", "cell", INK, "mm")
    legend = [(PATH, "Correct path"), (MISSED, "Missed path"), (EXTRA, "Extra prediction")]
    x = left
    for color, label in legend:
        d.rectangle((x, 684, x+23, 707), fill=color)
        text(x+36, 683, label, "note")
        x += 36 + int(d.textlength(label, font=face["note"])) + 45
    text(x, 683, "S  Start     E  Exit", "note", SECONDARY)
    d.line((left, 737, 1570, 737), fill=RULE, width=2)
    text(left, 762, "Mazes solved exactly", "section")
    text(490, 772, "Every cell must match the shortest-path mask.", "note", SECONDARY)
    for x, size in [(left, 9), (844, 17)]:
        text(x, 830, f"{size}×{size}", "label")
        keys = [("Looped · 4 loops", "tied", 8),
                (f"Looped · {size-1} loops", "tied", 2*(size-1)),
                ("Regular · 8 layers", "untied", 8)]
        bar_x, bar_width = x + 240, 330
        for j, (label, kind, blocks) in enumerate(keys):
            y = 886 + 41*j
            rate = sum(scores[size,kind,blocks]) / (128 * 3)
            text(x, y, label, "note")
            d.rectangle((bar_x, y+4, bar_x+bar_width-1, y+17), fill=RULE)
            width = round(bar_width * rate)
            if width > 0:
                d.rectangle((bar_x, y+4, bar_x+width-1, y+17), fill=WALL)
            text(x + 690, y-1, f"{rate:.1%}", "body", anchor="rt")
    text(left, 1023, f"128 held-out boards per size, averaged over 3 training seeds. Panels show board 0, seed {seed}.",
         "note", SECONDARY)
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output, format="PNG", optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Unpacked maze-results.zip")
    p.add_argument("output", type=Path, help="Output PNG")
    args = p.parse_args()
    render(args.root, args.output)
