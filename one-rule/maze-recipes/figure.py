"""Plot audited 17×17 board scores. Run audit.py first."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PAPER = "#FBFAF6"
INK = "#203333"
MUTED = "#465A58"
GRID = "#D7DEDA"
TINT = "#ECF0EA"
PALETTE = {"fixed4":"#283F50", "random_last":"#007E72", "random_all":"#B24A26",
           "random_trunc":"#775494"}
LABELS = {"fixed4":"Fixed 4, last exit", "random_last":"2–8, last exit",
          "random_all":"2–8, every exit", "random_trunc":"2–16, last 4 gradients"}


def font(size, bold=False, serif=False):
    family = "Georgia" if serif else "Arial"
    suffix = " Bold" if bold else ""
    mac = Path("/System/Library/Fonts/Supplemental") / f"{family}{suffix}.ttf"
    linux = ("DejaVuSerif" if serif else "DejaVuSans") + ("-Bold" if bold else "") + ".ttf"
    for file in (mac, linux):
        try:
            return ImageFont.truetype(str(file), size)
        except OSError:
            pass
    raise RuntimeError("Install Arial and Georgia or DejaVu fonts to render the figure")


def render(summary, output):
    values = {(r["recipe"], r["blocks"]):r for r in summary["test"] if r["size"] == 17 and r["metric"] == "f1"}
    img = Image.new("RGB", (1710, 1045), PAPER)
    draw = ImageDraw.Draw(img)
    title, heading = font(64, serif=True), font(35, True)
    body, label, note = font(28), font(27, True), font(23)

    def text(x, y, content, face=body, color=INK, anchor="lt"):
        draw.text((x, y), content, font=face, fill=color, anchor=anchor)

    def dot(x, y, r, color, outline=None):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=outline, width=2)

    def y(score):
        return 729 - score * 362

    text(58, 44, "Path accuracy after extra loops", title)
    text(61, 134, "Training used 9×9 mazes. Each point scores the same 128 held-out 17×17 mazes.", body, MUTED)
    draw.line((60, 201, 1650, 201), fill=GRID, width=2)
    text(62, 237, "Looped Transformer", heading)
    text(62, 295, "One checkpoint per recipe and seed", body, MUTED)
    text(1057, 237, "Regular Transformer", heading)
    text(1057, 295, "Each depth trained separately", body, MUTED)
    draw.line((1007, 236, 1007, 873), fill=GRID, width=2)
    for tick in range(6):
        score = tick / 5
        for start, end in ((139, 933), (1118, 1630)):
            draw.line((start, y(score), end, y(score)), fill=GRID, width=2)
        text(119, y(score), f"{score:.1f}", note, MUTED, "rm")
    text(62, 335, "Path F1", note)
    text(1057, 335, "Path F1", note)
    for tick in range(6):
        score = tick / 5
        text(1100, y(score), f"{score:.1f}", note, MUTED, "rm")
    steps = (1, 2, 4, 8, 16, 32)
    xs = {step:156 + i * 151 for i, step in enumerate(steps)}
    for step, x in xs.items():
        text(x, 751, str(step), note, MUTED, "mt")
    for recipe, color in PALETTE.items():
        points = [(xs[step], y(values[recipe, 2 * step]["mean"])) for step in steps]
        draw.line(points, fill=color, width=6)
        for x, k in zip(xs.values(), steps):
            score = values[recipe, 2 * k]
            # Seed-level scores are offset vertically only by their observed F1.
            for jitter, value in zip((-6, 0, 6), score["by_seed"]):
                dot(x + jitter, y(value), 3, PAPER, outline=color)
            dot(x, y(score["mean"]), 6, color)
    text(530, 793, "Loops at test time", label, anchor="mt")
    for x, depth in ((1235, 8), (1512, 32)):
        score = values[f"regular{depth}", depth]
        for offset, value in zip((-12, 0, 12), score["by_seed"]):
            dot(x + offset, y(value), 6, PAPER, outline=INK)
        bar = y(score["mean"])
        draw.line((x - 31, bar, x + 31, bar), fill=INK, width=6)
        text(x + 40, bar, f'{score["mean"]:.2f}', note, INK, "lm")
        text(x, 751, str(depth), note, MUTED, "mt")
    text(1374, 793, "Layers at train and test time", label, anchor="mt")
    for x, y0, recipe in ((62, 852, "fixed4"), (424, 852, "random_last"),
                        (62, 897, "random_all"), (424, 897, "random_trunc")):
        draw.line((x, y0 + 12, x + 49, y0 + 12), fill=PALETTE[recipe], width=5)
        text(x + 61, y0, LABELS[recipe], note)
    text(1058, 857, "Hollow dots show individual seeds.", note, MUTED)
    text(1058, 897, "Lines and bars show three-seed means.", note, MUTED)
    draw.line((62, 955, 1650, 955), fill=GRID, width=2)
    tied = values["fixed16", 32]["mean"]
    regular = values["regular32", 32]["mean"]
    text(62, 978, f"Trained and tested at 32 block calls per board. Fixed 16-loop model {tied:.3f} F1, regular 32-layer model {regular:.3f} F1.", note, MUTED)
    img.save(output, dpi=(144, 144))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_text()), args.output)
