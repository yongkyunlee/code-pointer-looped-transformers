"""Draw the depth figure from audit.py estimates (Pillow)."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#142d36"
MUTED = "#435d66"
GRID = "#d4dddf"
BAND = "#fff0d5"
BG = "#ffffff"
FAMILIES = (
    ("w6", "Courier bookings", "#00746e"),
    ("hard", "Multi-step bookings", "#835291"),
)
DEPTHS = range(1, 5)


@lru_cache()
def font(size, bold):
    for folder, regular, heavy in (
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental", "Arial.ttf", "Arial Bold.ttf"),
    ):
        path = Path(folder) / (heavy if bold else regular)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def label(draw, x, y, text, size, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), str(text), fill=color, font=font(size, bold), anchor=anchor)


def canvas(width, height, title, subtitle):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    label(draw, 62, 74, title, 53, bold=True)
    label(draw, 64, 139, subtitle, 27, color=MUTED)
    draw.line((64, 184, width-64, 184), width=2, fill=GRID)
    return image, draw


def load(path):
    by_cell = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["family"], row["condition"], int(row["passes"]), row["metric"], row["comparison"]
            if key in by_cell:
                raise ValueError(f"Duplicate estimate {key}")
            by_cell[key] = row
    return by_cell


def pct(row):
    return f'{float(row["mean"]):.1f}'.removesuffix(".0") + "%"


def depth_figure(stats, out):
    successful = [depth for depth in DEPTHS if any(
        int(stats[family, "all", depth, "exact", "rate"]["correct"])
        for family, _, _ in FAMILIES)]
    title = ("Only two passes produced an exact booking" if successful == [2]
             else "Tool-call accuracy across four pass counts")
    image, draw = canvas(1660, 940, title,
                         "Nanbeige4.2-3B answered the same prompts at each depth. Shading marks the two passes used in pretraining.")
    for i, (family, heading, color) in enumerate(FAMILIES):
        left = 74 + 807*i
        xs = [left + 246 + d*150 for d in range(4)]
        trained = xs[1]
        top, bottom = 351, 603
        label(draw, left, 236, heading, 37, bold=True)
        rows = [stats[family, "all", dep, "exact", "rate"] for dep in DEPTHS]
        label(draw, left, 282, f'Exact calls · {rows[0]["n"]} prompts at each depth', 24, color)
        draw.rounded_rectangle((trained-63, 309, trained+63, 851), 12, fill=BAND)
        for tick in (0, 25, 50, 75, 100):
            y = bottom - (bottom-top)*tick/100
            draw.line((xs[0]-47, y, xs[-1]+48, y), fill=GRID, width=2)
            label(draw, xs[0]-65, y, f"{tick}%", 21, color=MUTED, anchor="rm")
        points = [(x, bottom - (bottom-top)*float(row["mean"])/100) for x, row in zip(xs, rows)]
        draw.line(points, fill=color, width=5)
        for index, ((x, y), row) in enumerate(zip(points, rows)):
            draw.ellipse((x-8, y-8, x+8, y+8), fill=color)
            neighbors = [points[k][1] for k in (index-1, index+1) if 0 <= k < len(points)]
            below = y > min(neighbors)
            label(draw, x, y+(26 if below else -26), pct(row), 25, color, True, "mm")
        label(draw, left, 653, "Passes", 23, color=MUTED)
        for x, dep in zip(xs, DEPTHS):
            label(draw, x, 653, str(dep), 26, bold=True, anchor="mm")
        draw.line((left, 686, left+747, 686), fill=GRID, width=2)
        for j, (metric, name) in enumerate((("valid_json", "Valid JSON"), ("tool_name", "Correct tool"),
                                             ("arguments", "Correct arguments"))):
            y = 722 + 53*j
            label(draw, left, y, name, 23)
            for x, dep in zip(xs, DEPTHS):
                label(draw, x, y, pct(stats[family, "all", dep, metric, "rate"]), 25,
                      color, anchor="mm")
    label(draw, 64, 900, "Every percentage uses all responses, including those the JSON parser rejects.", 24, color=MUTED)
    image.save(out / "depth-limit.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimates", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    stats = load(args.estimates)
    args.out.mkdir(parents=True, exist_ok=True)
    depth_figure(stats, args.out)


if __name__ == "__main__":
    main()
