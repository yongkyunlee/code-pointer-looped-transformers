"""Draw the depth, prompt and task figures from audit.py estimates (Pillow)."""
import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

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
TASKS = (("label_swap", "Label swap"), ("ticket_join", "Ticket join"),
         ("reservation", "Reservation"))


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


def heat_color(color, fraction):
    # Light endpoints preserve the contrast of all numerical labels.
    rgb = ImageColor.getrgb(color)
    strength = 0.06 + .43*fraction
    return tuple(round(255*(1-strength) + c*strength) for c in rgb)


def sensitivity_figure(stats, out):
    image, draw = canvas(1620, 816, "Exact bookings by wording and example count",
                         "Each cell shows exact bookings for one instruction wording and demonstration count.")
    for i, (family, heading, color) in enumerate(FAMILIES):
        left = 64 + 780*i
        first = left + 214
        label(draw, left, 243, heading, 34, bold=True)
        label(draw, left, 305, "Prompt", 23, color=MUTED)
        for dep in DEPTHS:
            x = first + (dep-1)*124
            label(draw, x+57, 305, str(dep) + (" pass" if dep == 1 else " passes"), 22,
                  color=MUTED, anchor="mm")
        for j, (wording, shots) in enumerate((("direct", 0), ("direct", 2), ("manual", 0), ("manual", 2))):
            y = 351 + j*90
            label(draw, left, y+30, wording.title(), 24, bold=True)
            label(draw, left, y+58, f"{shots} examples", 21, color=MUTED)
            for dep in DEPTHS:
                x = first + (dep-1)*124
                row = stats[family, f"{wording}/{shots}", dep, "exact", "rate"]
                draw.rounded_rectangle((x, y, x+114, y+76), radius=5,
                                       fill=heat_color(color, float(row["mean"])/100))
                label(draw, x+57, y+38, pct(row), 25, bold=dep==2, anchor="mm")
        n = stats[family, "direct/0", 1, "exact", "rate"]["n"]
        label(draw, left, 755, f"{n} prompts per cell. Bold values mark two passes.", 23, color=MUTED)
    image.save(out / "prompt-sensitivity.png")


def task_figure(stats, out):
    image, draw = canvas(1640, 930, "Extra passes on the multi-step bookings",
                         "Change in exact accuracy from two passes, in percentage points. Intervals use the four paired data seeds.")
    entries = [("w6", "all", "Courier bookings"), ("hard", "all", "All multi-step bookings")]
    entries.extend(("hard", f"task={task}", name) for task, name in TASKS)
    entries.append(("hard-w6", "all", "Multi-step gain minus courier gain"))

    def get(family, condition, dep):
        comparison = "vs_2_interaction" if family == "hard-w6" else "vs_2"
        return stats[family, condition, dep, "exact", comparison]

    bounds = [float(get(f, cond, dep)[bound]) for f, cond, _ in entries
              for dep in (3, 4) for bound in ("low95", "high95")]
    limit = max(5, 5 * math.ceil(max(abs(v) for v in bounds)/5))
    for j, dep in enumerate((3, 4)):
        left, right = 475 + j*570, 961 + j*570
        center = (left + right)/2
        label(draw, center, 246, f"{dep} passes minus two", 32, bold=True, anchor="mm")
        for tick in (-limit, 0, limit):
            x = center + tick/limit*(right-left)/2
            draw.line((x, 307, x, 808), fill=INK if tick == 0 else GRID, width=2)
            label(draw, x, 839, f"{tick:+d}" if tick else "0", 23, color=MUTED, anchor="mm")
        for k, (family, condition, name) in enumerate(entries):
            y = 349 + k*80 + (35 if k == len(entries)-1 else 0)
            if j == 0:
                label(draw, 65 if not condition.startswith("task=") else 96, y, name,
                      24, bold=condition=="all")
            row = get(family, condition, dep)
            color = dict((f, c) for f, _, c in FAMILIES).get(family, INK)
            lo, point, hi = [center + float(row[stat])/limit*(right-left)/2
                             for stat in ("low95", "mean", "high95")]
            draw.line((lo, y, hi, y), fill=color, width=4)
            for x in (lo, hi):
                draw.line((x, y-7, x, y+7), fill=color, width=3)
            draw.ellipse((point-8, y-8, point+8, y+8), fill=color)
            label(draw, point, y-22, f'{float(row["mean"]):+.1f}', 20, color, anchor="mm")
    draw.line((64, 722, 1576, 722), fill=GRID, width=2)
    label(draw, 64, 893, "The last row subtracts the courier change from the multi-step change within each seed. Positive values favor multi-step bookings.",
          23, color=MUTED)
    image.save(out / "harder-calls.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimates", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    stats = load(args.estimates)
    args.out.mkdir(parents=True, exist_ok=True)
    for plot in (depth_figure, sensitivity_figure, task_figure):
        plot(stats, args.out)


if __name__ == "__main__":
    main()
