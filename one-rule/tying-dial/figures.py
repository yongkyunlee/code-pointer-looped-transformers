"""Draw T4's registered figures from audit.py's summary. Requires Pillow."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ARMS = ("regular", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "tied")
TICKS = ("0", "1e−6", "1e−5", "1e−4", "1e−3", ".01", ".1", "1", "Tied")
TASKS = ("maze", "carry")
TITLES = {"maze": "17 × 17 maze paths", "carry": "24-bit sums"}
METRICS = {"maze": "Mean path F1", "carry": "Complete sums correct"}
PAPER, INK, TEXT, GRID = "#FCFBF7", "#172E37", "#4C6066", "#D7E0E0"
REGULAR, FINITE, TIED = "#963F35", "#475F80", "#007268"
NATIVE, DEEP = "#8D551F", "#365D8D"
PANELS = [(128, 748), (948, 1568)]


@lru_cache(maxsize=40)
def font(size, style=""):
    name = "Georgia" if style == "serif" else "Arial"
    suffix = " Bold" if style == "bold" else ""
    fallback = ("DejaVuSerif" if style == "serif" else "DejaVuSans") + ("-Bold" if style == "bold" else "")
    for p in (Path("/System/Library/Fonts/Supplemental") / f"{name}{suffix}.ttf", fallback + ".ttf"):
        try:
            return ImageFont.truetype(str(p), size)
        except OSError:
            continue
    raise OSError("Install DejaVu Sans and Serif or Arial and Georgia")


class Figure:
    def __init__(self, title, subtitle, height=800):
        self.im = Image.new("RGB", (1680, height), PAPER)
        self.d = ImageDraw.Draw(self.im)
        self.label(60, 42, title, 50, style="serif")
        self.label(63, 119, subtitle, 26, color=TEXT)
        self.line((60, 177, 1618, 177), width=2)

    def label(self, x, y, text, size=22, color=INK, anchor="lt", style=""):
        self.d.text((x, y), text, font=font(size, style), fill=color, anchor=anchor)

    def line(self, xy, color=GRID, width=2):
        self.d.line(xy, fill=color, width=width)

    def marker(self, x, y, color, arm, radius=7):
        r = radius
        if arm == "tied":
            self.d.polygon([(x-r-2, y), (x, y-r-2), (x+r+2, y), (x, y+r+2)], fill=color)
        elif arm == "regular":
            self.d.rectangle((x-r, y-r, x+r, y+r), fill=color)
        else:
            self.d.ellipse((x-r, y-r, x+r, y+r), fill=color)

    def save(self, path):
        self.im.save(path, dpi=(160, 160), optimize=True)


def x_positions(left, right):
    return [left + q / 8.8 * (right - left) for q in (0, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.8)]


def y_axis(fig, panel, lower, upper, ticks, fmt, top=338, bottom=589, baseline=None):
    left, right = panel
    def y(x):
        return bottom - (x - lower) / (upper - lower) * (bottom - top)
    for tick in ticks:
        color = TEXT if tick == baseline else GRID
        fig.line((left-9, y(tick), right+12, y(tick)), color, 2)
        fig.label(left-19, y(tick), fmt(tick), 19, TEXT, "rm")
    return y


def x_axis(fig, panel, bottom=589, missing=()):
    xs = x_positions(*panel)
    for x, label, arm in zip(xs, TICKS, ARMS):
        tick = label + "*" if arm in missing else label
        fig.label(x, bottom+19, tick, 20, TEXT, "mt")
    fig.label(sum(panel)/2, bottom+58, "Weight-sharing penalty λ", 22, INK, "mt")
    return xs


def draw_series(fig, xs, y, vals, color, endpoints=False, offset=0):
    previous = None
    for i, (arm, v) in enumerate(zip(ARMS, vals)):
        x = xs[i] + offset
        c = (REGULAR if i == 0 else TIED if i == 8 else color) if endpoints else color
        if v["mean"] is None:
            previous = None
            continue
        center = y(v["mean"])
        if previous is not None and arm != "tied":
            fig.line((*previous, x, center), color, 3)
        lower, upper = y(v["lo"]), y(v["hi"])
        fig.line((x, lower, x, upper), c, 3)
        fig.line((x-5, lower, x+5, lower), c, 3)
        fig.line((x-5, upper, x+5, upper), c, 3)
        fig.marker(x, center, c, arm)
        previous = x, center


def scale(vals, base):
    endpoints = [r[k] for r in vals for k in ("lo", "hi") if r[k] is not None]
    lower = min([0., *endpoints])
    upper = max([base, *endpoints])
    magnitude = 10 ** math.floor(math.log10((upper-lower)/4))
    step = next(x*magnitude for x in (1, 2, 2.5, 5, 10) if x*magnitude >= (upper-lower)/5)
    ticks = [i*step for i in range(math.floor(lower/step), math.ceil(upper/step)+1)]
    return ticks[0], ticks[-1], ticks


def endpoint(v):
    return "undefined" if v["mean"] is None else f"{v['mean']:.1%}"


def footer(fig, summary, note):
    fig.label(62, 700, note, 22, TEXT)
    interval = "Whiskers show 95% intervals across eight paired seeds."
    fig.label(62, 751, interval, 20, TEXT)
    failures = summary["precision_failures"]
    if failures:
        if len(failures) == 1:
            failure = failures[0]
            task = "addition" if failure["task"] == "carry" else "maze"
            detail = f"One {task} check at {failure['calls']} calls exceeded its FP32 tolerance."
        else:
            detail = f"{len(failures)} precision checks exceeded their FP32 tolerances."
        x = 86 + fig.d.textlength(interval, font=font(20))
        fig.label(x, 751, detail, 20, REGULAR)


def main_figure(summary, out):
    fig = Figure("Score retained after extending eight blocks to 32",
                 "Every model trained at eight block calls. We then repeated its final pair twelve more times.")
    vals = [[summary["per_task"][task]["arms"][a]["retention"] for a in ARMS] for task in TASKS]
    low, high, ticks = scale(vals[0] + vals[1], 1.05)
    if 1 not in ticks:
        ticks = sorted(ticks + [1])
    for task, panel, points in zip(TASKS, PANELS, vals):
        left, right = panel
        fig.label(left-48, 206, TITLES[task], 34, style="bold")
        fig.label(left-48, 261, "Regular  " + endpoint(points[0]), 26, REGULAR, style="bold")
        fig.label(right+9, 261, "Looped  " + endpoint(points[-1]), 26, TIED, "rt", "bold")
        y = y_axis(fig, panel, low, high, ticks, lambda t: f"{t:.0%}", baseline=1)
        missing = [arm for arm, point in zip(ARMS, points) if point["mean"] is None]
        xs = x_axis(fig, panel, missing=missing)
        draw_series(fig, xs, y, points, FINITE, endpoints=True)
    if any(v["mean"] is None for points in vals for v in points):
        fig.label(62, 675, "* Retention is undefined where a seed scored zero at eight calls.", 20, REGULAR)
    footer(fig, summary, "100% keeps the eight-call score. Maze scores use path F1. Addition counts correct sums with a four-column carry.")
    fig.save(out / "tying-dial.png")


def supporting(summary, out, distance):
    if distance:
        title = "Distance between blocks as the sharing penalty increases"
        subtitle = "Root mean squared difference between each parameter and its mean across the four odd or four even blocks."
        keys = ["rms"]
    else:
        title = "Task scores at training depth and after twelve extra pairs"
        subtitle = "Eight calls match training. At 32 calls every model has run its final pair twelve more times."
        keys = ["score8", "score32"]
    fig = Figure(title, subtitle)
    vals = [[[summary["per_task"][task]["arms"][a][k] for a in ARMS] for k in keys] for task in TASKS]
    flat = [v for task in vals for series in task for v in series]
    low, high, ticks = scale(flat, 0.001 if distance else 1.)
    for task, panel, series in zip(TASKS, PANELS, vals):
        left, _ = panel
        fig.label(left-48, 206, TITLES[task], 34, style="bold")
        fig.label(left-48, 263, "RMS parameter difference" if distance else METRICS[task], 24, TEXT)
        if distance:
            formatter = lambda v: f"{v:.3g}"
        else:
            formatter = (lambda v: f"{v:.2f}") if task == "maze" else (lambda v: f"{v:.0%}")
        y = y_axis(fig, panel, low, high, ticks, formatter)
        xs = x_axis(fig, panel)
        for i, points in enumerate(series):
            c = FINITE if distance else (NATIVE if i == 0 else DEEP)
            draw_series(fig, xs, y, points, c, endpoints=distance, offset=0 if distance else (-4 if i == 0 else 4))
    if distance:
        footer(fig, summary, "A distance of zero means all four copies in each group have identical weights.")
    else:
        for x, c, text in ((64, NATIVE, "8 calls"), (230, DEEP, "32 calls")):
            fig.line((x, 707, x+42, 707), c, 4)
            fig.marker(x+21, 707, c, "l1")
            fig.label(x+53, 707, text, 22, c, "lm", "bold")
        fig.label(440, 706, "Zero penalty uses eight regular blocks. Tied uses one shared pair.", 22, TEXT, "lm")
        footer(fig, summary, "")
    fig.save(out / ("block-distance.png" if distance else "scores-by-depth.png"))


def repetition_rule(repeat, out):
    fig = Figure("The regular model scored higher when it repeated its final pair",
                 "Each model trained at eight calls. At 32, it repeated layer 5 before layers 6–8 or repeated layers 7 and 8 after layer 8.")
    for task, panel in zip(TASKS, PANELS):
        left, right = panel
        fig.label(left-48, 206, TITLES[task], 34, style="bold")
        metric = "Mean path F1" if task == "maze" else "Complete sums correct, four-column carry"
        fig.label(left-48, 263, metric, 24, TEXT)
        tick = (lambda v: f"{v:.2f}") if task == "maze" else (lambda v: f"{v:.0%}")
        score = (lambda v: f"{v:.3f}") if task == "maze" else (lambda v: f"{v:.1%}")
        y = y_axis(fig, (left, right-215), -0.06, 1.0, [0, 0.25, 0.5, 0.75, 1], tick, top=335, bottom=605)
        start_x, end_x = left+77, right-225
        estimates = repeat["tasks"][task]["estimates"]
        shared = estimates["t4"]["score8"]
        for family, color, label in (("w1", REGULAR, "Layer 5"), ("t4", TIED, "Layers 7 & 8")):
            deep = estimates[family]["score32"]
            fig.line((start_x, y(shared["mean"]), end_x, y(deep["mean"])), color, 4)
            for x, vals, c in ((end_x, deep, color), (start_x, shared, INK)):
                lo, hi = y(vals["lo"]), y(vals["hi"])
                fig.line((x, lo, x, hi), c, 3)
                fig.line((x-6, lo, x+6, lo), c, 3)
                fig.line((x-6, hi, x+6, hi), c, 3)
                fig.marker(x, y(vals["mean"]), c, "regular" if x == start_x else family, 7)
            fig.label(end_x+20, y(deep["mean"]), f"{label}   {score(deep['mean'])}", 22, color, "lm", "bold")
        fig.label(start_x, y(shared["hi"])-12, score(shared["mean"]), 22, INK, "mb", "bold")
        fig.label(start_x, 626, "8 calls", 21, TEXT, "mt")
        fig.label(end_x, 626, "32 calls", 21, TEXT, "mt")

    fig.label(62, 700, "Post hoc comparison. All eight seed pairs used identical regular-model weights and test examples in the two experiments.", 22, TEXT)
    fig.label(62, 751, "Whiskers show 95% intervals across eight paired seeds.", 20, TEXT)
    fig.save(out / "repetition-rule.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--w1-repeat", type=Path, help="Audited post hoc W1 comparison JSON")
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    main_figure(data, args.out)
    for distance in (False, True):
        supporting(data, args.out, distance)
    if args.w1_repeat:
        repetition_rule(json.loads(args.w1_repeat.read_text()), args.out)
