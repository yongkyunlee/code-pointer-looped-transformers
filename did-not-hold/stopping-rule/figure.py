"""Plot the held-out experiment from audit.py's summary.json with Pillow."""
import argparse
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PAPER = "#FBFAF6"
INK = "#192935"
SUBTLE = "#425968"
GRID = "#D2DADB"
MODELS = {
    "retro4": ("Looped Llama", "Four trained loops through shared blocks"),
    "dense": ("Regular Llama", "Sixteen layers, with a logit lens for early exits"),
    "ouro": ("Ouro-1.4B", "Four trained loops"),
    "huginn": ("Huginn-0125", "Mean of 32 loops during training"),
    "retro8": ("Recurrent Llama", "Eight trained loops through shared blocks"),
}
# The same color always denotes the same policy across architectures.
RULES = {
    "reference": ("Reference depth", "#253747"),
    "constant": ("Calibrated fixed depth", "#788686"),
    "confidence": ("Digit confidence", "#007F85"),
    "agreement": ("Same digit twice", "#3775BE"),
    "state": ("Small state changes", "#B55428"),
    "gate": ("Learned exit gate", "#AA3877"),
    "oracle": ("Oracle (answer key)", "#7A4795"),
}
PANEL = 700
GUTTER = 46
MARGIN = 51


@lru_cache(None)
def font(size, bold=False):
    for name in (("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("Arial.ttf", "DejaVuSans.ttf")):
        for directory in (Path("/System/Library/Fonts/Supplemental"),
                          Path("/usr/share/fonts/truetype/dejavu")):
            if (directory / name).exists():
                return ImageFont.truetype(str(directory / name), size)
    raise RuntimeError("The plots require Arial or DejaVu Sans.")


def label(draw, x, y, value, size=24, bold=False, color=INK, anchor="lt"):
    draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor=anchor)


def hline(draw, left, right, y, fill, width=2):
    draw.line((left, y, right, y), fill=fill, width=width)


def nice_ticks(maximum):
    """Even compute-axis ticks at simple round numbers, including zero."""
    unit = 10 ** math.floor(math.log10(maximum / 5))
    step = next(m * unit for m in (1, 2, 2.5, 5, 10) if m * unit >= maximum / 5)
    return [step * i for i in range(math.ceil(maximum / step) + 1)]


def axes(draw, left, top, width, height, ticks, xlabel, xmin=0, y_max=100):
    right, bottom = left + width, top + height
    xmax = ticks[-1]

    def xy(x, y):
        return (left + (x - xmin) / (xmax - xmin) * width, bottom - (100*y/y_max) * height)

    y_step = 10 if y_max <= 60 else 20
    for percent in range(0, y_max + 1, y_step):
        _, at = xy(xmin, percent / 100)
        hline(draw, left, right, at, GRID)
        label(draw, left - 12, at, f"{percent}%", size=21, color=SUBTLE, anchor="rm")
    for tick in ticks:
        at, _ = xy(tick, 0)
        draw.line((at, bottom, at, bottom + 7), fill=SUBTLE, width=2)
        label(draw, at, bottom + 12, f"{tick:g}", size=22, color=SUBTLE, anchor="mt")
    hline(draw, left, right, bottom, SUBTLE)
    label(draw, (left + right) / 2, bottom + 50, xlabel, size=24, anchor="mt")
    label(draw, left, top - 45, "Correct answers", size=23, bold=True)
    return xy


def marker(draw, x, y, colors, radius=12):
    """Render all policies at identical coordinates as segments of one marker."""
    box = (x - radius, y - radius, x + radius, y + radius)
    if len(colors) == 1:
        draw.ellipse(box, fill=colors[0])
    else:
        for i, color in enumerate(colors):
            draw.pieslice(box, start=-90 + 360*i/len(colors),
                          end=-90 + 360*(i+1)/len(colors), fill=color)
    draw.ellipse(box, outline=PAPER, width=2)


def rules_panel(draw, model, result, left, ticks, y_max):
    title, subtitle = MODELS[model]
    label(draw, left, 162, title, 37, True)
    if model in {"retro4", "dense"}:
        rule = result["rules"]["constant"]["overall"]
        depth = result["parameters"]["constant"]
        unit, end = ("Loop", "4 trained loops") if model == "retro4" else ("Layer", "16")
        subtitle = f"{unit} {depth} of {end}  ·  {rule['accuracy']['mean']:.1%} correct"
    label(draw, left, 218, subtitle, size=24, color=SUBTLE)
    rules = result["rules"]
    if set(rules) - RULES.keys():
        raise ValueError(f"Unknown policy in {model}: {set(rules) - RULES.keys()}")
    xy = axes(draw, left + 67, 331, PANEL - 93, 292, ticks,
              "Mean decoder-block calls per input token", y_max=y_max)
    ref = rules["reference"]["overall"]["accuracy"]["mean"]
    best = rules["oracle"]["overall"]["accuracy"]["mean"]
    label(draw, left + PANEL - 24, 286, f"Reference {ref:.1%}   ·   Oracle {best:.1%}",
          size=22, color=SUBTLE, anchor="rt")
    groups = defaultdict(list)
    for key, (_, color) in RULES.items():
        if key in rules:
            values = rules[key]["overall"]
            point = (values["blocks"]["mean"], values["accuracy"]["mean"])
            groups[point].append(color)
    y = xy(0, rules["oracle"]["overall"]["accuracy"]["mean"])[1]
    for x in range(left + 67, left + PANEL - 26, 15):
        hline(draw, x, min(x + 8, left + PANEL - 26), y, RULES["oracle"][1], 2)
    # Keep nearby rules visible at their exact coordinates. In a tight cluster
    # an inner dot leaves the preceding rule's outer color visible.
    drawn = []
    for point, colors in groups.items():
        x, y = xy(*point)
        close = [r for a, b, r in drawn if math.hypot(x-a, y-b) < 10]
        radius = min(12, max(5, min(close)-5)) if close else 12
        marker(draw, x, y, colors, radius)
        drawn.append((x, y, radius))

    start = 746
    label(draw, left, start, "Stopping policy", 23, True)
    label(draw, left + PANEL - 158, start, "Correct (95% CI)", 23, True, anchor="rt")
    label(draw, left + PANEL - 9, start, "Mean calls", 23, True, anchor="rt")
    hline(draw, left, left + PANEL - 8, start + 36, GRID)
    y = start + 57
    for key, (name, color) in RULES.items():
        if key not in rules:
            continue
        values = rules[key]["overall"]
        acc = values["accuracy"]
        marker(draw, left + 10, y + 1, [color], 10)
        label(draw, left + 31, y, name, size=23, anchor="lm")
        label(draw, left + PANEL - 158, y,
              f"{100*acc['mean']:.1f}%  ({100*acc['lo']:.0f}–{100*acc['hi']:.0f})",
              size=23, anchor="rm")
        label(draw, left + PANEL - 9, y, f"{values['blocks']['mean']:.1f}", size=23, anchor="rm")
        y += 38


def rules_chart(models, names, shared, test_n, dest):
    rows = max(len(models[name]["rules"]) for name in names)
    footer = 794 + 38 * rows
    width = 2 * MARGIN + PANEL * len(names) + (len(names) - 1) * GUTTER
    canvas = Image.new("RGB", (width, footer + 151), PAPER)
    draw = ImageDraw.Draw(canvas)
    title = ("Stopping rules for looped and regular Llama" if shared
             else "Stopping policies on released looped models")
    subtitle = f"Each model chose one of ten digits on the same {test_n} addition and lookup questions."
    if shared:
        tied, dense = (models[n] for n in names)
        selected = [row["parameters"]["constant"] for row in (tied, dense)]
        peaks = [max(row["fixed_depths"], key=lambda d: row["fixed_depths"][d]["overall"]["accuracy"]["mean"])
                 for row in (tied, dense)]
        if selected == [1, 16] and peaks == ["1", "16"]:
            title = "The best fixed exits were one loop and all 16 layers"
            if all(row["rules"][key]["overall"]["accuracy"]["mean"] <=
                   row["rules"]["constant"]["overall"]["accuracy"]["mean"]
                   for row in (tied, dense) for key in ("confidence", "agreement", "state")):
                subtitle = f"Adaptive rules scored at or below these fixed exits on {test_n} addition and lookup questions with ten digit choices."
    label(draw, MARGIN, 33, title, 50, True)
    label(draw, MARGIN, 109, subtitle, 25, color=SUBTLE)
    maxima = [max(v["overall"]["blocks"]["mean"] for v in models[n]["rules"].values())
              for n in names]
    max_acc = max(models[n]["rules"]["oracle"]["overall"]["accuracy"]["hi"] for n in names)
    y_max = min(100, 20 * math.ceil(100 * max_acc / 20))
    for i, model in enumerate(names):
        ticks = nice_ticks(max(maxima) if shared else maxima[i])
        rules_panel(draw, model, models[model], MARGIN + i * (PANEL + GUTTER), ticks, y_max)
    hline(draw, MARGIN, width - MARGIN, footer, GRID)
    label(draw, MARGIN, footer + 20,
          "The dashed line marks the share correct at any tested exit. The oracle uses the answer key to choose a depth.", size=24)
    label(draw, MARGIN, footer + 59,
          "Split circles mark coincident policies. Counts include extra coda blocks for confidence and agreement checks.", size=24, color=SUBTLE)
    foot = "Counts exclude heads. Accuracy intervals resample paired questions within each seed and task."
    if shared:
        foot = "Regular early exits use a logit lens. " + foot
    label(draw, MARGIN, footer + 98, foot, size=23, color=SUBTLE)
    canvas.save(dest)


def depth_chart(models, names, dest):
    """One curve per task; depth is the number of loops or ordinary layers."""
    tasks = sorted(next(iter(models[names[0]]["fixed_depths"].values()))["by_task"])
    task_colors = ["#007C78", "#B45228"]
    if len(tasks) != len(task_colors):
        raise ValueError(f"Expected two preregistered tasks, found {tasks}")
    cols = 2
    panel_h = 420
    rows = math.ceil(len(names)/cols)
    width = 2*MARGIN + cols*PANEL + GUTTER
    canvas = Image.new("RGB", (width, 175 + rows*panel_h + 88), PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, MARGIN, 33, "Accuracy at each fixed exit", 50, True)
    label(draw, MARGIN, 107, "Each point scores one exit on all test questions in a task. Whiskers show 95% intervals.", 25, color=SUBTLE)
    legend_x = width - MARGIN
    for task, color in reversed(list(zip(tasks, task_colors))):
        text = task.replace("_", " ").capitalize()
        label(draw, legend_x, 118, text, 25, True, color, "rm")
        d = font(25, True).getlength(text)
        hline(draw, legend_x - d - 50, legend_x - d - 15, 118, color, 5)
        legend_x -= d + 86
    max_acc = max(v["by_task"][t]["accuracy"]["hi"] for n in names for t in tasks
                  for v in models[n]["fixed_depths"].values())
    y_max = min(100, 20 * math.ceil(100 * max_acc / 20))
    for i, name in enumerate(names):
        fixed = models[name]["fixed_depths"]
        ticks = sorted(int(k) for k in fixed)
        grid_x = MARGIN + (i % cols) * (PANEL + GUTTER)
        grid_y = 171 + (i // cols) * panel_h
        title = MODELS[name][0]
        if name.startswith("retro"):
            title += f"  ·  trained at {name[5:]} loops"
        label(draw, grid_x, grid_y, title, 30, True)
        xy = axes(draw, grid_x + 67, grid_y + 108, PANEL - 97, 204, ticks,
                  "Layer at exit" if name == "dense" else "Loops at exit", xmin=ticks[0], y_max=y_max)
        for task, color in zip(tasks, task_colors):
            points = []
            for depth in ticks:
                acc = fixed[str(depth)]["by_task"][task]["accuracy"]
                x, y = xy(depth, acc["mean"])
                points.append((x, y))
                yhi, ylo = xy(depth, acc["hi"])[1], xy(depth, acc["lo"])[1]
                draw.line((x, yhi, x, ylo), fill=color, width=2)
                hline(draw, x-5, x+5, yhi, color)
                hline(draw, x-5, x+5, ylo, color)
            draw.line(points, fill=color, width=4)
            for x, y in points:
                marker(draw, x, y, [color], radius=8)
    foot = 175 + rows*panel_h
    hline(draw, MARGIN, width - MARGIN, foot, GRID)
    label(draw, MARGIN, foot + 24,
          "All checkpoints answer the same questions. Regular Llama reads intermediate layers through its final normalization and output head.",
          22, color=SUBTLE)
    canvas.save(dest)


def plot(summary, out):
    out.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    if set(models) - MODELS.keys():
        raise ValueError(f"Unexpected models: {set(models) - MODELS.keys()}")
    siblings = ["retro4", "dense"]
    others = [key for key in ("ouro", "huginn", "retro8") if key in models]
    rules_chart(models, siblings, True, summary["test_prompts"], out / "stopping-rule.png")
    rules_chart(models, others, False, summary["test_prompts"], out / "family-stopping-rules.png")
    depth_chart(models, siblings + others, out / "fixed-depth-accuracy.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
