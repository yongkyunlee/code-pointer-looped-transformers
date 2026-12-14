"""Draw the primary and harder-panel comparisons from audit.py's summary."""

import argparse
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Use the same fonts, dimensions and palette as the preceding T4 figures.
spec = importlib.util.spec_from_file_location("tying_dial_figures", HERE.parent / "tying-dial/figures.py")
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)

ARMS = (("trained_middle", "Trained middle pair"), ("tied", "Fully looped"),
        ("regular_middle", "Single pass, middle pair"), ("regular_last", "Single pass, last pair"))
TASKS = ("maze", "carry")
AXES = {"maze": (385, 768), "carry": (1050, 1433)}
COLORS = {"trained_middle": "#24549A", "tied": "#007268", "regular_middle": "#974D32", "regular_last": "#6E5B78"}


def metric(value, task):
    return f"{value:.3f}" if task == "maze" else f"{value:.1%}"


def effect(value, task):
    signed = f"{value:+.3f}" if task == "maze" else f"{100 * value:+.1f}"
    return signed.replace("-", "−")


def paired_interval(estimate, task):
    a, b, c = [effect(estimate[k], task) for k in ("mean", "lo", "hi")]
    return f"{a}  [{b}, {c}]" + ("" if task == "maze" else " pp")


def panel(fig, data, tier, task):
    left, right = AXES[task]
    label = {"maze": {"transfer": "17 × 17 maze paths", "large": "25 × 25 maze paths"},
             "carry": {"transfer": "24-bit sums, four-column carry", "large": "24-bit sums, twelve-column carry"}}
    fig.label(left, 207, label[task][tier], 29, style="bold")
    for i in range(5):
        x = left + (right - left) * i / 4
        tick = f"{i / 4:.2f}" if task == "maze" else f"{25 * i}%"
        fig.line((x, 301, x, 500), style.GRID, 2)
        fig.label(x, 518, tick, 18, style.TEXT, "mt")
    fig.label(right + 25, 271, "8  →  32 calls", 19, style.TEXT)
    for i, (arm, _) in enumerate(ARMS):
        row = data["arms"][arm]
        eight, deep = [row[k]["mean"] for k in ("score8", "score32")]
        start, end = [left + (right - left) * score for score in (eight, deep)]
        y = 312 + 60 * i
        color = COLORS[arm]
        fig.line((start, y, end, y), color, 4)
        fig.d.ellipse((start - 9, y - 9, start + 9, y + 9), fill=style.PAPER, outline=color, width=3)
        fig.d.ellipse((end - 6, y - 6, end + 6, y + 6), fill=color)
        fig.label(right + 25, y, f"{metric(eight, task)} → {metric(deep, task)}", 20, color, "lm")
    unit = "Mean path F1" if task == "maze" else "Complete sums correct"
    fig.label((left + right) / 2, 550, unit, 21, style.TEXT, "mt")


def draw(summary, tier, path):
    main = tier == "transfer"
    title = "Extending a Transformer from 8 to 32 block calls" if main else "Extra depth on longer paths and carries"
    if main and summary["comparison_complete"] and summary["decision"] == "gap remains":
        maze = summary["panels"]["maze"][tier]["arms"]
        if maze["trained_middle"]["change"]["mean"] < maze["tied"]["change"]["mean"] < 0:
            title = "The trained middle pair lost more maze F1 than the looped model"
    subtitle = "All models trained at eight calls. The six-block stack used its middle pair twice. The single-pass stack used each block once."
    fig = style.Figure(title, subtitle, height=969)
    for i, (arm, label) in enumerate(ARMS):
        fig.label(64, 312 + 60 * i, label, 23, COLORS[arm], "lm", "bold")
    fig.label(64, 251, "Model and repeated blocks", 20, style.TEXT)
    for task in TASKS:
        panel(fig, summary["panels"][task][tier], tier, task)
    fig.line((62, 598, 1618, 598))
    fig.label(64, 631, "Difference in score change from 8 to 32 calls", 29, style="bold")
    fig.label(66, 679, "Trained middle pair minus", 21, style.TEXT)
    fig.label(650, 679, "Maze F1 [95% interval]", 21, style.TEXT)
    fig.label(1120, 679, "Sum accuracy [95% interval]", 21, style.TEXT)
    for i, (arm, label) in enumerate(ARMS[1:]):
        y = 732 + i * 47
        fig.label(66, y, label, 24, COLORS[arm], "lm")
        for x, task in zip((650, 1120), TASKS):
            row = summary["panels"][task][tier]["repeat_minus"][arm]
            fig.label(x, y, paired_interval(row, task), 24, style.INK, "lm")
    fig.line((62, 865, 1618, 865))
    fig.label(64, 891, "Open circles show 8 calls. Filled circles show 32. Intervals use eight paired seeds on the same 128 items.", 22, style.TEXT)
    if main:
        result = summary["decision"].capitalize()
        if not summary["comparison_complete"]:
            result += " (unverified)"
        fig.label(64, 930, "Registered maze outcome   " + result, 22, style.INK, style="bold")
    else:
        fig.label(64, 930, "The 24-bit sums come in 64 matched pairs. Exact success requires all output bits to be correct.", 21, style.TEXT)
    fig.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    draw(summary, "transfer", args.out / "repeat-control.png")
    draw(summary, "large", args.out / "harder-panels.png")
