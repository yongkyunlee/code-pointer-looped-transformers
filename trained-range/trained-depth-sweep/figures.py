"""Draw depth curves from the audited summary. Uses Wave 1's Pillow/font approach."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAPER, INK, MUTED, GRID = "#fcfbf7", "#1b3037", "#4b6267", "#d4dedb"
COLORS = {"llama4": "#00665c", "llama8": "#ca6022", "llama16": "#006ca7",
          "llama32": "#95578f", "regular": "#414952", "ouro14": "#00665c",
          "ouro26": "#006ca7", "thinking14": "#ca6022", "thinking26": "#95578f",
          "huginn": "#49559a"}
LLAMAS = ("llama4", "llama8", "llama16", "llama32")


def font(size, bold=False):
    names = ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else ["Arial.ttf", "DejaVuSans.ttf"]
    for directory in [Path("/System/Library/Fonts/Supplemental"), Path("/usr/share/fonts/truetype/dejavu")]:
        for name in names:
            path = directory / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def label(draw, xy, message, size=24, *, color=INK, bold=False, anchor="la"):
    draw.text(xy, message, fill=color, font=font(size, bold), anchor=anchor)


def legend(draw, x, y, names, spacing):
    for key, name in names:
        draw.line((x, y, x + 32, y), fill=COLORS[key], width=5)
        label(draw, (x + 43, y), name, size=22, anchor="lm")
        x += spacing


def diamond(draw, x, y, size, color):
    draw.polygon([(x, y - size), (x + size, y), (x, y + size), (x - size, y)],
                 fill=color, outline=PAPER, width=2)


def axes(draw, box, ticks=(1, 2, 4, 8, 16, 32, 64, 128), small=False):
    left, top, right, bottom = box
    to_x = lambda depth: left + math.log2(depth) * (right - left) / math.log2(ticks[-1])
    to_y = lambda pct: bottom - pct / 100 * (bottom - top)
    size = 19 if small else 22
    for pct in (0, 25, 50, 75, 100):
        y = to_y(pct)
        draw.line((left, y, right, y), fill=GRID, width=2)
        label(draw, (left - 12, y), f"{pct}%", size=size, color=MUTED, anchor="rm")
    y = to_y(10)
    for x in range(left, right, 16):
        draw.line((x, y, min(x + 8, right), y), fill="#929d96", width=2)
    for depth in ticks:
        x = to_x(depth)
        draw.line((x, bottom, x, bottom + 5), fill=MUTED, width=2)
        label(draw, (x, bottom + 12), str(depth), size=size, color=MUTED, anchor="mt")
    return to_x, to_y


def curves(draw, box, models, keys, *, category=None, ci=False, small=False):
    to_x, to_y = axes(draw, box, small=small)
    anchors = []
    for key in keys:
        model = models[key]
        line = []
        for depth in sorted(map(int, model["points"])):
            point = model["points"][str(depth)]
            stats = point["choice"] if category is None else point["categories"][category]
            x, y = to_x(depth), to_y(stats["pct"])
            line.append((x, y))
            if depth == model["spec"]["anchor"]:
                anchors.append((key, x, y, stats))
        color = COLORS[key]
        draw.line(line, fill=color, width=4, joint="curve")
        for x, y in line:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    for key, x, y, stats in anchors:
        color = COLORS[key]
        if ci:
            low, high = to_y(stats["hi"]), to_y(stats["lo"])
            draw.line((x, low, x, high), fill=color, width=3)
            for end in (low, high):
                draw.line((x - 7, end, x + 7, end), fill=color, width=3)
        diamond(draw, x, y, 8 if small else 11, color)


def canvas(size, title, subtitle):
    page = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(page)
    label(draw, (55, 37), title, size=49, bold=True)
    label(draw, (58, 112), subtitle, size=26, color=MUTED)
    return page, draw


def lead(summary, out):
    models = summary["models"]
    page, draw = canvas((1700, 975), "Accuracy as Llama repeats six middle layers",
                        f"{summary['n']} generated problems. Each point shows how often the correct digit ranked first out of ten.")
    label(draw, (94, 209), "Looped Transformers", size=36, bold=True)
    label(draw, (94, 263), "Four checkpoints trained with different mean loop counts", 23)
    label(draw, (910, 209), "Regular Transformer", size=36, bold=True)
    label(draw, (910, 263), "One post-trained sibling, with layers 7–12 repeated", 23)
    legend(draw, 95, 334, [(k, "Mean " + k[5:]) for k in LLAMAS], 177)
    legend(draw, 910, 334, [("regular", "Regular Llama")], 200)
    curves(draw, (101, 407, 792, 745), models, LLAMAS, ci=True)
    curves(draw, (916, 407, 1607, 745), models, ["regular"], ci=True)
    label(draw, (446, 812), "Passes through the six-layer recurrent block", 23, anchor="mm")
    label(draw, (1261, 812), "Passes through six ordinary layers", 23, anchor="mm")
    diamond(draw, 68, 891, 11, INK)
    label(draw, (95, 890), "Diamonds mark the training mean (left) and native single pass (right). Bars show 95% Wilson intervals there.", 23, anchor="lm")
    label(draw, (58, 933), "The training mean allows shallower and deeper draws. Dashed line = 10% chance accuracy. Pass counts double between ticks.", 22, color=MUTED, anchor="lm")
    page.save(out / "sibling-depth-curves.png")


def released(summary, out):
    page, draw = canvas((1700, 913), "Depth sweeps on Ouro and Huginn",
                        f"Accuracy among ten possible digits on the same {summary['n']} prompts. Each checkpoint uses its own trained block.")
    ouro = ["ouro14", "ouro26", "thinking14", "thinking26"]
    label(draw, (95, 210), "Ouro", size=36, bold=True)
    label(draw, (910, 210), "Huginn", size=36, bold=True)
    for i, (key, name) in enumerate(zip(ouro, ["1.4B", "2.6B", "1.4B Thinking", "2.6B Thinking"])):
        legend(draw, 96 + (i % 2) * 280, 290 + (i // 2) * 43, [(key, name)], 0)
    legend(draw, 910, 289, [("huginn", "Huginn-0125")], 200)
    curves(draw, (101, 412, 792, 737), summary["models"], ouro)
    curves(draw, (916, 412, 1607, 737), summary["models"], ["huginn"], ci=True)
    label(draw, (849, 807), "Passes through the model’s recurrent block", 25, anchor="mm")
    label(draw, (58, 862), "Diamonds mark Ouro’s final base-training budget of 4 and Huginn’s training mean of 32. Dashed line = 10% chance accuracy.", 24, color=MUTED)
    page.save(out / "released-depth-curves.png")


def by_task(summary, out):
    page, draw = canvas((1880, 1000), "Llama accuracy by task",
                        "Each panel uses the same prompts at every depth. The regular sibling reuses its six middle layers.")
    legend(draw, 95, 209, [(k, "Mean " + k[5:]) for k in LLAMAS] + [("regular", "Regular Llama")], 300)
    titles = {"arithmetic": "Last digit of a sum or difference", "lookup": "Digit assigned to a name",
              "sorting": "Digit at a rank after sorting", "indexing": "Digit at a position in the given list"}
    for i, category in enumerate(summary["categories"]):
        left, top = 103 + (i % 2) * 912, 316 + (i // 2) * 318
        label(draw, (left - 10, top - 48), titles[category], size=28, bold=True)
        curves(draw, (left, top, left + 757, top + 181), summary["models"], (*LLAMAS, "regular"),
               category=category, small=True)
    label(draw, (940, 891), "Passes through six layers", 24, anchor="mm")
    label(draw, (58, 939), "Diamonds mark the training mean for looped Llamas and one pass for the regular Llama. Dashed line = 10% chance accuracy.", 23, color=MUTED)
    page.save(out / "sibling-tasks.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.summary.read_text())
    lead(data, args.out)
    released(data, args.out)
    by_task(data, args.out)
