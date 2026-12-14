"""Render the text panel and supporting plots from audit.py's verified summary."""
import argparse
from functools import lru_cache
import json
import math
import re
from pathlib import Path
import unicodedata

from PIL import Image, ImageDraw, ImageFont

DEPTHS = (1, 2, 8, 32, 128)
MODELS = ("llama4", "regular")
LABELS = {"llama4": "Looped Llama", "regular": "Regular Llama"}
MODEL_COLORS = {"llama4": "#14685d", "regular": "#4d5874"}
INK, MUTED, RULE, PAPER = "#152d34", "#465e63", "#ccd6d4", "#fbfaf6"
RIGHT, WRONG = "#155842", "#772d26"
W = 1600
PREVIEW = 24


@lru_cache(maxsize=None)
def font(size, style="regular"):
    mac = Path("/System/Library/Fonts/Supplemental")
    linux = Path("/usr/share/fonts/truetype/dejavu")
    families = {
        "regular": (mac / "Arial.ttf", linux / "DejaVuSans.ttf"),
        "bold": (mac / "Arial Bold.ttf", linux / "DejaVuSans-Bold.ttf"),
        "mono": (mac / "Andale Mono.ttf", linux / "DejaVuSansMono.ttf"),
        "unicode": (mac / "Arial Unicode.ttf", linux / "DejaVuSans.ttf"),
    }
    path = next((p for p in families[style] if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Install Arial/Andale Mono or DejaVu fonts to draw the figures.")
    return ImageFont.truetype(str(path), size)


def text(draw, pos, value, size=24, *, style="regular", color=INK, anchor="lt"):
    draw.text(pos, str(value), font=font(size, style), fill=color, anchor=anchor)


def line(draw, x, y, x2, y2, color=RULE, width=2):
    draw.line((x, y, x2, y2), fill=color, width=width)


def page(height, title, subtitle):
    image = Image.new("RGB", (W, height), PAPER)
    draw = ImageDraw.Draw(image)
    size = 51
    while font(size, "bold").getlength(title) > W - 84:
        size -= 1
    text(draw, (42, 31), title, size, style="bold")
    text(draw, (43, 102), subtitle, 28, color=MUTED)
    return image, draw


def short_output(value):
    chars = []
    for i, char in enumerate(value[:PREVIEW]):
        if char == " " and (i == 0 or value[i - 1].isspace()):
            chars.append("·")
        elif char in ("\n", "\r", "\t"):
            chars.append({"\n": "↵", "\r": "␍", "\t": "⇥"}[char])
        elif unicodedata.category(char).startswith("C"):
            chars.append(ascii(char)[1:-1])
        else:
            chars.append(char)
    return "".join(chars) + ("…" if len(value) > PREVIEW else "") if value else "∅"


@lru_cache(maxsize=2048)
def glyph(char):
    """Use a fallback for characters absent from the main monospace font."""
    for style in ("mono", "unicode"):
        f = font(23, style)
        bitmap = bytes(f.getmask(char))
        if char.isspace() or bitmap != bytes(f.getmask("\U0010ffff")):
            return char, f
    return ascii(char)[1:-1], font(23, "mono")


def output_lines(value, width):
    # Wrap only for display. A printed ellipsis marks the fixed character cutoff.
    lines, units, used = [], [], 0
    for chunk in re.findall(r"\s+|\S+", short_output(value)):
        word = []
        for char in chunk:
            rendered, f = glyph(char)
            word.extend((letter, f, f.getlength(letter)) for letter in rendered)
        word_width = sum(advance for _, _, advance in word)
        if units and not chunk.isspace() and used + word_width > width:
            lines.append(units)
            units, used = [], 0
        for unit in word:
            if units and used + unit[2] > width:
                lines.append(units)
                units, used = [], 0
            units.append(unit)
            used += unit[2]
    return lines + [units]


def flag(draw, x, y, ok, radius=12):
    color = RIGHT if ok else WRONG
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    if ok:
        draw.line([(x-6, y), (x-2, y+4), (x+6, y-5)], fill="#ffffff", width=3)
    else:
        line(draw, x-4, y-4, x+4, y+4, "#ffffff", 3)
        line(draw, x+4, y-4, x-4, y+4, "#ffffff", 3)


def point(summary, model, depth, metric="completion"):
    return summary["panels"]["sample"]["points"][model][str(depth)][metric]


def text_panel(summary, out):
    col, gap, left = 149, 26, 42
    starts = [left, left + 5 * col + gap]
    layouts = []
    for item in summary["display"]:
        cells = []
        for model in MODELS:
            for depth in DEPTHS:
                cell = item["cells"][model][str(depth)]
                cells.append((cell["correct"], output_lines(cell["completion"], col - 16)))
        row_height = 96 + max(2, max(len(wrapped) for _, wrapped in cells)) * 28
        layouts.append((item, cells, row_height))
    looped = point(summary, "llama4", 128)
    regular = point(summary, "regular", 128)
    title = (f"At 128 passes, looped Llama gets {looped['correct']} of {looped['n']} digits right. "
             f"Regular Llama gets {regular['correct']}.")
    image, draw = page(474 + sum(h for _, _, h in layouts), title,
                       "Each pass runs six middle layers. Each model writes up to eight tokens, choosing the most likely token each time.")
    for model, start in zip(MODELS, starts):
        color = MODEL_COLORS[model]
        text(draw, (start, 163), LABELS[model], 38, style="bold", color=color)
        sub = "Trained to repeat its layers · target mean of four passes" if model == "llama4" else "Ordinary layers · trained for a single pass"
        text(draw, (start, 214), sub, 24, color=MUTED)
        line(draw, start, 256, start + 5 * col - 3, 256, color, 4)
        for i, depth in enumerate(DEPTHS):
            count = "pass" if depth == 1 else "passes"
            text(draw, (start + i * col + col/2, 271), f"{depth} {count}", 23,
                 anchor="mt", style="bold")
    y = 316
    for item, cells, height in layouts:
        question = item["text"].replace("\n", r"\n").replace("\r", r"\r")
        prompt = f"{question}   •   Expected  {item['gold']}"
        size = 26
        while font(size, "bold").getlength(prompt) > W - 92 and size > 18:
            size -= 1
        if font(size, "bold").getlength(prompt) > W - 92:
            raise ValueError(f"Prompt {item['id']} needs a wider label.")
        text(draw, (left, y), prompt, size, style="bold")
        for k, (correct, wrapped) in enumerate(cells):
            x = starts[k // 5] + (k % 5) * col
            top = y + 42
            draw.rounded_rectangle((x, top, x + col - 4, y + height - 12),
                                   radius=5, fill="#e0eee7" if correct else "#f4e6df")
            flag(draw, x + 18, top + 16, correct, 10)
            for row, units in enumerate(wrapped):
                xpos = x + 7
                for char, f, advance in units:
                    draw.text((xpos, top + 54 + row * 28), char, font=f,
                              fill=INK, anchor="ls")
                    xpos += advance
        y += height
    line(draw, left, y, W-left, y)
    n = point(summary, "llama4", 1)["n"]
    text(draw, (left, y+15), f"Correct openings on all {n} sampled digit prompts", 24, style="bold")
    for model, start in zip(MODELS, starts):
        for i, depth in enumerate(DEPTHS):
            scored = point(summary, model, depth)
            text(draw, (start + i * col + col/2, y+53),
                 f"{scored['correct']}/{scored['n']}", 30, style="bold",
                 color=MODEL_COLORS[model], anchor="mt")
    flag(draw, left+10, y+115, True)
    text(draw, (left+32, y+115), "Correct opening", 22, anchor="lm")
    flag(draw, left+229, y+115, False)
    text(draw, (left+251, y+115), "Wrong or missing opening", 22, anchor="lm")
    text(draw, (left+548, y+115), "… clipped after 24 characters   · visible space   ↵ newline   ∅ empty",
         22, style="unicode", color=MUTED, anchor="lm")
    image.save(out / "completion-panel.png")


def score_curves(summary, out):
    n = point(summary, "llama4", 1)["n"]
    image, draw = page(868, "Writing the answer and ranking the digits",
                       f"Two scoring rules on the same {n} sampled digit prompts at each depth.")
    metrics = (("completion", "Opening of the generated text"), ("w4_digit", "Highest-ranked digit in W4"))
    colors = ("#147165", "#86531b")
    for j, (_, label) in enumerate(metrics):
        x = 57 + j * 633
        line(draw, x, 177, x+54, 177, colors[j], 4)
        if j:
            draw.rectangle((x+22, 170, x+36, 184), fill=PAPER, outline=colors[j], width=3)
        else:
            draw.ellipse((x+22, 170, x+36, 184), fill=colors[j])
        text(draw, (x+66, 177), label, 26, anchor="lm")
    for j, model in enumerate(MODELS):
        x0, width = 102+j*794, 628
        top, bottom = 318, 674
        text(draw, (x0, 234), LABELS[model], 36, style="bold", color=MODEL_COLORS[model])
        for pct in (0, 25, 50, 75, 100):
            y = bottom-(bottom-top)*pct/100
            line(draw, x0-11, y, x0+width+11, y)
            text(draw, (x0-17, y), f"{pct}%", 22, color=MUTED, anchor="rm")
        for depth in DEPTHS:
            x = x0 + width * math.log2(depth)/7
            text(draw, (x, bottom+19), depth, 23, anchor="mt")
        for k, (metric, _) in enumerate(metrics):
            c, coords = colors[k], []
            for depth in DEPTHS:
                p = point(summary, model, depth, metric)
                x = x0 + width*math.log2(depth)/7 + (-3 if k == 0 else 3)
                y, low, high = [bottom-(bottom-top)*p[key]/100 for key in ("pct", "lo", "hi")]
                line(draw, x, low, x, high, c, 2)
                for mark in (low, high):
                    line(draw, x-5, mark, x+5, mark, c, 2)
                coords.append((x, y))
            draw.line(coords, fill=c, width=4)
            for x, y in coords:
                shape = (x-7, y-7, x+7, y+7)
                if k:
                    draw.rectangle(shape, fill=PAPER, outline=c, width=3)
                else:
                    draw.ellipse(shape, fill=c)
    text(draw, (W//2, 744), "Passes through the six middle layers", 27, anchor="mt")
    text(draw, (43, 817), "Bars show 95% Wilson intervals across prompts. Pass counts are spaced on a logarithmic scale.",
         24, color=MUTED)
    image.save(out / "scoring-by-depth.png")


def seed_changes(summary, out):
    image, draw = page(835, "Changes in completion accuracy by prompt seed",
                       "Looped Llama’s change minus regular Llama’s change on the same digit prompts, in percentage points.")
    changes = summary["panels"]["sample"]["contrasts"]
    items = []
    extent = 25
    for name, title in (("1_to_8", "One to eight passes"), ("8_to_128", "Eight to 128 passes")):
        v = changes[name]["completion"]["interaction"]
        rows = [(f"Seed {s}", v["seeds"][s]) for s in sorted(v["seeds"], key=int)] + [("Pooled", v)]
        extent = max(extent, max(max(abs(row["lo"]), abs(row["hi"])) for _, row in rows))
        items.append((title, rows))
    # Interactions can exceed 100 pp; draw a common symmetric axis for the panels.
    step = 25 if extent <= 100 else 50
    limit = max(step, math.ceil(extent / step) * step)
    for k, (title, rows) in enumerate(items):
        start = 44 + 785*k
        left, right = start + 126, start + 628
        transform = lambda pp: (left+right)/2 + pp * (right-left)/(2*limit)
        text(draw, (start, 191), title, 35, style="bold")
        for tick in range(-limit, limit+1, step):
            x = transform(tick)
            line(draw, x, 263, x, 608, MUTED if tick == 0 else RULE, 3 if tick == 0 else 1)
            text(draw, (x, 626), f"{tick:+d}" if tick else "0", 21, anchor="mt", color=MUTED)
        for i, (label, row) in enumerate(rows):
            bottom = i == len(rows)-1
            y = 286 + 70*i + (18 if bottom else 0)
            if bottom:
                line(draw, start, y-43, start + 716, y-43)
            text(draw, (start, y), label, 23, style="bold" if bottom else "regular", anchor="lm")
            c = MODEL_COLORS["llama4"] if bottom else MUTED
            x, lo, hi = [transform(row[key]) for key in ("delta_pp", "lo", "hi")]
            line(draw, lo, y, hi, y, c, 4)
            for end in (lo, hi):
                line(draw, end, y-7, end, y+7, c, 2)
            if bottom:
                draw.polygon([(x,y-10),(x+10,y),(x,y+10),(x-10,y)], fill=c)
            else:
                draw.ellipse((x-6,y-6,x+6,y+6), fill=c)
            text(draw, (start+727, y), f"{row['delta_pp']:+.1f}", 22,
                 style="bold" if bottom else "regular", anchor="rm")
    text(draw, (W//2, 702), "Negative values favor the regular model’s change. Positive values favor the looped model’s change.",
         26, anchor="mt")
    text(draw, (43, 778), "Bars show paired 95% bootstrap intervals across prompts. The seeds identify prompt sets.",
         24, color=MUTED)
    image.save(out / "paired-changes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = json.loads(args.summary.read_text())
    text_panel(data, args.out)
    score_curves(data, args.out)
    seed_changes(data, args.out)


if __name__ == "__main__":
    main()
