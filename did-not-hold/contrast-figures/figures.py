"""Draw the two newsletter figures. Coordinates are in logical pixels."""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAPER, INK, MUTED = "#fffdf8", "#172a31", "#435860"
RULE, TRACK = "#c7cfcc", "#e1e5e0"
TEAL, PLUM = "#006c63", "#804263"
W, SCALE, PAD = 980, 2, 38


@lru_cache(maxsize=None)
def font(size, bold):
    variants = ("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if bold else ("Arial.ttf", "DejaVuSans.ttf")
    for name in variants:
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            continue
    return ImageFont.load_default(size * SCALE)


class Canvas:
    def __init__(self, height):
        self.img = Image.new("RGB", (W * SCALE, height * SCALE), PAPER)
        self.draw = ImageDraw.Draw(self.img)

    def text(self, x, y, s, size, color=INK, *, bold=False, anchor="lt"):
        self.draw.text((x * SCALE, y * SCALE), s, font=font(size, bold), fill=color, anchor=anchor)

    def rect(self, x, y, w, h, color):
        if w > 0 and h > 0:
            self.draw.rectangle((x * SCALE, y * SCALE, (x + w) * SCALE - 1, (y + h) * SCALE - 1),
                                fill=color)

    def dot(self, cx, cy, radius, color, filled=True):
        bounds = tuple(v * SCALE for v in (cx-radius, cy-radius, cx+radius, cy+radius))
        self.draw.ellipse(bounds, outline=color, fill=color if filled else PAPER, width=2 * SCALE)

    def line(self, x1, y1, x2, y2, color=RULE, width=1):
        self.draw.line(tuple(v * SCALE for v in (x1, y1, x2, y2)), fill=color, width=width*SCALE)

    def section(self, y, name, detail):
        self.line(PAD, y, W-PAD, y)
        self.text(PAD, y+13, name, 27, bold=True)
        self.text(W-PAD, y+18, detail, 20, MUTED, anchor="rt")

    def save(self, path: Path):
        self.img.save(path, optimize=True)


def draw_depth(data, path):
    maze, lang = data["maze"], data["language"]
    c = Canvas(800)
    c.text(PAD, 29, "The looped models lost less at greater depth", 39, bold=True)
    c.text(PAD, 84, "Scores at the trained depth and after extra passes at test time", 23, MUTED)
    c.section(136, "Maze path overlap", f"Mean path F1  ·  {maze['seeds']} training seeds")
    for x, key, label, color, unit in [
        (PAD, "looped", "Looped maze model", TEAL, "loops"),
        (504, "regular", "Regular maze model", PLUM, "blocks"),
    ]:
        m = maze[key]
        c.text(x, 203, label, 26, color, bold=True)
        for y, endpoint in [(248, "native"), (311, "extended")]:
            c.text(x, y, f"{m[endpoint + '_depth']} {unit}", 22)
            c.text(x+430, y, f"{m[endpoint]:.3f}", 24, bold=True, anchor="rt")
            c.rect(x, y+29, 430, 12, TRACK)
            c.rect(x, y+29, 430*m[endpoint], 12, color)
        c.text(x, 372, f"{m['delta']:+.3f} F1".replace("-", "−"), 28, color, bold=True)

    c.section(426, "Short-answer prompts", "Filled dot = correct answer on that prompt")
    for x, key, label, color in [
        (PAD, "ouro", "Ouro  ·  looped", TEAL),
        (504, "qwen", "Qwen  ·  regular", PLUM),
    ]:
        m = lang[key]
        c.text(x, 490, label, 26, color, bold=True)
        for y, endpoint in [(537, "native"), (611, "extended")]:
            depth = m[endpoint + "_depth"]
            unit = "loops" if key == "ouro" else ("pass through middle layers" if depth == 1 else "passes through middle layers")
            c.text(x, y, f"{depth} {unit}", 22)
            c.text(x+430, y, f"{m[endpoint + '_correct']} / {lang['n_prompts']}", 24, bold=True, anchor="rt")
            rows = lang["prompt_rows"]
            for i, row in enumerate(rows):
                cx = x + 9 + 412*i/(len(rows)-1)
                c.dot(cx, y+40, 7.2, color, row[key + "_" + endpoint])
    c.line(PAD, 689, W-PAD, 689)
    layer = maze["regular"]["repeated_layer"]
    middle = lang["qwen"]["middle_layers"]
    c.text(PAD, 710, "The regular models had never trained with layer repetition.", 23, bold=True)
    c.text(PAD, 749, f"The regular maze model repeated layer {layer}. Qwen repeated its middle {middle} layers.", 22, MUTED)
    c.save(path)


def draw_readouts(data, path):
    c = Canvas(663)
    c.text(PAD, 29, "The looped models often kept their early prediction", 36, bold=True)
    c.text(PAD, 82, "Share of positions where a model’s early and full-depth next-token predictions agreed", 22, MUTED)
    c.text(PAD, 113, f"Mean across {data['passages']} held-out passages", 21, MUTED)
    # Every bar shares the same 0–100% vertical scale. The Llama siblings are adjacent.
    base, span = 446, 222
    for tick in (0, 50, 100):
        y = base - span*tick/100
        c.text(89, y, f"{tick}%", 17, MUTED, anchor="rm")
        c.line(99, y, W-PAD, y)
    c.text(305, 159, "Llama siblings", 28, bold=True, anchor="mt")
    c.text(741, 159, "Ouro and Qwen", 28, bold=True, anchor="mt")
    c.line(514, 157, 514, 514)
    for key, cx, name in (("retro", 208, "Recurrent Llama"), ("dense", 403, "Regular Llama"),
                          ("ouro", 639, "Ouro · looped"), ("qwen", 843, "Qwen · regular")):
        model = data["models"][key]
        color = TEAL if model["architecture"] == "Looped" else PLUM
        amount = model["agreement"]
        height = span * amount
        c.rect(cx-46, base-height, 92, height, color)
        c.text(cx, base-height-11, f"{amount:.1%}", 33, color, bold=True, anchor="mb")
        c.text(cx, 461, name, 22, bold=True, anchor="mt")
        unit = model["unit"].capitalize()
        c.text(cx, 494, f"{unit} {model['depth']} of {model['final_depth']}", 20, MUTED, anchor="mt")
    c.line(PAD, 540, W-PAD, 540)
    c.text(PAD, 561, "The architectures use different intermediate readouts.", 23, bold=True)
    c.text(PAD, 599, "Ouro trains an output loss at every loop. Recurrent Llama runs its final blocks.", 21, MUTED)
    c.text(PAD, 629, "The regular models skip their remaining layers and apply the output head.", 21, MUTED)
    c.save(path)
