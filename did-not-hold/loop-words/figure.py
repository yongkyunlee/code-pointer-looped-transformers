"""Draw all figures from the locally recomputed W9 audit summary. Requires Pillow."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = "#FAFAF7"
WHITE = "#FFFFFF"
INK = "#162B34"
MUTED = "#4E646E"
RULE = "#CCD7D7"
DARK_TEAL = "#116864"
RUST = "#9A4929"
QUARTERS = ("q1", "q2", "q3", "q4")
NAMES = {"retro": "Recurrent Llama", "dense": "Regular Llama", "ouro": "Ouro-1.4B", "qwen": "Qwen2.5-1.5B"}
DEPTHS = {"retro": ("Loop 1", "Loop 2", "Loop 3", "Loop 4"),
          "dense": ("Layer 4", "Layer 8", "Layer 12", "Layer 16"),
          "ouro": ("Loop 1", "Loop 2", "Loop 3", "Loop 4"),
          "qwen": ("Layer 7", "Layer 14", "Layer 21", "Layer 28")}


@lru_cache(None)
def font(size, bold=False):
    names = ("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if bold else ("Arial.ttf", "DejaVuSans.ttf")
    for directory in ("/System/Library/Fonts/Supplemental", "/usr/share/fonts/truetype/dejavu"):
        for name in names:
            path = Path(directory) / name
            if path.exists():
                return ImageFont.truetype(str(path), size)
    raise RuntimeError("Install DejaVu Sans regular and bold or Arial regular and bold")


def write(draw, x, y, words, size, bold=False, color=INK, anchor="lt"):
    draw.text((x, y), words, fill=color, font=font(size, bold), anchor=anchor)


def word(label):
    if label == " ":
        return "[space]"
    return label.lstrip(" ").replace("\n", "↵").replace("\t", "⇥") or "[spaces]"


def cell_text(draw, x, y, txt, max_width, size=23, bold=False, color=INK):
    """Fit the complete token, including long byte escapes and punctuation tokens."""
    while size > 9 and font(size, bold).getlength(txt) > max_width - 8:
        size -= 1
    if font(size, bold).getlength(txt) > max_width - 8:
        raise ValueError(f"Token too wide to print: {txt!r}")
    write(draw, x, y, txt, size, bold, color, "mm")


def shade(p):
    start, end = (238, 245, 243), (20, 94, 87)
    return tuple(round(lo + p * (hi-lo)) for lo, hi in zip(start, end))


def grid(summary, out):
    width, height = 2432, 846
    draw_image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(draw_image)
    checkpoints = summary["models"]
    rec = [checkpoints["retro"][site]["tuned_final"]["mean"] for site in QUARTERS]
    reg = [checkpoints["dense"][site]["tuned_final"]["mean"] for site in QUARTERS]
    headline = (f"Recurrent Llama stayed at {min(rec)*100:.0f}–{max(rec):.0%} agreement. "
                f"Regular Llama rose from {reg[0]:.0%} to {reg[-1]:.0%}.")
    write(draw, 46, 28, headline, 50, True)
    write(draw, 48, 104, f"After each input token, the reader predicts the next token. The last column gives mean agreement with the full model across {summary['prompt_count']} equally weighted passages.",
          27, color=MUTED)
    panels = (("retro", 48), ("dense", 1250))
    elem_w, label_w, row_h = 106, 125, 66
    for model, left in panels:
        toks = summary["display"][model]["tokens"]
        if len(toks) != 8:
            raise ValueError("The registered illustration requires eight tokens")
        write(draw, left, 179, NAMES[model], 38, True)
        defs = "Same six layers at each loop  ·  Read before the four output layers" if model == "retro" else "Sixteen distinct layers  ·  Read after each group of four"
        write(draw, left, 230, defs, 24, color=MUTED)
        base = left + label_w
        write(draw, left, 305, "Input", 23, True)
        agg_left = base + 8*elem_w + 19
        agg_center = agg_left + 69
        draw.line((agg_left-9, 278, agg_left-9, 346+4*row_h), fill=RULE, width=2)
        write(draw, agg_center, 283, "All passages", 22, True, anchor="mt")
        write(draw, agg_center, 311, "% match", 20, color=MUTED, anchor="mt")
        for i, tok in enumerate(toks):
            cell_text(draw, base + (i+.5)*elem_w, 316, word(tok["label"]), elem_w, bold=True)
        for r, site in enumerate(QUARTERS):
            top = 346 + r * row_h
            write(draw, left, top+20, DEPTHS[model][r], 24, True)
            metric = checkpoints[model][site]["tuned_final"]["mean"]
            draw.rectangle((agg_left, top, agg_left+138, top+row_h-3), fill="#EFEFE8")
            write(draw, agg_center, top+row_h/2, f"{metric:.1%}", 28, True, anchor="mm")
            for i, token in enumerate(toks):
                patch = token["sites"][site]
                x = base + i * elem_w
                p = patch["prob"]
                draw.rectangle((x, top, x+elem_w-2, top+row_h-3), fill=shade(p))
                cell_text(draw, x+elem_w/2, top+row_h/2, word(patch["tuned_label"]), elem_w,
                          color=WHITE if p >= .62 else INK)
                if patch["tuned"] == token["final"]:
                    draw.rectangle((x+2, top+row_h-8, x+elem_w-4, top+row_h-4), fill=RUST)
        top = 346 + 4 * row_h + 10
        draw.line((left, top-5, base+8*elem_w-2, top-5), fill=RULE, width=2)
        write(draw, left, top+16, "Full model", 22, True)
        for i, tok in enumerate(toks):
            cell_text(draw, base+(i+.5)*elem_w, top+row_h/2, word(tok["final_label"]), elem_w, bold=True)
    draw.line((1215, 175, 1215, 686), fill=RULE, width=2)
    draw.line((48, 694, width-48, 694), fill=RULE, width=2)
    write(draw, 48, 717, "Preregistered comparison", 26, True)
    for model, x, label in (("retro", 483, "Loop 3"), ("dense", 974, "Layer 12")):
        entry = checkpoints[model]["q3"]["tuned_final"]
        lo, hi = entry["ci95"]
        write(draw, x, 718, f"{label}   {entry['mean']:.1%}  [{lo:.1%}, {hi:.1%}]", 26)
    gap = summary["contrasts"]["retro_minus_dense"]["q3"]["tuned_final"]
    lo, hi = gap["ci95"]
    diff = f"Looped minus regular   {gap['mean']*100:+.1f} points  [{lo*100:+.1f}, {hi*100:+.1f}]"
    write(draw, 1470, 718, diff.replace("-", "−"), 26, True)
    write(draw, 48, 802, "Top-token probability", 21, True)
    left = 286
    for i in range(120):
        draw.line((left+i, 799, left+i, 822), fill=shade(i/119))
    write(draw, 421, 801, "0–100% over the full vocabulary", 21)
    draw.rectangle((826, 812, 869, 816), fill=RUST)
    write(draw, 882, 801, "matches full model", 21)
    write(draw, 1178, 801, "Brackets show 95% intervals. Leading blanks hidden. Space-only tokens are labeled [space].",
          21, color=MUTED)
    draw_image.save(out)


def legend(draw, x, y, keys):
    for i, (label, color) in enumerate(keys):
        draw.line((x, y+11, x+36, y+11), fill=color, width=4)
        if i == 0:
            draw.ellipse((x+13, y+6, x+23, y+16), fill=color)
        else:
            draw.rectangle((x+14, y+7, x+22, y+15), fill=BG, outline=color, width=2)
        write(draw, x+48, y, label, 23)
        x += 67 + font(23).getlength(label)


def supporting(summary, out, geom):
    image = Image.new("RGB", (1670, 960), BG)
    d = ImageDraw.Draw(image)
    if geom:
        title = "Distance to the nearest input embedding"
        desc = "Distance is measured in units of the mean input-embedding length. Shorter distances place a state closer to a token."
        cols = ("drift", "identity_drift")
        labels = ("Vocabulary alignment", "Norm-matched identity")
        intervals = [summary["models"][m][s][c]["ci95"] for m in NAMES for s in QUARTERS for c in cols]
        low_tick = math.floor(10 * min(lo for lo, _ in intervals))
        high_tick = max(low_tick + 1, math.ceil(10 * max(hi for _, hi in intervals)))
        ymin, ymax = low_tick / 10, high_tick / 10
        ticks = [i / 10 for i in range(low_tick, high_tick + 1)]
    else:
        title = "Agreement with each model’s full next-token prediction"
        desc = "Both readers start from the same state. The raw reader scales its length and applies the output head directly."
        cols = ("tuned_final", "raw_final")
        labels = ("Trained reader", "Raw output head")
        ymin, ymax = 0, 1
        ticks = (0, .5, 1)
    write(d, 47, 28, title, 42, True)
    write(d, 48, 94, desc, 24, color=MUTED)
    colors = (DARK_TEAL, RUST)
    legend(d, 48, 146, list(zip(labels, colors)))
    for index, model in enumerate(NAMES):
        left = 49 + (index%2)*816
        top = 214 + (index//2)*339
        write(d, left, top, NAMES[model], 31, True)
        ax, ay = left+70, top+62
        plot_width, plot_height = 665, 192
        xvals = [ax+45 + j*(plot_width-90)/3 for j in range(4)]
        y = lambda v: ay + plot_height * (ymax - v) / (ymax - ymin)
        for tick in ticks:
            yy = y(tick)
            d.line((ax, yy, ax+plot_width, yy), fill=RULE, width=1)
            lab = f"{tick:.2f}" if geom else f"{tick:.0%}"
            write(d, ax-10, yy, lab, 19, color=MUTED, anchor="rm")
        for j, txt in enumerate(DEPTHS[model]):
            write(d, xvals[j], ay+plot_height+15, txt, 20, anchor="mt")
        for idx, col in enumerate(cols):
            rgb = colors[idx]
            points = []
            for x, site in zip(xvals, QUARTERS):
                entry = summary["models"][model][site][col]
                x += -3 if idx == 0 else 3
                a, b = map(y, entry["ci95"])
                d.line((x, a, x, b), fill=rgb, width=2)
                for edge in (a, b):
                    d.line((x-5, edge, x+5, edge), fill=rgb, width=2)
                points.append((x, y(entry["mean"])))
            d.line(points, fill=rgb, width=3)
            for x, yy in points:
                box = (x-6, yy-6, x+6, yy+6)
                if idx == 0:
                    d.ellipse(box, fill=rgb)
                else:
                    d.rectangle(box, fill=BG, outline=rgb, width=3)
    write(d, 49, 909, f"{summary['prompt_count']} passages, equally weighted. Bars show paired passage-bootstrap 95% intervals.",
          24, color=MUTED)
    image.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("outdir", type=Path)
    args = p.parse_args()
    stats = json.loads(args.summary.read_text())
    args.outdir.mkdir(parents=True, exist_ok=True)
    grid(stats, args.outdir / "word-grid.png")
    supporting(stats, args.outdir / "agreement.png", False)
    supporting(stats, args.outdir / "drift.png", True)


if __name__ == "__main__":
    main()
