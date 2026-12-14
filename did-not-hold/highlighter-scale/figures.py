"""Draw the preregistered highlighter from downloaded raw rows and the audit JSON."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from audit import CATEGORIES, gate_loop, read_archive, settle

INK = "#192831"
MUTED = "#425761"
PAPER = "#FAFAF7"
RULE = "#C4CDC8"
# Increasing lightness contrast gives each successive loop a stronger fill.
LOOPS = (("#E5F0DF", INK), ("#B4D2A8", INK), ("#719B81", "#101F1B"), ("#365F55", "#FFFFFF"))
FIXED = ("#DEE3EB", "#243346")
CUT = 90
WIDTH = 1780
LEFT = 46
GUTTER = 30
COL_WIDTH = (WIDTH - 2 * LEFT - 2 * GUTTER) // 3
X = [LEFT + i * (COL_WIDTH + GUTTER) for i in range(3)]
LINE = 39
LABELS = {"prose": "Fiction", "code": "C code", "arithmetic": "Arithmetic", "lookup": "Lookup"}


@lru_cache(None)
def font(size, kind="regular"):
    choices = {
        "regular": ("Arial.ttf", "DejaVuSans.ttf"),
        "bold": ("Arial Bold.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("Andale Mono.ttf", "DejaVuSansMono.ttf"),
    }
    for directory in (Path("/System/Library/Fonts/Supplemental"),
                      Path("/usr/share/fonts/truetype/dejavu")):
        for name in choices[kind]:
            if (directory / name).is_file():
                return ImageFont.truetype(str(directory / name), size)
    raise RuntimeError("Install the DejaVu Sans and DejaVu Sans Mono fonts to render the highlighter.")


def wraps(text, columns):
    """Wrap the same original character ranges in all panels; retain spaces and newlines."""
    end = min(CUT, len(text))
    lines = []
    a = 0
    while a < end:
        newline = text.find("\n", a, end)
        limit = end if newline == -1 else newline
        b = min(limit, a + columns)
        if b < limit:
            # Prefer wrapping *after* a blank. If no boundary fits, split the token.
            space = text.rfind(" ", a + 1, b)
            if space >= a:
                b = space + 1
        lines.append((a, b))
        a = b + int(b == newline)
    return lines


def paint_line(draw, x, y, row, start, end, colors):
    """Background rectangles use the model's offsets. The glyphs use the shared text."""
    f = font(29, "mono")
    cw = f.getlength("M")
    text = row["text"]
    for token, (fill, color) in zip(row["tokens"], colors):
        a = max(start, token["start"])
        b = min(end, token["end"])
        if b <= a:
            continue
        left = round(x + (a - start) * cw)
        right = round(x + (b - start) * cw)
        # Leave a one-pixel seam between neighboring tokens, including equal fills.
        draw.rectangle((left, y + 1, right - 1, y + LINE - 3), fill=fill)
        draw.text((left, y + 30), text[a:b], font=f, fill=color, anchor="ls")


def plot(corpus, models, stats, dest):
    ouro_info, ouro = models["ouro"]
    _, dense = models["dense"]
    by_id = {r["id"]: r for r in dense}
    selected = []
    f = font(29, "mono")
    columns = int(COL_WIDTH / f.getlength("M")) - 1
    for cat in CATEGORIES:
        ids = [r["id"] for r in corpus if r["split"] == "test" and r["category"] == cat]
        rid = min(ids)
        assert rid == f"test-101-{cat}-00", rid
        row = next(r for r in ouro if r["id"] == rid)
        sibling = by_id[rid]
        assert row["text"] == sibling["text"] and sibling["executed_blocks"] == [16]
        assert row["executed_blocks"] == [96]
        lines = wraps(row["text"], columns)
        selected.append((cat, row, sibling, lines, len(ids)))
    assert len(selected) == 4
    panels_start = 323
    heights = [65 + len(lines) * LINE + 21 for _, _, _, lines, _ in selected]
    footer_y = panels_start + sum(heights) + 17
    canvas = Image.new("RGB", (WIDTH, footer_y + 142), PAPER)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, kind="regular", fill=INK):
        draw.text((x, y), text, font=font(size, kind), fill=fill, anchor="lt")

    label(LEFT, 35, "Next-token predictions across four loops", 53, "bold")
    label(LEFT, 108, "Color marks the prediction immediately after each token. All tokens ran the full model.", 31, fill=MUTED)
    label(LEFT, 176, "Ouro loop", 27, "bold")
    x = LEFT + 155
    for i, (fill, color) in enumerate(LOOPS, 1):
        draw.rounded_rectangle((x, 165, x + 61, 207), radius=6, fill=fill)
        draw.text((x + 30, 185), str(i), anchor="mm", font=font(27, "bold"), fill=color)
        x += 72
    tau = stats["models"]["ouro"]["gate"]["selected"]
    label(LEFT, 239, "Looped  /  Ouro-1.4B", 36, "bold")
    label(X[2], 239, "Regular  /  Llama-3.2", 36, "bold")
    draw.line((LEFT, 283, X[1] + COL_WIDTH, 283), fill=LOOPS[-1][0], width=3)
    draw.line((X[2], 283, WIDTH-LEFT, 283), fill="#8793A1", width=3)
    label(LEFT, 295, "Prediction settled", 27, "bold")
    label(X[1], 295, f"Gate would stop  (τ = {tau:g})", 27, "bold")
    label(X[2], 295, "16 blocks executed", 27, "bold")

    y = panels_start
    for i, (cat, row, sibling, lines, n) in enumerate(selected):
        label(LEFT, y+24, LABELS[cat], 27, "bold")
        m = stats["models"]["ouro"]["category"][cat]
        lo, hi = m["ci95"]
        context = f'Mean settle loop {m["value"]:.2f}  ·  95% CI {lo:.2f}–{hi:.2f}  ·  {n} test passages'
        draw.text((WIDTH-LEFT, y+24), context, font=font(24), fill=MUTED, anchor="rt")
        settle_colors = [LOOPS[settle(t, ouro_info["depths"]) - 1] for t in row["tokens"]]
        gate_colors = [LOOPS[gate_loop(t, tau) - 1] for t in row["tokens"]]
        for j, (a, b) in enumerate(lines):
            top = y + 65 + LINE * j
            paint_line(draw, X[0], top, row, a, b, settle_colors)
            paint_line(draw, X[1], top, row, a, b, gate_colors)
            paint_line(draw, X[2], top, sibling, a, b, [FIXED] * len(sibling["tokens"]))
            if b == CUT and len(row["text"]) > CUT:
                for x in X:
                    draw.text((x + (b-a)*f.getlength("M"), top+30), "…", font=f, fill=MUTED, anchor="ls")
        y += heights[i]
        draw.line((LEFT, y, WIDTH-LEFT, y), fill=RULE, width=2)

    label(LEFT, footer_y, "Settled", 25, "bold")
    label(LEFT + 105, footer_y, "The top token matches loop four and the distribution stays within 0.15 total variation through loop four.", 25)
    label(LEFT, footer_y+40, "Gate", 25, "bold")
    label(LEFT + 105, footer_y+40, "The first loop whose cumulative exit probability reaches the threshold selected on separate calibration passages.", 25)
    label(LEFT, footer_y+90, "First test passage by ID in each category, up to 90 characters. Regular Llama uses its own tokenizer.", 24, fill=MUTED)
    canvas.save(dest)


def plot_budgets(stats, dest):
    """Show accuracy only at depths that each checkpoint actually executed."""
    recurrent = stats["models"]["retro"]
    regular = stats["models"]["dense"]
    lanes = [recurrent["lane"][str(d)] for d in range(1, 5)]
    regular_lane = regular["lane"]["16"]
    actual = [k["executed_blocks"] for k in lanes]
    assert actual == [14, 20, 26, 32] and regular_lane["executed_blocks"] == 16
    color_rec, color_reg = "#286954", "#B34E25"
    canvas = Image.new("RGB", (1570, 960), PAPER)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, kind="regular", fill=INK, anchor="lt"):
        draw.text((x, y), text, font=font(size, kind), fill=fill, anchor=anchor)

    def marker(x, y, color, diamond=False):
        if diamond:
            draw.polygon([(x,y-11), (x+11,y), (x,y+11), (x-11,y)], fill=color)
        else:
            draw.ellipse((x-9,y-9,x+9,y+9), fill=color)

    label(49, 38, "Next-digit accuracy at fixed Llama depths", 52, "bold")
    label(51, 110, "The next token must be the bare answer digit. A space counts as an incorrect prediction.", 26)
    marker(66, 185, color_rec)
    label(88, 170, "Recurrent Llama, one to four loops", 27, "bold", color_rec)
    marker(631, 185, color_reg, True)
    label(654, 170, "Regular Llama", 27, "bold", color_reg)
    label(1517, 172, "Whiskers show 95% bootstrap intervals", 24, fill=MUTED, anchor="rt")
    y0, y1 = 320, 655

    def yp(fraction):
        return round(y1 - (y1 - y0) * fraction)

    for panel, task in enumerate(("arithmetic", "lookup")):
        left = 117 + 756 * panel
        right = left + 609
        xp = lambda cost: round(left + (cost-13)/20 * (right-left))
        label(left, 244, LABELS[task], 37, "bold")
        n = recurrent["answer"][task]["total"]
        label(right, 255, f"{n} test passages", 24, fill=MUTED, anchor="rt")
        for tick in (0, .25, .5, .75, 1):
            y = yp(tick)
            draw.line((left, y, right, y), fill=RULE, width=2)
            label(left-14, y, f"{tick:.0%}", 23, fill=MUTED, anchor="rm")
        points = []
        for lane in lanes:
            metric = lane["accuracy_by_task"][task]
            points.append((xp(lane["executed_blocks"]), yp(metric["value"])))
        draw.line(points, fill=color_rec, width=4)
        for lane, is_regular in [(l, False) for l in lanes] + [(regular_lane, True)]:
            cost = lane["executed_blocks"]
            metric = lane["accuracy_by_task"][task]
            lo, hi = metric["ci95"]
            x, y = xp(cost), yp(metric["value"])
            color = color_reg if is_regular else color_rec
            draw.line((x, yp(lo), x, yp(hi)), fill=color, width=4)
            for by in (yp(lo), yp(hi)):
                draw.line((x-8, by, x+8, by), fill=color, width=3)
            marker(x, y, color, is_regular)
            label(x, y1+19, str(cost), 26, "bold", color, anchor="mt")
    label(784, 719, "Decoder blocks executed per token", 28, "bold", anchor="mt")
    draw.line((51, 780, 1519, 780), fill=RULE, width=2)
    hs = recurrent["hindsight_blocks"]["token_mean"]
    low, high = hs["ci95"]
    label(51, 807, "Retrospective estimate", 28, "bold")
    label(51, 853, f'Across all test tokens, the recurrent model settled at {hs["value"]:.2f} blocks per token on average (95% CI {low:.2f}–{high:.2f}).', 26)
    label(51, 900, "The estimate counts eight fixed blocks plus six per settled loop. The plots show the accuracy of the fixed-depth runs.", 25, fill=MUTED)
    canvas.save(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("audit_json", type=Path)
    parser.add_argument("png", type=Path)
    parser.add_argument("--budgets", type=Path, help="Also render the measured Llama block budgets and answer accuracy")
    args = parser.parse_args()
    corpus, models, _, hashes = read_archive(args.archive)
    stats = json.loads(args.audit_json.read_text())
    if stats["source_hashes"] != hashes:
        raise ValueError("Audit summary and archive have different sources")
    plot(corpus, models, stats, args.png)
    if args.budgets:
        plot_budgets(stats, args.budgets)
