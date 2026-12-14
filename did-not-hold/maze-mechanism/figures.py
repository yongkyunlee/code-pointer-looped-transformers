"""Plot held-out mechanism measurements from a downloaded zip or extracted run."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageColor

import cone_audit
import probes_audit
from frontier_frames import BACKGROUND, INK, MUTED, font

HERE = Path(__file__).resolve().parent
ARMS = (("tied", "Looped"), ("untied", "Regular"))
LINE = "#BAC5C5"
TEAL = "#087568"
RUST = "#A94A22"
BLUE = "#284962"


def label(draw, xy, text, size=19, bold=False, color=INK, anchor="lt"):
    draw.text(xy, text, font=font(size, bold), fill=color, anchor=anchor)


def blend(lo, hi, t):
    a, b = ImageColor.getrgb(lo), ImageColor.getrgb(hi)
    return tuple(round(x + (y-x)*t) for x, y in zip(a, b))


def accuracy_color(v):
    if v < .5:
        return blend("#AD542D", "#F6F3EA", 2*v)
    return blend("#F6F3EA", "#006859", 2*v-1)


def plot_matrices(probes, out):
    by_run = probes["m2_matrices_and_m3_counts"]
    image = Image.new("RGB", (1140, 788), BACKGROUND)
    draw = ImageDraw.Draw(image)
    label(draw, (40, 32), "Reading the same cells at different depths", 38, True)
    label(draw, (40, 91), "The probe predicts whether a floor cell is within four moves of the start.", 23)
    label(draw, (40, 127), "Rows give the depth where the probe was fit. Columns give the depth where it was tested.", 21, color=MUTED)
    cell, y0 = 48, 274
    for (kind, title), x0 in zip(ARMS, (123, 670)):
        mats = [row["fixed4.trained.matched"] for key, row in by_run.items() if key.endswith("-"+kind)]
        matrix = np.mean(mats, axis=0)
        label(draw, (x0+4*cell, 186), title, 28, True, anchor="mt")
        label(draw, (x0-10, y0-30), "Fit ↓", 17, color=MUTED, anchor="rt")
        for j in range(8):
            label(draw, (x0+(j+.5)*cell, y0-28), str(j+1), 18, anchor="mt")
            label(draw, (x0-16, y0+(j+.5)*cell), str(j+1), 18, anchor="rm")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                x, y = x0+j*cell, y0+i*cell
                color = accuracy_color(float(value))
                draw.rectangle((x, y, x+cell-1, y+cell-1), fill=color)
                ink = "white" if .2126*color[0]+.7152*color[1]+.0722*color[2] < 124 else INK
                label(draw, (x+cell/2, y+cell/2), f"{value:.0%}"[:-1], 18,
                      color=ink, anchor="mm")
                if j == 7 and i in (1, 7):
                    draw.rectangle((x+1, y+1, x+cell-2, y+cell-2), outline=INK, width=3)
        label(draw, (x0+4*cell, 680), f"Fit at 2 → test at 8   {matrix[1,7]:.1%}     |     Refit at 8   {matrix[7,7]:.1%}",
              19, True, anchor="mt")
    seeds = len(by_run)//2
    draw.line((40,728,1100,728), fill=LINE)
    label(draw, (40,749), f"Balanced accuracy (%) averaged over held-out boards and {seeds} training seeds. Chance is 50%.",
          19, color=MUTED)
    image.save(out / "probe-transfer.png")


def chart(draw, rect, rows, horizon, kind, metric, upper, threshold):
    x0, y0, x1, y1 = rect
    def px(t):
        return x0 + (t-1)*(x1-x0)/(horizon-1)
    def py(v):
        return y1 - v*(y1-y0)/upper
    for v in np.linspace(0, upper, 5):
        y = py(v)
        draw.line((x0, y, x1, y), fill=LINE)
        label(draw, (x0-10, y), f"{v:.0%}", 17, color=MUTED, anchor="rm")
    if threshold:
        y = py(.05)
        for x in range(x0, x1, 12):
            draw.line((x, y, min(x+6,x1), y), fill=RUST, width=2)
    ts = list(range(1, horizon+1))
    stats = [rows[f"pair{t}_{metric}"][kind] for t in ts]
    band = [(px(t), py(s["ci95"][1])) for t,s in zip(ts, stats)]
    band += [(px(t), py(s["ci95"][0])) for t,s in reversed(list(zip(ts, stats)))]
    line, fill = (TEAL, "#BFDAD4") if kind == "tied" else (BLUE, "#C7D6DF")
    draw.polygon(band, fill=fill)
    xy = [(px(t),py(s["mean"])) for t,s in zip(ts, stats)]
    draw.line(xy, fill=line, width=4)
    for x,y in xy:
        draw.ellipse((x-4,y-4,x+4,y+4), fill=line)
    for t in (1,2,3,4) if horizon == 4 else (1,4,8,12,16):
        label(draw, (px(t), y1+10), str(t), 17, color=MUTED, anchor="mt")


def ceil_axis(maximum, step):
    return max(step, math.ceil(maximum / step)*step)


def plot_stop(summary, out):
    rows = summary["stop"]["overall"]
    image = Image.new("RGB", (1130,850), BACKGROUND)
    draw = ImageDraw.Draw(image)
    label(draw, (40,30), "Hidden-state change and exact paths", 38, True)
    label(draw, (40,86), "Each point follows two more block calls on the same 17 × 17 mazes.", 23)
    label(draw, (40,122), "The regular model ends after four pairs. The looped model can continue through sixteen.", 21, color=MUTED)
    for (kind, title), x0, x1, horizon in zip(ARMS, (102, 656), (506, 1060), (16, 4)):
        label(draw, ((x0+x1)/2,180), title, 28, True, anchor="mt")
        for metric, top, bottom, name, step in (("relative_change",300,454,"Mean relative change",1.0),
                                               ("exact",563,706,"Exact paths",.2)):
            peak = max(arm["ci95"][1] for k, vals in rows.items()
                       if k.startswith("pair") and k.endswith("_"+metric)
                       for key, arm in vals.items() if key in ("tied","untied"))
            upper = ceil_axis(max(peak, .05), step)
            label(draw, (x0,top-52), name, 21, True)
            chart(draw, (x0,top,x1,bottom), rows, horizon, kind, metric, upper, metric=="relative_change")
        label(draw, ((x0+x1)/2,752), "Two-block updates", 18, anchor="mt")
    draw.line((40,790,1090,790), fill=LINE)
    label(draw, (40,810), "Bands show 95% board-bootstrap intervals. The dashed line marks the 5% per-board stopping threshold.", 20, color=MUTED)
    image.save(out / "state-change.png")


def plot_cone(root, out):
    # Preselected first fixture. Normalize every seed's off-site displacement before averaging.
    samples = {}
    site = None
    for path in sorted(root.rglob("cone.jsonl")):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row["board"] != 0 or row["lag"] not in (1,2,4):
                    continue
                y,x = row["source"]
                if site is not None and site != (y,x):
                    raise ValueError("Patch location differs between jobs")
                site = (y,x)
                delta = np.array(row["l2"], dtype=float)
                delta[y,x] = 0
                if delta.sum() > 0:
                    delta /= delta.sum()
                samples.setdefault((row["kind"],row["lag"]), []).append(delta)
    image = Image.new("RGB", (840, 910), BACKGROUND)
    draw = ImageDraw.Draw(image)
    label(draw, (35,25), "Change after patching one cell", 38, True)
    label(draw, (35,83), "One shortcut cell receives its hidden state from the same maze with a wall.", 20)
    label(draw, (35,118), "Darker cells receive a larger share of the change outside the patched cell.", 20, color=MUTED)
    for (kind, title), x0 in zip(ARMS, (218,526)):
        label(draw, (x0+102,164), title, 26, True, anchor="mt")
        for lag, y0 in zip((1,2,4), (209,421,633)):
            arr = np.mean(samples[kind, lag], axis=0)
            if kind == "tied":
                label(draw, (35,y0+95), f"+{lag} block"+("s" if lag>1 else ""), 22, True)
            for r,c in np.ndindex(arr.shape):
                x,y = x0+12*c, y0+12*r
                v = float(arr[r,c])
                # Shared log scale; clip at 0.01% and 10% of the off-site sum.
                t = np.clip((math.log10(max(1e-4,v))+4)/3, 0, 1)
                draw.rectangle((x,y,x+11,y+11), fill=blend("#EFF2EF", TEAL, t))
                if (r,c)==site:
                    draw.rectangle((x+2,y+2,x+9,y+9), outline=INK, width=2)
    draw.line((35,850,805,850), fill=LINE)
    label(draw, (35,868), "Fixture 0, averaged over seeds. Square = patch. Shared log scale from 0.01% to 10%.", 17, color=MUTED)
    image.save(out / "wall-influence.png")


def render(root, out):
    out.mkdir(exist_ok=True, parents=True)
    plot_matrices(probes_audit.summarize(root), out)
    plot_stop(cone_audit.summarize(root), out)
    plot_cone(root, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if args.input.is_dir():
        render(args.input, args.out)
    else:
        with tempfile.TemporaryDirectory() as tmp, ZipFile(args.input) as zipfile:
            root = Path(tmp)
            for i, member in enumerate(zipfile.infolist()):
                name = Path(member.filename).name
                if name in ("probes.npz","cone.jsonl","stop.jsonl"):
                    dest = root / str(i) / name
                    dest.parent.mkdir()
                    with dest.open("wb") as f, zipfile.open(member) as source:
                        shutil.copyfileobj(source, f)
            render(root, args.out)
