"""Render the registered item display, complete HTML atlas, and supporting charts.

Run audit.py and lookup_audit.py first. Requires Pillow. All figures read local audit products.
"""
import argparse
import csv
import html
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from audit import DEPTHS, MODELS, ROOT, SEEDS, TASKS

PAPER = "#faf9f5"
INK = "#1c292b"
MUTED = "#46565b"
LINE = "#c5ceca"
CORRECT = "#b5dfc5"
WRONG = "#f4dfd1"
RIGHT_INK = "#08472c"
WRONG_INK = "#6d3319"
COLORS = ("#15785e", "#b15326", "#6d57a2", "#306891")
TITLES = dict(ouro="Ouro 1.4B", ouro26="Ouro 2.6B", retro="Recurrent Llama", dense="Regular Llama")
CATEGORIES = dict(arithmetic="Arithmetic", lookup="Lookup", counting="Counting", ordering="Ordering")
WIDTH = 1900


@lru_cache(None)
def font(size, bold=False):
    choices = (("/System/Library/Fonts/Supplemental", "Arial Bold.ttf" if bold else "Arial.ttf"),
               ("/usr/share/fonts/truetype/dejavu", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    for folder, name in choices:
        f = Path(folder) / name
        if f.exists():
            return ImageFont.truetype(str(f), size)
    raise RuntimeError("Install Arial or DejaVu Sans to render charts")


def label(draw, x, y, value, size=24, color=INK, bold=False, anchor="la"):
    draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor=anchor)


def wrap(text, width, size):
    lines = [""]
    for word in text.split():
        candidate = (lines[-1] + " " + word).strip()
        if lines[-1] and font(size).getlength(candidate) > width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def load(folder, inputs):
    with (inputs / "items.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    corpus = [json.loads(line) for line in (folder / "corpus.jsonl").read_text().splitlines()]
    by_key = {(r["id"], r["model"], int(r["depth"])): r for r in rows}
    return corpus, by_key, json.loads((inputs / "summary.json").read_text())


def question(case):
    p = case["prompt"]
    if case["category"] == "arithmetic":
        return "Last digit of " + p.rsplit("Last digit of ", 1)[1].removesuffix(" =")
    if case["category"] == "lookup":
        states, ask = p.split(". Follow names to a digit. Value of ")
        return states + ". Value of " + ask.removesuffix("=") + "?"
    if case["category"] == "counting":
        return p.replace("Colors: ", "").replace(". Number of ", ". Count ").removesuffix(" =") + "."
    digits = p.split("Digits: ")[1].split(".")[0]
    rank = p.split("position ")[1].split(" ")[0]
    return f"Position {rank} after sorting {digits} from smallest to largest."


def main_image(corpus, rows, dest):
    selected = [min((c for c in corpus if c["category"] == t), key=lambda c: c["id"]) for t in TASKS]
    reversal = next(c for c in corpus if c["id"] == "test-303-ordering-06")
    left, first, col, gap, row_top, row_h = 50, 443, 344, 12, 320, 128
    xs = [first + (col + gap) * j for j in range(4)]
    im = Image.new("RGB", (WIDTH, 1278), PAPER)
    dr = ImageDraw.Draw(im)
    label(dr, left, 28, "Answers across loops and regular layers", 55, bold=True)
    label(dr, left, 105, "The first four questions were chosen before the run. Each cell shows the first complete leading integer.", 30)
    for x, color, tag, txt in ((left, CORRECT, "+", "became correct"), (365, WRONG, "−", "became wrong")):
        dr.rounded_rectangle((x, 165, x+44, 202), radius=5, fill=color)
        label(dr, x+22, 183, tag, 28, bold=True, anchor="mm")
        label(dr, x+58, 168, txt, 25)
    label(dr, 680, 168, "Green = correct     Peach = wrong     Ø = no complete leading integer", 25, MUTED)
    label(dr, left, 246, "Question and correct digit", 27, bold=True)
    for x, m in zip(xs, MODELS):
        label(dr, x+col/2, 235, TITLES[m], 33, bold=True, anchor="ma")
        unit = "layer" if m == "dense" else "loop"
        for j, d in enumerate(DEPTHS[m]):
            label(dr, x+(j+.5)*col/4, 286, f"{unit} {d}", 21, MUTED, anchor="mm")
    reversal_header = 52
    for index, c in enumerate([*selected, reversal]):
        y = row_top + index * row_h
        if c is reversal:
            dr.rounded_rectangle((left-12, y, WIDTH-left+6, y+reversal_header-3), radius=6, fill="#e4e9ee")
            label(dr, left, y+9, "Reversal example", 26, bold=True)
            label(dr, first, y+11, "Selected after the run to show a correct answer changing to a wrong one.", 23, MUTED)
            y += reversal_header
        dr.line((left, y, WIDTH-left, y), fill=LINE, width=2)
        label(dr, left, y+10, f"{CATEGORIES[c['category']]}   ·   correct {c['answer']}", 24, bold=True)
        lines = wrap(question(c), first-left-23, 20)
        for j, line in enumerate(lines):
            label(dr, left, y+45+24*j, line, 20, MUTED)
        for x, m in zip(xs, MODELS):
            for j, d in enumerate(DEPTHS[m]):
                r = rows[c["id"], m, d]
                ok = r["correct"] == "True"
                bg, fg = (CORRECT, RIGHT_INK) if ok else (WRONG, WRONG_INK)
                x0, y0 = x+j*col/4+2, y+24
                x1, y1 = x+(j+1)*col/4-2, y+101
                dr.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=bg,
                                     outline=fg if r["event"] else bg, width=3)
                text = r["answer"] or "Ø"
                # Long integers remain intact in the per-item atlas.
                size = 38
                while size > 10 and font(size, True).getlength(text) > x1-x0-9:
                    size -= 1
                label(dr, (x0+x1)/2, (y0+y1)/2+4, text, size, fg, bold=True, anchor="mm")
                if r["event"]:
                    label(dr, x0+7, y0+1, "+" if r["event"] == "fix" else "−", 20, fg, bold=True)
    y_total = row_top + (len(selected)+1) * row_h + reversal_header
    dr.rounded_rectangle((left-12, y_total, WIDTH-left+6, y_total+147), radius=9, fill="#e7ece9")
    label(dr, left, y_total+18, f"Correct across all {len(corpus)}", 30, bold=True)
    label(dr, left, y_total+56, "Number of questions", 21, MUTED)
    dr.line((left, y_total+79, WIDTH-left, y_total+79), fill=LINE, width=2)
    label(dr, left, y_total+87, "Fixes / breaks", 25, bold=True)
    label(dr, left, y_total+119, "Since the previous depth", 20, MUTED)
    for x, m in zip(xs, MODELS):
        for j, d in enumerate(DEPTHS[m]):
            count = sum(rows[c["id"], m, d]["correct"] == "True" for c in corpus)
            label(dr, x+(j+0.5)*col/4, y_total+44, count, 33, bold=True, anchor="mm")
            events = [rows[c["id"], m, d]["event"] for c in corpus]
            counts = f"{events.count('fix')} / {events.count('break')}" if j else "–"
            label(dr, x+(j+0.5)*col/4, y_total+110, counts, 22, anchor="mm")
    label(dr, left, y_total+178, "Ouro repeats the same blocks. Recurrent Llama runs its shared blocks and output layers at each loop setting.", 23)
    label(dr, left, y_total+216, "Regular Llama uses successive layers. Layers 4, 8 and 12 use its final output head early. Layer 16 is its usual output.", 23)
    im.save(dest / "answers-by-depth.png", optimize=True)


def lookup_views(source, corpus, rows):
    """Precompute per-rule cells including transitions, excluding standalone layer 14."""
    variants = {}
    with source.open(newline="") as f:
        for alt in csv.DictReader(f):
            key = (alt["id"], alt["model"], int(alt["depth"]))
            base = rows[key]
            if (alt["primary"] != base["answer"] or alt["primary_correct"] != base["correct"] or
                    alt["generated_text"] != base["generated_text"]):
                raise ValueError(f"Lookup sensitivity and primary audit disagree for {key}")
            variants[key, alt["variant"]] = alt
    views = {}
    for case in corpus:
        if case["category"] != "lookup":
            continue
        for model in MODELS:
            depths = (*DEPTHS[model], 14) if model == "dense" else DEPTHS[model]
            for rule in ("primary", "strict", "period"):
                previous = None
                for depth in depths:
                    key = (case["id"], model, depth)
                    if rule == "primary":
                        answer = rows[key]["answer"]
                    else:
                        answer = variants[key, rule]["alternate"]
                    correct = answer == case["answer"]
                    sign = ""
                    if depth in DEPTHS[model] and previous is not None and correct != previous:
                        sign = "+ " if correct else "− "
                    views.setdefault(key, {})[rule] = ["correct" if correct else "wrong",
                                                       sign + (answer or "Ø")]
                    previous = correct
    return views


def atlas(corpus, rows, dest, lookup_csv):
    """All registered questions, full prompts and complete numeric fields. Printable by seed."""
    variants = lookup_views(lookup_csv, corpus, rows)
    h = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Answers by depth</title>
<style>
body{margin:2rem auto;padding:0 1.2rem;max-width:1300px;background:#faf9f5;color:#1c292b;font:16px/1.4 system-ui,sans-serif}
h1,h2{line-height:1.2} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:.35rem;border:1px solid #ddd;vertical-align:middle;text-align:center}
td.q{text-align:left;min-width:20ch;max-width:33ch} .correct{background:#b5dfc5}.wrong{background:#f4dfd1}
select{padding:.35rem;font:inherit}label{font-weight:600}small{display:block;color:#46565b}.scroll{overflow:auto} nav a{margin-right:1rem}
@media print{body{margin:0;font-size:9pt}.scroll{overflow:visible}section{break-before:page}thead{display:table-header-group}tr{break-inside:avoid}}
</style><main><h1>Every answer at every measured depth</h1><p>Read each model from left to right.
Green cells are correct. Peach cells are wrong. + marks a newly correct answer and − a newly wrong answer.
Ø means the scoring rule found no complete answer. Later text may contain a digit. Hover over any answer for its exact generated text.</p>
<p>The three looped models generate at a fixed loop setting. Regular Llama generates through the final output head at the indicated layer.
Only layer 16 is its native output. Layer 14 is a separate comparison with the recurrent Llama's first loop, which costs 14 blocks.</p>
<p><label for="rule">Lookup scoring</label> <select id="rule">
<option value="primary" selected>Registered leading integer</option>
<option value="strict">Explicit query or alias</option>
<option value="period">Explicit query or alias + final period</option></select></p>
<p id="rule-detail" aria-live="polite">The registered rule reads the first complete integer after optional whitespace.</p>
<nav>''']
    for s in SEEDS:
        h.append(f'<a href="#s{s}">Seed {s}</a>')
    h.append('</nav>')
    for s in SEEDS:
        h.append(f'<section id="s{s}"><h2>Seed {s}</h2><div class="scroll"><table><thead><tr>'
                 '<th rowspan="2">Prompt</th><th rowspan="2">Gold</th>')
        for m in MODELS:
            h.append(f'<th colspan="4">{TITLES[m]}</th>')
        h.append('<th rowspan="2">Regular Llama<br>layer 14</th></tr><tr>')
        for m in MODELS:
            for d in DEPTHS[m]:
                h.append(f'<th>{"Layer" if m == "dense" else "Loop"} {d}</th>')
        h.append('</tr></thead><tbody>')
        for c in sorted((c for c in corpus if c["seed"] == s), key=lambda c: c["id"]):
            h.append(f'<tr><td class="q"><small>{c["id"]}</small>{html.escape(c["prompt"])}</td>'
                     f'<th>{c["answer"]}</th>')
            for m, d in [(m, d) for m in MODELS for d in DEPTHS[m]] + [("dense", 14)]:
                r = rows[c["id"], m, d]
                sign = {"fix": "+ ", "break": "− ", "": ""}[r["event"]]
                state = "correct" if r["correct"] == "True" else "wrong"
                value = html.escape(r["answer"]) or "Ø"
                raw = html.escape(json.dumps(r["generated_text"], ensure_ascii=False), quote=True)
                attributes = ""
                if c["category"] == "lookup":
                    views = variants[c["id"], m, d]
                    if views["primary"] != [state, sign + value]:
                        raise ValueError("Lookup transition differs from the registered audit")
                    encoded = html.escape(json.dumps(views, ensure_ascii=False), quote=True)
                    attributes = f' data-views="{encoded}"'
                h.append(f'<td class="{state}"{attributes} title="Generated {raw}">{sign}{value}</td>')
            h.append('</tr>')
        h.append('</tbody></table></div></section>')
    h.append("""
<script>
const rule = document.getElementById("rule");
const detail = document.getElementById("rule-detail");
const descriptions = {
  primary: "The registered rule reads the first complete integer after optional whitespace.",
  strict: "Post hoc lookup rule. Also accepts an integer after the requested name or its alias followed by ‘=’ or ‘is’.",
  period: "Post hoc lookup rule. Also accepts the requested name or its alias followed by ‘=’ or ‘is’ and an integer. A period at the six-token limit can end the integer."
};
const lookupCells = [...document.querySelectorAll("[data-views]")].map(cell => ({
  cell, views: JSON.parse(cell.dataset.views)
}));
function showRule() {
  const selected = rule.value;
  for (const {cell, views} of lookupCells) {
    const [state, text] = views[selected];
    cell.className = state;
    cell.textContent = text;
  }
  detail.textContent = descriptions[selected];
}
rule.addEventListener("change", showRule);
showRule();
</script></main></html>""")
    (dest / "all-answers.html").write_text("\n".join(h))


def accuracy(stats, dest):
    im = Image.new("RGB", (1580, 1020), PAPER)
    dr = ImageDraw.Draw(im)
    label(dr, 50, 35, "Correct answers at each depth", 54, bold=True)
    label(dr, 50, 110, "48 items per task. Vertical bars show pointwise 95% paired bootstrap intervals.", 28)
    for j, (cat, color) in enumerate(zip(TASKS, COLORS)):
        x = 65+j*365
        dr.line((x, 191, x+43, 191), fill=color, width=5)
        label(dr, x+56, 175, CATEGORIES[cat], 26)
    for mi, m in enumerate(MODELS):
        x, top = 80+760*(mi%2), 254+378*(mi//2)
        label(dr, x, top-21, TITLES[m], 31, bold=True)
        x0, x1, y0, y1 = x+65, x+645, top+48, top+293
        for frac in (0, .25, .5, .75, 1):
            y = y1-frac*(y1-y0)
            dr.line((x0,y,x1,y),fill=LINE,width=1)
            label(dr, x0-12, y, f"{frac:.0%}", 18, MUTED, anchor="rm")
        for i, d in enumerate(DEPTHS[m]):
            xx = x0+35+i*(x1-x0-70)/3
            label(dr, xx, y1+10, f"{'Layer' if m=='dense' else 'Loop'} {d}", 22, MUTED, anchor="ma")
        for j,(cat,color) in enumerate(zip(TASKS,COLORS)):
            points = []
            for i,d in enumerate(DEPTHS[m]):
                est = stats["models"][m]["subgroups"][f"all/{cat}"]["depth"][str(d)]["accuracy"]
                xx = x0+35+i*(x1-x0-70)/3+(j-1.5)*7
                yy = y1-est["value"]*(y1-y0)
                a,b = [y1-v*(y1-y0) for v in est["ci95"]]
                dr.line((xx,a,xx,b),fill=color,width=2)
                for end in (a,b):
                    dr.line((xx-4,end,xx+4,end), fill=color,width=2)
                points.append((xx,yy))
            dr.line(points,fill=color,width=4)
            for xx,yy in points:
                dr.ellipse((xx-5,yy-5,xx+5,yy+5),fill=color)
    im.save(dest / "accuracy-by-task.png", optimize=True)


def predict(stats, dest):
    im = Image.new("RGB", (1480, 795), PAPER)
    dr = ImageDraw.Draw(im)
    label(dr, 50, 36, "Does settle depth predict a correct answer?", 49, bold=True)
    label(dr, 50, 110, "Brier score improvement over a task-only forecast, evaluated on held-out seed panels.", 27)
    label(dr, 50, 160, "Positive values mean lower mean squared probability error. Bars show paired 95% bootstrap intervals.", 25, MUTED)
    series = [("settle_slot", "Generated answer", COLORS[0]), ("token_settle_slot", "First-token distribution", COLORS[2])]
    for j, (_,title,color) in enumerate(series):
        x = 52+j*425
        dr.ellipse((x,231,x+17,248),fill=color)
        label(dr,x+31,223,title,26)
    estimates = {(m,key): stats["models"][m]["prediction"][key]["all"]["brier_reduction"]
                 for m in MODELS for key,_,_ in series}
    bound = max(.01,max(max(abs(v) for v in e["ci95"]) for e in estimates.values())*1.1)
    x0,x1,top,bottom = 395,1370,302,692
    xcoord = lambda v: (x0+x1)/2 + v*(x1-x0)/(2*bound)
    for value in (-bound,-bound/2,0,bound/2,bound):
        xx=xcoord(value)
        dr.line((xx,top,xx,bottom),fill=INK if value==0 else LINE,width=2 if value==0 else 1)
        label(dr,xx,bottom+15,f"{value:+.3f}" if value else "0",20,MUTED,anchor="ma")
    for j,m in enumerate(MODELS):
        y=top+44+j*96
        label(dr,53,y,TITLES[m],31,bold=True,anchor="lm")
        for i,(key,_,color) in enumerate(series):
            e=estimates[m,key]
            yy=y+(i-.5)*25
            a,b=map(xcoord,e["ci95"])
            dr.line((a,yy,b,yy),fill=color,width=4)
            for end in (a,b):
                dr.line((end,yy-6,end,yy+6),fill=color,width=3)
            xx=xcoord(e["value"])
            dr.ellipse((xx-7,yy-7,xx+7,yy+7),fill=color)
    label(dr,53,748,"Settling uses the final output. The forecast describes a completed trajectory.",23,MUTED)
    im.save(dest / "settle-and-correctness.png", optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,default=ROOT / "results",help="Directory containing audited CSV and JSON")
    a = p.parse_args()
    corpus, rows, stats = load(a.root,a.out)
    main_image(corpus,rows,a.out)
    atlas(corpus,rows,a.out,a.out / "lookup-items.csv")
    accuracy(stats,a.out)
    predict(stats,a.out)
