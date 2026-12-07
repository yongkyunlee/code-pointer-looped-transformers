"""Plot real continuations and the full factorial scores. Run python figure.py rows.jsonl --out ."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from audit import FIGURE_CASE, GRID, TRAINED, read_calls, selected_depth, summarise


BG = "#fcfbf8"
INK = "#172e35"
MUTED = "#4e6368"
TEAL = "#24776e"
GOLD = "#af7133"
BLUE = "#355a88"
COLORS = {1:"#e8f2f1", 2:"#c7e1d8", 4:"#7fbea9", 8:"#368276"}
MODEL_NAMES = {"ouro14":"Ouro-1.4B", "ouro26":"Ouro-2.6B", "r4":"Recurrent Llama · 4",
               "r8":"Recurrent Llama · 8","r16":"Recurrent Llama · 16",
               "r32":"Recurrent Llama · 32","regular":"Regular Llama"}


def font(size,bold=False,mono=False):
    weights = ("DejaVuSansMono.ttf","Menlo.ttc") if mono else (
        ("DejaVuSans-Bold.ttf","Arial Bold.ttf") if bold else ("DejaVuSans.ttf","Arial.ttf"))
    for f in weights:
        for base in ("/usr/share/fonts/truetype/dejavu", "/System/Library/Fonts/Supplemental",
                     "/System/Library/Fonts"):
            p = Path(base)/f
            if p.is_file():
                return ImageFont.truetype(str(p),size)
    return ImageFont.load_default(size=size)


def label(dr,xy,s,size=24,*,color=INK,bold=False,mono=False,anchor=None):
    dr.text(xy,str(s),fill=color,font=font(size,bold,mono),anchor=anchor)


def lines(dr,s,face,width,nlines):
    # Wrap at character boundaries, including malformed strings without spaces.
    lines = [""]
    for ch in s:
        if ch=="\n" or dr.textlength(lines[-1]+ch,font=face)>width:
            lines.append("")
            if ch=="\n":
                continue
        lines[-1] += ch
    if len(lines)>nlines:
        lines = lines[:nlines]
        while lines[-1] and dr.textlength(lines[-1]+"…",font=face)>width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "…"
    return lines


def call_card(dr, box, row, heading, color):
    x, y, x1, y1 = box
    dr.rounded_rectangle(box, 10, fill=color)
    label(dr, (x + 15, y + 12), heading, 23, bold=True)
    text = row["text"].strip() or repr(row["text"])
    face = font(21, mono=True)
    for j, line in enumerate(lines(dr, text, face, x1 - x - 30, 4)):
        dr.text((x + 15, y + 55 + j * 26), line, fill=INK, font=face)
    result = "Correct call" if row["exact"] else "Incorrect call"
    label(dr, (x + 15, y1 - 32), result, 20, bold=True)


def marker(dr, xy, color, shape="circle", r=12):
    x, y = xy
    if shape == "diamond":
        dr.line([(x, y-r-3), (x+r+3, y), (x, y+r+3), (x-r-3, y), (x, y-r-3)], fill=color, width=3)
    elif shape == "square":
        dr.rectangle((x-r, y-r, x+r, y+r), fill=color)
    else:
        dr.ellipse((x-r, y-r, x+r, y+r), fill=color)


def cost_points(stats, model):
    points = []
    settings = [(model, d) for d in GRID[model]] + [(model, "error-deep")]
    if model == "r4":
        settings.append(("regular", 1))
    for m, d in settings:
        score = stats[m, d, "value", "all", "exact"]
        cost = stats[m, d, "value", "all", "block_tokens"]["mean"]
        shape = "square" if m == "regular" else ("diamond" if d == "error-deep" else "circle")
        points.append((d, cost, 100 * score["mean"], 100 * score["low95"], 100 * score["high95"], shape))
    return points


def accuracy_cost(dr, stats, top, model, title, yrange):
    # Use a log cost axis within each panel. Numbered points give the executed
    # loop count, including when multiple depths attain exactly the same accuracy.
    points = cost_points(stats, model)
    left, right = 1085, 1902
    bottom = top + 174
    upper = top + 42
    ymin, ymax, ytick = yrange
    costs = [p[1] for p in points]
    if min(costs) <= 0:
        raise ValueError("Token-block costs must be positive")
    log_min = math.log2(min(costs)) - .16
    log_max = math.log2(max(costs)) + .16

    def x(v):
        return left + (math.log2(v)-log_min)/(log_max-log_min)*(right-left)

    def y(v):
        return bottom - (v-ymin)/(ymax-ymin)*(bottom-upper)

    label(dr, (1020, top-1), title, 26, bold=True)
    fixed = stats[model, 4, "value", "all", "exact"]["mean"]
    routed = stats[model, "error-deep", "value", "all", "exact"]["mean"]
    summary = f"4 loops {fixed:.1%}     2 or 4 loops {routed:.1%}"
    if model == "r4":
        sibling = stats["regular", 1, "value", "all", "exact"]["mean"]
        summary += f"     Regular {sibling:.1%}"
    label(dr, (right, top+1), summary, 21, color=MUTED, anchor="rt")
    for t in range(0, int(ymax+1), ytick):
        dr.line((left, y(t), right, y(t)), fill="#d6dfdf", width=2)
        label(dr, (left-14, y(t)), f"{t}%", 18, color=MUTED, anchor="rm")
    # Readable doubling ticks at the same real values across different cost ranges.
    t = 1000.
    while math.log2(t) > log_min:
        t /= 2
    while math.log2(t) <= log_max:
        if math.log2(t) >= log_min:
            dr.line((x(t), upper, x(t), bottom), fill="#e6ebe8", width=1)
            label(dr, (x(t), bottom+15), f"{t/1000:g}k" if t >= 1000 else f"{t:g}",
                  18, color=MUTED, anchor="mt")
        t *= 2
    dr.line([(x(c),y(a)) for d,c,a,lo,hi,shape in points if shape == "circle"], fill=TEAL, width=4)
    for d,c,a,lo,hi,shape in points:
        color = {"circle":TEAL, "diamond":GOLD, "square":BLUE}[shape]
        X = x(c)
        dr.line((X, y(lo), X, y(hi)), fill=color, width=3)
        for yy in (y(lo), y(hi)):
            dr.line((X-5, yy, X+5, yy), fill=color, width=2)
    for d,c,a,lo,hi,shape in points:
        color = {"circle":TEAL, "diamond":GOLD, "square":BLUE}[shape]
        marker(dr, (x(c), y(a)), color, shape)
        if shape == "circle":
            label(dr, (x(c), y(a)), str(d), 16, color="#ffffff", bold=True, anchor="mm")


def main_figure(cases, calls, stats, out):
    im = Image.new("RGB", (1960, 1240), BG)
    dr = ImageDraw.Draw(im)
    label(dr, (56, 30), "Tool calls at different inference depths", 53, bold=True)
    label(dr, (58, 107), "A shipment needs two IDs and a working carrier. An unavailable carrier requires a switch.", 30)
    dr.line((58, 176, 1904, 176), fill="#c8d4d1", width=2)
    dr.line((978, 203, 978, 1114), fill="#d6dfdf", width=2)

    label(dr, (58, 203), "One shipment, two service replies", 32, bold=True)
    case = cases[FIGURE_CASE]
    args = case["target"]["arguments"]
    label(dr, (59, 263), f"lookup_parcel → {args['parcel']}      lookup_depot → {args['depot']}", 24, mono=True)
    label(dr, (58, 309), "Required booking after either reply", 21, color=MUTED)
    label(dr, (58, 347), json.dumps(case["target"], separators=(",",":")), 23, mono=True)
    boxes = [(58, 487), (504, 935)]
    for j, error in enumerate((False, True)):
        k = (*FIGURE_CASE[:3], error, *FIGURE_CASE[4:])
        c = cases[k]
        turn = c["history"][-1]
        carrier = turn["call"]["arguments"]["carrier"]
        left, right = boxes[j]
        label(dr, (left, 406), f"check_service({carrier})", 23, mono=True)
        label(dr, (left, 442), f'→ {turn["reply"]["code"]}', 23, bold=True)
        for i, (m, model_name) in enumerate((("r4","Recurrent Llama"),("regular","Regular Llama"),("ouro14","Ouro-1.4B"))):
            y = 503 + i*196
            d = 1 if m == "regular" else selected_depth("error-deep", m, c)
            row = calls[m,d,k]
            setting = "16 layers" if m == "regular" else f"{d} loops"
            call_card(dr, (left,y,right,y+180), row, f"{model_name} · {setting}",
                      "#dce6f0" if m == "regular" else COLORS[d])

    label(dr, (1020, 203), f"Exact calls across {len(cases)} prompts", 32, bold=True)
    for X, shape, color, txt in [(1034,"circle",TEAL,"Fixed loops"), (1285,"diamond",GOLD,"2 on success, 4 on error"),
                                  (1701,"square",BLUE,"Regular Llama")]:
        marker(dr,(X,280),color,shape,11)
        label(dr,(X+20,280),txt,22,anchor="lm")
    label(dr, (1020, 324), "The routing rule reads the service reply. Regular Llama runs 16 fixed layers.", 22, color=MUTED)
    panels = [("r4","Llama siblings"), ("ouro14","Ouro-1.4B"), ("ouro26","Ouro-2.6B")]
    pts = [p for m,_ in panels for p in cost_points(stats,m)]
    # Show the entire seed interval, even if a t interval crosses 0% or 100%.
    ymax = max(25, math.ceil(max(p[4] for p in pts)/25)*25)
    ymin = min(0, math.floor(min(p[3] for p in pts)/10)*10)
    tick = 25 if ymax <= 100 else 50
    for j,(m,title) in enumerate(panels):
        accuracy_cost(dr, stats, 379+225*j, m, title, (ymin,ymax,tick))
    label(dr, (1020, 1053), "Mean token-block applications per call", 24, bold=True)
    label(dr, (1020, 1090), "Each tick doubles cost. Whiskers span 95% intervals across four seeds.", 21, color=MUTED)
    dr.line((58, 1143, 1904, 1143), fill="#c8d4d1", width=2)
    label(dr, (58, 1172), "Cost counts each prompt or generated position processed by a decoder block. Exact calls require valid JSON, the right tool and both integer IDs.",
          23, color=MUTED)
    im.save(out)


def heat(dr,box,val):
    light = (246,248,244)
    dark = (32,116,106)
    x,y,X,Y = box
    rgb = tuple(round(a*(1-val)+b*val) for a,b in zip(light,dark))
    dr.rounded_rectangle(box,5,fill=rgb)
    label(dr,((x+X)/2,(y+Y)/2),f"{100*val:.0f}",21,
          color=INK if val<.55 else "#ffffff",anchor="mm")


def supporting(stats,out,context):
    # Full depth grid, including both Ouro models and all four training depths of Llama.
    cols = ([("dep. 0","dependencies=0"),("dep. 1","dependencies=1"),("dep. 2","dependencies=2"),
             ("success","error=False"),("error","error=True"),("direct, 0","wording=direct,shots=0"),
             ("direct, 2","wording=direct,shots=2"),("manual, 0","wording=manual,shots=0"),
             ("manual, 2","wording=manual,shots=2")]
            if context else [("Valid JSON","valid_json"),("Tool name","tool_name"),
                             ("Arguments","arguments"),("Exact call","exact")])
    nrows = sum(map(len,GRID.values()))
    w = 1670 if context else 1080
    y = 233
    h = y+nrows*39+len(GRID)*14+68
    im = Image.new("RGB",(w,h),BG)
    dr = ImageDraw.Draw(im)
    label(dr,(44,30),"Tool calls across prompt conditions" if context else "JSON, names and arguments by depth",41,bold=True)
    label(dr,(45,101),"Each cell gives the percentage of exact calls." if context else
          "Each cell gives the percentage of all continuations meeting the named criterion.",24)
    label(dr,(45,142),"Bold depth marks Ouro’s training maximum or recurrent Llama’s training mean.",22,color=MUTED)
    x0 = 365
    step = (w-42-x0)/len(cols)
    label(dr,(45,197),"Checkpoint",21,bold=True)
    label(dr,(310,197),"Depth",21,bold=True,anchor="mt")
    for j,(s,_) in enumerate(cols):
        label(dr,(x0+(j+.5)*step,197),s,19,anchor="mt",bold=True)
    for model,depths in GRID.items():
        for j,d in enumerate(depths):
            if not j:
                label(dr,(45,y+3),MODEL_NAMES[model],22,bold=True)
            label(dr,(310,y+2),"16 layers" if model=="regular" else str(d),20,
                  bold=model!="regular" and d==TRAINED[model],anchor="mt")
            for i,(_,v) in enumerate(cols):
                group,f = (v,"exact") if context else ("all",v)
                avg = stats[model,d,"value",group,f]["mean"]
                heat(dr,(x0+i*step,y,x0+(i+1)*step-5,y+34),avg)
            y += 39
        y += 14
    label(dr,(45,y+5),"Dependency count refers to IDs taken from earlier lookup replies. Prompt labels give wording and example count."
          if context else "Tool-name and argument scores include malformed continuations as failures.",20,color=MUTED)
    im.save(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path)
    p.add_argument("--out",type=Path,default=Path("."))
    args=p.parse_args()
    cases,calls=read_calls(args.rows)
    estimates=summarise(cases,calls)
    stats={(r["model"],r["setting"],r["contrast"],r["stratum"],r["metric"]):r for r in estimates}
    args.out.mkdir(exist_ok=True,parents=True)
    main_figure(cases,calls,stats,args.out/"tool-call-depth.png")
    supporting(stats,args.out/"tool-call-components.png",False)
    supporting(stats,args.out/"tool-call-conditions.png",True)
