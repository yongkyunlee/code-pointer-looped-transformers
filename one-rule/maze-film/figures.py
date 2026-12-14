"""Draw the training film and supporting figures from audit.json (NumPy and Pillow)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#fffdf7"
INK = "#192d32"
MUTED = "#52686b"
GRID = "#d7dfd8"
TEAL = "#00685e"
RED = "#a03f4f"
GOLD = "#a95e14"


def font(size, bold=False):
    choices = (["DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold else ["DejaVuSans.ttf","Arial.ttf"])
    for name in choices:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def txt(d,x,y,words,size=23,ink=INK,bold=False,anchor="la"):
    d.text((x,y),str(words),font=font(size,bold),fill=ink,anchor=anchor)


def mix(lo, hi, v):
    def rgb(color):
        return np.array([int(color[k:k+2],16) for k in (1,3,5)])
    color = np.rint(rgb(lo)+(rgb(hi)-rgb(lo))*np.clip(v,0,1)).astype(int)
    return tuple(color)


def page(w,h):
    img = Image.new("RGB",(w,h),BG)
    return img,ImageDraw.Draw(img)


def heat(d,data,labels,box,highlight=None):
    x,y,w,h = box
    nr,nc = data.shape
    rh, cw = h/nr, w/nc
    for r,lab in enumerate(labels):
        if lab:
            txt(d,x-10,y+(r+.5)*rh,lab,17,MUTED,anchor="rm")
        for c,value in enumerate(data[r]):
            d.rectangle((x+c*cw,y+r*rh,x+(c+1)*cw-1,y+(r+1)*rh-1),
                        fill=mix("#f0f2e8",TEAL,value))
    if highlight is not None:
        yy = y+rh*highlight
        d.rectangle((x,yy,x+w-1,yy+rh-1),outline=GOLD,width=3)


def xticks(d,x,y,w,steps,centers=False):
    for i in (0,3,6,9,12):
        xx = x+(i+.5)*w/len(steps) if centers else x+i*w/(len(steps)-1)
        txt(d,xx,y,steps[i],17,MUTED,anchor="mt")


def trajectories(d, curves, box, steps, selected, color, bounds):
    x,y,w,h = box
    lo,hi = bounds
    def yp(a):
        return y+(hi-a)/(hi-lo)*h
    xs = x+np.arange(len(steps))*w/(len(steps)-1)
    for tick in np.linspace(lo,hi,5):
        yy = yp(tick)
        d.line((x,yy,x+w,yy),fill=GRID,width=1)
        txt(d,x-8,yy,f"{tick:+.2f}" if tick else "0",16,MUTED,anchor="rm")
    if lo <= 0 <= hi:
        d.line((x,yp(0),x+w,yp(0)),fill=MUTED,width=2)
    v = xs[steps.index(selected)]
    for start in range(y,y+h,10):
        d.line((v,start,v,min(start+5,y+h)),fill=GOLD,width=2)
    for line in curves:
        d.line(list(zip(xs,yp(line))),fill=mix(BG,color,.35),width=2)
    d.line(list(zip(xs,yp(curves.mean(axis=0)))),fill=color,width=5)
    xticks(d,x,y+h+8,w,steps)


def main_figure(a,out):
    w,h = 1500,1080
    img,d = page(w,h)
    means,steps = a["means"],a["updates"]
    tied = np.array([means[f"tied/test17/tied_{i:02}/f1"] for i in range(1,17)])
    regular = np.array([means[f"untied/test17/{arm}/f1"] for arm in
                        ("native_08","repeat_12","repeat_16","repeat_32")])
    best = a["best_tested_tied_loops"][str(steps[-1])]["loops"][0]
    txt(d,54,35,f"{best} loops gave the highest final path F1",44,bold=True)
    final = tied.mean(axis=1)[:, -1]
    txt(d,55,103,f"On 17 × 17 mazes, four loops scored {final[3]:.3f}, five scored {final[4]:.3f} and sixteen scored {final[15]:.3f}. Means over 16 seeds.",23,MUTED)
    selected = a["selected_update"]
    index = steps.index(selected)
    for x,title,sub,curves in (
            (124,"Looped Transformer","One pair of blocks, applied 1 to 16 times",tied[-1]),
            (853,"Regular Transformer","Eight layers, with extra copies of layer five",regular[-1])):
        txt(d,x,171,title,32,bold=True)
        txt(d,x,209,sub,20,MUTED)
        values = curves.mean(axis=0)
        txt(d,x,247,f"32 blocks · F1 {values[index]:.3f} (update {selected:,}) → "
                    f"{values[-1]:.3f} (3,600)",20,bold=True)
    heat(d,tied.mean(axis=1),[str(i) if i in (1,4,5,8,12,16) else "" for i in range(1,17)],
         (124,312,567,285),3)
    heat(d,regular.mean(axis=1),["8","12","16","32"],(853,312,567,285),0)
    txt(d,124,304,"Loops",15,MUTED,anchor="lb")
    txt(d,853,304,"Executed blocks",15,MUTED,anchor="lb")
    for x in (124,853):
        xticks(d,x,607,567,steps,True)
    txt(d,124,661,"Sixteen loops minus four",26,bold=True)
    txt(d,853,661,"Thirty-two blocks minus eight",26,bold=True)
    delta_t = tied[-1]-tied[3]
    delta_r = regular[-1]-regular[0]
    radius = max(.1,np.ceil(10*max(np.abs(delta_t).max(),np.abs(delta_r).max()))/10)
    for x,curves,color in ((124,delta_t,TEAL),(853,delta_r,RED)):
        trajectories(d,curves,(x,719,567,163),steps,selected,color,(-radius,radius))
        txt(d,x+283,922,"Training update",19,MUTED,anchor="mt")
    change = a["intervals"]["f1"]["loop16_selected_minus_final"]
    low,high = change["ci"]
    txt(d,55,968,f"At 16 loops, update {selected:,} minus update 3,600 was {change['mean']:+.3f} F1 "
                 f"(paired 95% interval {low:+.3f} to {high:+.3f}).",22,bold=True)
    txt(d,55,1006,"Gold outline = trained depth. Dashed line = checkpoint chosen on separate mazes.",21,MUTED)
    txt(d,55,1038,"Each thin line is one seed. The thick line is the mean. Positive values favor extra blocks.",21,MUTED)
    for i, v in enumerate((0,.25,.5,.75,1)):
        x = 1015+i*80
        d.rectangle((x,59,x+76,78),fill=mix("#f0f2e8",TEAL,v))
        txt(d,x+38,84,str(v).rstrip("0").rstrip(".") if v else "0",14,MUTED,anchor="mt")
    img.save(out/"training-film.png")


def seed_figure(a,out):
    old = a["board_zero"]
    grid, truth = np.array(old["grid"]),np.array(old["path"],bool)
    img,d = page(1520,1130)
    txt(d,48,28,"One maze, sixteen pairs of trained models",42,bold=True)
    txt(d,48,97,"Final checkpoint at 32 block calls. Each pair shows the looped model at left and the regular model at right.",22,MUTED)
    palette = {"wall":"#ddddcf","floor":"#fffdf7","hit":TEAL,"miss":"#e4ac45","extra":RED}
    for i,(key,label) in enumerate((("hit","Correct path cell"),("miss","Missed path cell"),("extra","Extra cell"),("wall","Wall"))):
        x=48+280*i
        d.rectangle((x,149,x+23,172),fill=palette[key])
        txt(d,x+33,148,label,20,MUTED)
    for k,seed in enumerate(a["seed_ids"]):
        x,y = 50+(k%4)*369,212+(k//4)*221
        txt(d,x,y,f"Seed {seed}",23,bold=True)
        for offset,kind in enumerate(("tied","untied")):
            raw = np.frombuffer(bytes.fromhex(old["masks"][str(seed)][kind]),dtype="u1")
            pred = np.unpackbits(raw,bitorder="little")[:289].reshape(17,17).astype(bool)
            cells = np.full((17,17),"floor",dtype="U6")
            cells[grid==0] = "wall"
            cells[truth & pred],cells[truth & ~pred],cells[~truth & pred] = "hit","miss","extra"
            for r,c in np.ndindex((17,17)):
                px,py = x+offset*164+c*9,y+37+r*9
                d.rectangle((px,py,px+8,py+8),fill=palette[cells[r,c]])
    txt(d,48,1092,"Test board 0, fixed before training. Colors compare each predicted mask with the same shortest path.",21,MUTED)
    img.save(out/"seed-tiles.png")


def probe_figure(a,out):
    img,d = page(1050,520)
    txt(d,42,26,"Path information at each regular layer",38,bold=True)
    txt(d,42,87,"Balanced accuracy on ordinary floor cells. Each reader was fit on separate labeled mazes.",20,MUTED)
    data = np.array([[[a["probe"][str(s)][str(u)][str(l)]["balanced_accuracy"]
                       for u in a["updates"]] for s in a["seed_ids"]] for l in range(1,9)])
    heat(d,data.mean(axis=1),list(range(1,9)),(110,155,865,239))
    txt(d,110,145,"Layer",16,MUTED,anchor="lb")
    xticks(d,110,409,865,a["updates"],True)
    txt(d,540,448,"Training update",18,MUTED,anchor="mt")
    txt(d,45,486,"Light = 0. Dark teal = 1. A constant class prediction scores 0.5.",17,MUTED)
    img.save(out/"layer-probes.png")


def gradient_figure(a,out):
    img,d = page(1530,860)
    seeds = list(a["gradient"])
    steps = a["updates"]
    txt(d,42,25,"How four visits train the shared weights",41,bold=True)
    txt(d,42,86,"Rows and columns are loops 1 to 4. Cosines are averaged across four fixed diagnostic batches.",21,MUTED)
    for ui,step in enumerate(steps):
        x=154+ui*103
        txt(d,x+40,141,f"{step}",18,MUTED,anchor="mt")
    for si,seed in enumerate(seeds):
        y=184+si*180
        txt(d,32,y+40,f"Seed {seed}",19,bold=True)
        for ui,step in enumerate(steps):
            data = a["gradient"][seed][str(step)]
            x=154+ui*103
            for (r,c),v in np.ndenumerate(data["cosines"]):
                col = mix("#f6f4e9",TEAL if v>=0 else RED,abs(v))
                d.rectangle((x+c*20,y+r*20,x+c*20+18,y+r*20+18),fill=col)
            for li,val in enumerate(data["norm_shares"]):
                x0=x+li*20
                d.rectangle((x0,y+154-65*val,x0+17,y+154),fill="#52686b")
            d.line((x,y+154,x+77,y+154),fill=MUTED)
    txt(d,42,748,"Teal = aligned (+1). Cream = perpendicular (0). Rose = opposed (−1).",23,MUTED)
    txt(d,42,792,"Bars show each loop’s gradient norm divided by the sum of the four norms (0–100%).",23,MUTED)
    img.save(out/"gradient-film.png")


def distance_figure(a,out):
    img,d = page(1410,985)
    steps=a["updates"]
    txt(d,42,25,"First checkpoint that marks a true path cell",39,bold=True)
    txt(d,42,91,"Rows group path cells by their distance from the start. Color shows the fraction first marked in each column.",20,MUTED)
    names = (("tied/test17/tied_04","Looped · 4 loops"),("untied/test17/native_08","Regular · 8 blocks"),
             ("tied/test17/tied_16","Looped · 16 loops"),("untied/test17/repeat_32","Regular · 32 blocks"),
             ("untied/test17/probe_01","Regular · layer 1 probe"),
             ("untied/test17/probe_08","Regular · layer 8 probe"))
    for k,(name,title) in enumerate(names):
        x,y=103+k%2*681,196+k//2*235
        hist=np.array(a["first_mark_counts"][name])
        txt(d,x,y-51,title,27,bold=True)
        heat(d,hist/hist.sum(axis=1,keepdims=True),["0–4","5–8","9–16","17–32","33+"],(x,y,546,114))
        for i,label in ((0,0),(3,900),(6,1800),(9,2700),(12,3600),(13,"Never")):
            txt(d,x+(i+.5)*39,y+123,label,14,MUTED,anchor="mt")
    txt(d,42,857,"The first column counts marks at initialization. Later mistakes do not change a cell’s first mark.",20,MUTED)
    txt(d,42,893,"Probe panels exclude the start and goal cells. Model predictions include every true path cell.",20,MUTED)
    txt(d,42,929,"Cells still unmarked at 3,600 updates appear under Never. Light = 0% of the distance group. Dark teal = 100%.",20,MUTED)
    img.save(out/"first-marks.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit_json",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=json.loads(a.audit_json.read_text())
    a.output.mkdir(exist_ok=True,parents=True)
    for draw in (main_figure,seed_figure,probe_figure,gradient_figure,distance_figure):
        draw(report,a.output)


if __name__ == "__main__":
    main()
