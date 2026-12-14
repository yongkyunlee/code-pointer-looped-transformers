"""Draw the preregistered panels from the offline audit."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np

DEPTHS = ["9", "13.5", "18", "36"]
MODELS = {"244M":"MoEUT 244M", "1040M":"MoEUT 1.04B"}
COLORS = {"correct":"#24786c", "wrong":"#d6dadd", "repetitive":"#e7ac4f",
          "broken":"#a6455d", "nonfinite":"#403558"}
LABELS = ["France · capital", "Japan · capital", "Italy · capital", "Gold · symbol",
          "Oxygen · symbol", "Largest planet", "Planet nearest the Sun", "First month",
          "Day after Tuesday", "Opposite of north", "7 + 5", "9 + 8", "12 + 7", "16 − 9",
          "20 − 6", "13 − 5", "6 × 7", "8 × 3", "18 ÷ 3", "20 ÷ 4"]
PAPER = "#fcfbf7"
INK = "#213a40"


def grid(data, dest):
    fig = plt.figure(figsize=(9.5,10),facecolor=PAPER)
    fig.subplots_adjust(left=.28,right=.97,top=.855,bottom=.12,hspace=.13,wspace=.14)
    gs = fig.add_gridspec(2,2,height_ratios=(1.15,6))
    fig.text(.045,.957,"MoEUT loss and greedy answers by depth",size=20,weight="bold",color=INK)
    fig.text(.045,.921,"Held-out C4 loss in nats per token. Colors score the leading answer in each continuation.",size=10)
    cmap = ListedColormap(list(COLORS.values()))
    max_loss = max(d["nll"] for m in data.values() for d in m["depths"].values() if d["nll"] is not None)
    for i,(name,title) in enumerate(MODELS.items()):
        rows = [data[name]["depths"][d] for d in DEPTHS]
        xs = np.arange(4)
        ax = fig.add_subplot(gs[0,i],facecolor=PAPER)
        ys = [np.nan if r["nll"] is None else r["nll"] for r in rows]
        ax.plot(xs,ys,color=INK,marker="o",lw=2,ms=4)
        for x,y in zip(xs,ys):
            ax.text(x, .3 if np.isnan(y) else y+max_loss*.065,
                    "undefined" if np.isnan(y) else f"{y:.2f}",ha="center",size=9)
        ax.set(xlim=(-.5,3.5),ylim=(0,max_loss*1.27),xticks=[],title=title)
        ax.set_ylabel("C4 loss" if i==0 else "")
        ax.spines[["right","top","bottom"]].set_visible(False)
        cell = fig.add_subplot(gs[1,i],facecolor=PAPER)
        labels = [[list(COLORS).index(v) for v in r["labels"].values()] for r in rows]
        cell.imshow(np.array(labels).T,cmap=cmap,norm=BoundaryNorm(np.arange(6)-.5,5),aspect="auto")
        cell.set_xticks(xs,["1×","1.5×","2×","4×"],weight="bold")
        cell.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=6)
        cell.set_yticks(range(20),LABELS if i==0 else [""]*20,fontsize=9)
        for j in range(21):
            cell.axhline(j-.5,color=PAPER,lw=3.5 if j==10 else 1.6)
        for j in range(5):
            cell.axvline(j-.5,color=PAPER,lw=2)
        cell.add_patch(Rectangle((-.48,-.47),.96,19.94,fill=False,edgecolor=INK,lw=1.8))
        cell.spines[:].set_visible(False)
        for j,r in enumerate(rows):
            cell.text(j,20.4,str(r["counts"].get("correct",0)),ha="center",va="center",weight="bold",clip_on=False)
        if i==0:
            cell.text(-.65,20.4,"Correct / 20",ha="right",va="center",weight="bold",size=9,clip_on=False)
    fills = [Patch(color=c,label=k.capitalize()) for k,c in COLORS.items()]
    fig.legend(handles=fills,ncol=5,loc="lower center",frameon=False,bbox_to_anchor=(.5,.035))
    fig.text(.045,.018,"Outline marks the nine trained repeats. At 1.5× the head reads after 13 complete repeats and half of the next.",size=9)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


def overlap(data, dest):
    fig, axes = plt.subplots(3, 2, figsize=(11,8),sharex=True,sharey=True,facecolor=PAPER)
    fig.subplots_adjust(left=.12,right=.97,top=.85,bottom=.15,hspace=.18,wspace=.09)
    fig.text(.045,.952,"Expert-set overlap on successive visits",size=20,weight="bold",color=INK)
    fig.text(.045,.911,"Each line follows one physical layer over the same 4,000 token positions. Attention averages the head-level comparisons.",size=10)
    palette = ["#205f61","#ab5824","#666092","#4578a0"]
    xs = np.arange(1,37)
    for col,(name,title) in enumerate(MODELS.items()):
        curves=data[name]["routes"]
        for row,(site,label) in enumerate([("mlp","MLP"),("v","Attention value"),("o","Attention output")]):
            ax=axes[row,col]
            ax.set_facecolor(PAPER)
            if row==0:
                ax.set_title(title,weight="bold")
            if col==0:
                ax.set_ylabel(label+"\nmean Jaccard")
            for p in range(1,1+(2 if name=="244M" else 4)):
                for ref,style in [("previous","-"),("native","--")]:
                    vals=[np.nan if r["jaccard"] is None else r["jaccard"] for r in curves[f"{site}-{p}"][ref]]
                    ax.plot(xs,vals,ls=style,lw=1.8 if ref=="previous" else 1.25,color=palette[p-1])
            ax.axvline(9,c="#969b9d",lw=.8,zorder=0)
            ax.set(ylim=(-.035,1.055),xlim=(1,36),xticks=[1,5,9,14,18,24,30,36])
            ax.yaxis.set_major_locator(MultipleLocator(.25))
            ax.grid(axis="y",alpha=.19)
            ax.spines[["top","right"]].set_visible(False)
            if row==2:
                ax.set_xlabel("Visit to this layer")
    handles=[plt.Line2D([],[],color=c,label=f"Layer {i+1}") for i,c in enumerate(palette)]
    handles.extend(plt.Line2D([],[],color=INK,ls=s,label=t) for s,t in [("-","Previous visit"),("--","Native final visit (9)")])
    fig.legend(handles=handles,ncol=6,loc="lower center",bbox_to_anchor=(.5,.03),frameon=False,fontsize=9)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    data=json.loads(args.summary.read_text())["models"]
    grid(data,args.directory/"answer-depth-grid.png")
    overlap(data,args.directory/"expert-overlap.png")
