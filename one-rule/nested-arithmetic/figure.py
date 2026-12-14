"""Render fixed-scale accuracy plots and the preregistered tree from measured counts."""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from task import DISPLAY, parse

INK = "#17283b"
MUTED = "#53677b"
TEAL = "#087e74"
PAPER = "#fafbf9"


def heading(fig, title, subtitle):
    fig.text(.06,.95,title,fontsize=18,color=INK,weight="bold",va="top")
    fig.text(.06,.885,subtitle,fontsize=10.5,color=MUTED,va="top")


def accuracies(s):
    fig = plt.figure(figsize=(10,6.4),facecolor="white")
    heading(fig,"Looped model accuracy","Root digit correct across four seeds  ·  192 expressions per depth")
    ax = fig.add_axes([.10,.14,.74,.67])
    acc = np.array(s["depth_accuracy"]["looped"])*100
    cm = plt.get_cmap("viridis")
    im = ax.imshow(acc,cmap=cm,vmin=0,vmax=100,aspect="auto")
    for i,j in np.ndindex(acc.shape):
        rgb = cm(acc[i,j]/100)[:3]
        lum = .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
        ax.text(j,i,f"{acc[i,j]:.0f}",ha="center",va="center",fontsize=8,
                color="#141f27" if lum>.52 else "white")
    ax.axhline(3.5,color="white",lw=2,ls="--")
    ax.axvline(5.5,color="white",lw=2,ls="--")
    ax.set(xticks=range(12),xticklabels=range(1,13),yticks=range(10),yticklabels=range(1,11),
           xlabel="Block repetitions at test",ylabel="Expression depth")
    ax.tick_params(length=0,pad=6)
    cb = fig.colorbar(im,cax=fig.add_axes([.875,.14,.023,.67]))
    cb.ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.text(.1,.032,"Dashed boundaries mark the deepest training expressions (4) and longest training runs (6 loops).",
             fontsize=9,color=MUTED)
    fig.savefig("looped-accuracy.png",dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(8.2,5.0),facecolor="white")
    heading(fig,"Regular model accuracy","Eight layers  ·  same 192 expressions per depth as the looped model")
    ax = fig.add_axes([.10,.17,.85,.59])
    x = np.arange(1,11)
    ax.axvspan(.65,4.5,color="#eaf2ef",zorder=0)
    for i,seed in enumerate(s["seeds"]):
        ax.plot(x,np.array(seed["regular"]["depth_accuracy"]).ravel()*100,color="#a9c4bd",lw=1,
                label="Individual seeds" if i==0 else None)
    ax.plot(x,np.ravel(s["depth_accuracy"]["regular"])*100,"o-",ms=5,lw=2,color=TEAL,label="Four-seed mean")
    ax.plot(x,np.array(s["majority_baseline"])*100,":",lw=2,color=MUTED,label="Most frequent test digit")
    ax.set(xlim=(.65,10.35),ylim=(0,100),xticks=x,xlabel="Expression depth",ylabel="Root digit correct")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.text(2.55,94,"Training depths",ha="center",fontsize=9,color=MUTED)
    ax.legend(loc="upper right",fontsize=8,frameon=False)
    fig.savefig("regular-accuracy.png",dpi=150)
    plt.close(fig)


def tree_layout():
    vertices, edges, leaves = [], [], []
    cursor = 0
    def walk(tree):
        nonlocal cursor
        if isinstance(tree,int):
            p = (float(len(leaves)),0)
            leaves.append((p,tree))
            cursor += 1
            return p
        op,children = tree
        cursor += 1
        positions = [walk(c) for c in children]
        p = (sum(x for x,_ in positions)/len(positions),1+max(y for _,y in positions))
        edges.extend((p,q) for q in positions)
        vertices.append((p,op[1:],cursor))
        cursor += 1
        return p
    walk(parse(DISPLAY))
    return vertices, edges, leaves


def tree_frames(s):
    slots = {r["close_index"]:r for r in s["display"]}
    vertices,edges,leaves = tree_layout()
    frames = []
    for loop in range(13):
        fig = plt.figure(figsize=(10,5.8),facecolor=PAPER)
        fig.text(.045,.95,"Reading a nested expression",color=INK,fontsize=19,weight="bold",va="top")
        fig.text(.045,.885,"Seed 1729  ·  fixed expression, root value 5  ·  each bracket tested on 48 fresh digit assignments",
                 color=MUTED,fontsize=10,va="top")
        fig.text(.955,.95,f"Loop {loop} / 12",color=TEAL,fontsize=16,weight="bold",va="top",ha="right")
        ax = fig.add_axes([.035,.17,.93,.65])
        ax.set(xlim=(-.57,len(leaves)-.43),ylim=(-.42,4.43))
        ax.axis("off")
        for a,b in edges:
            ax.plot([a[0],b[0]],[a[1],b[1]],color="#bbc8cd",lw=1.5,zorder=0)
        for (x,y),digit in leaves:
            ax.text(x,y,str(digit),ha="center",va="center",fontsize=13,color=INK,
                    bbox=dict(boxstyle="circle,pad=.42",fc="#e3e9eb",ec="none"))
        for (x,y),op,idx in vertices:
            r = slots[idx]
            on = r["first_loop"] is not None and r["first_loop"] <= loop
            bottom = f'{r["predictions"][loop-1]}  ·  {r["correct"][loop-1]}/48' if loop else "—"
            label = f"{op}\n{bottom}"
            ax.text(x,y,label,ha="center",va="center",fontsize=10,color="white" if on else INK,
                    bbox=dict(boxstyle="round,pad=.36",fc=TEAL if on else "white",ec=TEAL if on else "#92a1aa"))
        filled = sum(r["first_loop"] is not None and r["first_loop"] <= loop for r in slots.values())
        fig.text(.045,.095,"Each box shows the probe’s digit on this expression and its correct count across the 48 assignments.",
                 fontsize=10,color=INK)
        fig.text(.045,.05,f"Teal after the first loop with at least 44/48 correct.   {filled} of {len(slots)} brackets have crossed.",
                 fontsize=10,color=TEAL)
        stream = io.BytesIO()
        fig.savefig(stream,format="png",dpi=120,facecolor=PAPER)
        if loop==12:
            Path("tree.png").write_bytes(stream.getvalue())
        stream.seek(0)
        with Image.open(stream) as img:
            frames.append(img.convert("RGB"))
        plt.close(fig)
    frames[0].save("tree.gif",save_all=True,append_images=frames[1:],duration=[1200]+[950]*11+[2000],loop=0,
                   optimize=False,disposal=2)


if __name__ == "__main__":
    summary = json.loads(Path("summary.json").read_text())
    accuracies(summary)
    tree_frames(summary)

