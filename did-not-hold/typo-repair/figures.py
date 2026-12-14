"""Draw the two M8 figures from the audited summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

INK="#172b39"
MUTED="#4c6271"
GRID="#dce4e8"
OURO="#006f68"
QWEN="#955017"
FOIL="#657487"
LOOP_COLORS=["#e4f3f1","#b9e3dc","#87d2c8","#55b9b0","#269f98","#097e7b","#096462","#064b4c"]

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlecolor":INK,
                     "axes.labelcolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":GRID,
                     "axes.axisbelow":True,"figure.facecolor":"white","savefig.facecolor":"white"})


def depth_chart(summary, out):
    fig, (ax,bx)=plt.subplots(1,2,figsize=(12.5,5.5),gridspec_kw={"width_ratios":[1.62,1]})
    fig.subplots_adjust(left=.065,right=.985,bottom=.24,top=.77,wspace=.22)
    fig.text(.065,.92,"Typo similarity across depth",weight="bold",fontsize=20)
    fig.text(.065,.855,"The clean word and its misspelling are compared at the last token of each spelling.",color=MUTED,fontsize=11)
    ax.set_title("Mean-centered cosine  ·  400 pairs",loc="left",fontsize=11,weight="bold",pad=12)
    ax.axvspan(1,2,color="#f1f5f5")
    ax.grid(axis="y",color=GRID,linewidth=.7)
    for k,color,label in [("ouro",OURO,"Ouro-1.4B"),("qwen",QWEN,"Qwen2.5-1.5B")]:
        model=summary["models"][k]
        means=model["groups"]["all"]["mean_cosine"]
        native=model["readout_passes"][3]
        ax.plot(np.arange(1,len(means)+1)/native,means,color=color,lw=2,label=label)
    ax.axhline(0,color="#9bacae",lw=.8)
    ax.axvline(1,color="#839599",lw=.8)
    ax.text(1.5,.965,"Ouro loops 5–8",transform=ax.get_xaxis_transform(),ha="center",va="top",color=MUTED,fontsize=9)
    ax.set(xlim=(0,2.01),ylim=(-.15,.32),xticks=[0,.25,.5,.75,1,1.25,1.5,1.75,2],
           xticklabels=["0",".25",".5",".75","1","1.25","1.5","1.75","2"],
           xlabel="Layer passes / native depth",ylabel="Cosine similarity")
    ax.legend(loc="lower right",frameon=False)
    model=summary["models"]["ouro"]
    hard=model["groups"]["hard"]
    bx.set_title("Crossings in Ouro  ·  266 harder typos",loc="left",fontsize=11,weight="bold",pad=12)
    bx.axvspan(4,8,color="#f1f5f5")
    bx.grid(axis="y",color=GRID,linewidth=.7)
    for key,color,label,marker in [("cumulative",OURO,"Correct word by loop","o"),
                                   ("foil_cumulative",FOIL,"Wrong word by loop","s"),
                                   ("above_at_exit","#9a4771","Correct word at loop end","^")]:
        vals=np.array(hard[key])/hard["n"]*100
        bx.plot(np.arange(1,9),vals,marker=marker,ms=4.3,color=color,lw=1.8,label=label)
    bx.set(xlim=(.8,8.2),xticks=np.arange(1,9),ylim=(-1,31),xlabel="Ouro loop",
           ylabel="Share of two- and three-edit typos (%)")
    bx.legend(loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False,ncol=1,fontsize=9,labelspacing=.25)
    fig.text(.065,.091,"Native depth is 96 passes for Ouro and 28 layers for Qwen.",color=MUTED,fontsize=9)
    fig.text(.065,.052,"Crossings use individual pairs. The wrong word has the opposite answer in the same sentence frame.",color=MUTED,fontsize=9)
    fig.savefig(out/"similarity-depth.png",dpi=160)
    plt.close(fig)


def sentence_chart(summary,out):
    entries=summary["sentence"]
    fig=plt.figure(figsize=(10.6,3.8))
    ax=fig.add_axes([0,0,1,1],xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ax.text(.045,.865,"First threshold crossing in one sentence",weight="bold",fontsize=20)
    ax.text(.045,.745,"Mara drew a hammer, a carrot and a violin.",fontsize=12,color=MUTED)
    # Use the rendered glyph widths to keep the punctuation and spelling on a single line.
    tokens=[("Mara drew a ",None),(entries[0]["typo"],entries[0]),(", a ",None),
            (entries[1]["typo"],entries[1]),(" and a ",None),(entries[2]["typo"],entries[2]),(".",None)]
    x=.048
    y=.51
    for word,entry in tokens:
        loop=entry["loop"] if entry else None
        obj=ax.text(x,y,word,ha="left",va="center",fontsize=22,color="white" if loop and loop>=6 else INK,
                    weight="bold" if entry else "normal",transform=ax.transAxes,zorder=2)
        fig.canvas.draw()
        right=obj.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted()).x1
        if entry:
            color=LOOP_COLORS[loop-1] if loop else "#f2f4f5"
            ax.add_patch(FancyBboxPatch((x-.002,y-.068),right-x+.004,.136,
                boxstyle="round,pad=0.002,rounding_size=0.008",transform=ax.transAxes,
                fc=color,ec="none" if loop else "#9caab1",linewidth=1,linestyle="--",zorder=1))
            label=f"Loop {loop}" if loop else "Unrepaired"
            detail=f"pass {entry['first_pass']}" if loop else "through loop 8"
            ax.text((x+right)/2,y-.135,label,ha="center",va="top",fontsize=11,color=INK,weight="bold")
            ax.text((x+right)/2,y-.20,detail,ha="center",va="top",fontsize=9,color=MUTED)
        x=right
    ax.text(.045,.085,"Ouro saw one typo at a time. Shading marks the first pass that reached the clean-paraphrase threshold.",fontsize=10,color=MUTED)
    fig.savefig(out/"repair-sentence.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("--out",type=Path,default=Path("."))
    args=p.parse_args()
    summary=json.loads(args.summary.read_text())
    depth_chart(summary,args.out)
    sentence_chart(summary,args.out)
