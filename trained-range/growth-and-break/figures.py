"""Plot measured finite growth, historical/new breaks, and matched-direction JVPs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ORDER=["ouro","huginn","llama4","llama8","llama16","llama32","regular","parcae","dory","nanbeige"]
NAMES={"ouro":"Ouro-1.4B","huginn":"Huginn-0125","regular":"Regular Llama · middle six",
       "parcae":"Parcae 1.3B","dory":"Dory 1.0 4B","nanbeige":"Nanbeige4.2-3B",
       **{f"llama{n}":f"Recurrent Llama {n}" for n in (4,8,16,32)}}
TEAL="#176879"
ORANGE="#af5100"
BLUE="#4856a1"


def render(summary, out, tangent=False):
    fig,axs=plt.subplots(5,2,figsize=(11.2,13.6))
    title=("Finite changes and Jacobian-vector products" if tangent else
           "State growth and the depth where answers broke")
    fig.suptitle(title,x=.075,y=.985,ha="left",fontsize=20,weight="bold")
    if tangent:
        handles=[Line2D([],[],color=TEAL,label="Finite change, same 10 prompts"),
                 Line2D([],[],color=BLUE,ls="--",label="Jacobian-vector product, 10 prompts")]
    else:
        handles=[Line2D([],[],color=TEAL,label="Geometric mean, 100 prompts (band = 95% bootstrap)"),
                 Line2D([],[],marker="o",color=TEAL,mfc="white",ls="none",label="First value above one"),
                 Line2D([],[],marker="D",color=ORANGE,ls="none",label="Answer break")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.066,.962),frameon=False,
               ncol=len(handles),fontsize=9)
    for ax,name in zip(axs.flat,ORDER,strict=True):
        data=summary["models"][name]
        horizon=data["horizon"]
        ax.set_title(NAMES[name],loc="left",fontsize=12,weight="bold",pad=6)
        if not data["gate_passed"]:
            ax.text(.5,.5,"Stopped at numerical gate",ha="center",transform=ax.transAxes)
            ax.set_axis_off()
            continue
        c=data["curve"]
        x=np.arange(1,horizon+1)
        ax.axhline(1,color="#60676d",lw=.8,ls=":")
        if tangent:
            for ys,col,style in ((c["finite_same_ten"],TEAL,"-"),(c["jvp_ten"],BLUE,"--")):
                ax.plot(x,ys,color=col,ls=style,lw=1.7)
        else:
            ax.fill_between(x,c["low"],c["high"],color=TEAL,alpha=.16,lw=0)
            ax.plot(x,c["geomean"],color=TEAL,lw=1.8)
            if c["crossing"] is not None:
                d=c["crossing"]
                ax.scatter(d,c["geomean"][d-1],s=37,edgecolor=TEAL,facecolor="white",zorder=4)
            b=data["answer_break"]
            if b["depth"] is not None:
                d=b["depth"]
                ax.axvline(d,color=ORANGE,ls=":",lw=.9)
                ax.scatter(d,c["geomean"][d-1],s=34,marker="D",color=ORANGE,zorder=5)
                label=f"break {d}"
            else:
                label=f"break > {horizon}" if b["status"]=="right-censored" else "baseline 0 correct"
            ax.set_title(label, loc="right",fontsize=10,color=ORANGE,pad=6)
        ax.set_yscale("log")
        if horizon>4: ax.set_xscale("log",base=2)
        ticks=[1,2,3,4] if horizon==4 else [1,2,4,8,16,32,64]
        ax.set_xticks(ticks,[str(t) for t in ticks])
        ax.set_xlim((.94,4.08) if horizon==4 else (.94,68))
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ymin,ymax=ax.get_ylim()
        if ymax/ymin < 10:
            tickvalues=[n for n in (0.25,0.5,1,2,3,4,5,6,8) if ymin <= n <= ymax]
            ax.set_yticks(tickvalues)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y",which="major",alpha=.14)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="both",labelsize=8)
    fig.subplots_adjust(left=.10,right=.97,bottom=.055,top=.912,hspace=.54,wspace=.22)
    fig.supxlabel("Loop or pass",y=.013,fontsize=12)
    fig.supylabel("Distance / injected distance",x=.018,fontsize=12)
    fig.savefig(out,dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=json.loads(a.summary.read_text())
    render(data,a.out/"growth-and-break.png")
    render(data,a.out/"jvp-check.png",tangent=True)
