"""Render registered figures from the audited summary."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(BASE/".cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

NAMES=dict(huginn="Huginn",llama4="Recurrent Llama 4",llama32="Recurrent Llama 32",
           parcae="Parcae",ouro="Ouro",regular="Regular Llama")
COLORS=dict(huginn="#147d72",llama4="#b04a32",llama32="#305c9b",parcae="#705080")
BLUE="#275c94"
ORANGE="#b45229"
GRAY="#747979"
RS=[2,4,8,16,32]

def style():
    plt.rcParams.update({"font.size":10,"axes.labelcolor":"#333333","axes.edgecolor":"#a5adae",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
                         "axes.titlelocation":"left","axes.titleweight":"bold","figure.facecolor":"white",
                         "savefig.facecolor":"white","legend.frameon":False,"font.family":"DejaVu Sans"})
def finish(fig,path):
    fig.savefig(path,dpi=170,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)

def paris(models,out):
    passed=[(n,models[n]["p1"]["display"]["probabilities"]) for n in ("huginn","llama4","llama32","parcae")
            if models[n].get("p1",{}).get("display",{}).get("probabilities")]
    fig,axs=plt.subplots(max(len(passed),1),2,figsize=(9.4,1.95*max(1,len(passed))+.9),squeeze=False,
                         gridspec_kw={"width_ratios":[1.25,1]})
    for (name,curves),row in zip(passed,axs):
        prob=np.array(curves)
        for ax,end in zip(row,[20,64]):
            ax.axvline(8,ls=":",color=GRAY)
            for j,color in enumerate([BLUE,ORANGE]):
                ax.plot(np.arange(end+1),prob[:end+1,j],color=color,lw=2)
            ax.set(xlim=(0,end),ylim=(-.02,1.02))
            ax.set_xticks([0,4,8,12,16,20] if end==20 else [0,8,16,32,48,64])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis="y",color="#e4e8e8")
        row[0].set_title(NAMES[name],fontsize=10)
        row[0].set_ylabel("Next-token probability")
    for ax in axs[-1]:ax.set_xlabel("Completed loops")
    fig.suptitle("France → Japan after loop 8",x=.055,ha="left",fontweight="bold",fontsize=15)
    fig.legend([Line2D([],[],color=c,lw=2) for c in [BLUE,ORANGE]],["Paris","Tokyo"],ncol=2,
               loc="upper right",bbox_to_anchor=(.98,1.01))
    fig.tight_layout(rect=(0,0,1,.94))
    finish(fig,out/"paris-tokyo.png")

def latencies(models,out):
    names=[name for name in ("huginn","llama4","llama32","parcae") if models[name]["p1"]["status"]=="measured"]
    fig,axs=plt.subplots(1,len(names),figsize=(3.15*len(names)+.8,3.45),sharey=True,squeeze=False)
    no_switch=0
    trials=0
    for ax,name in zip(axs[0],names):
        p=models[name]["p1"]
        cells=[p["by_swap"][str(r)]["new"] for r in RS]
        ax.plot(RS,[v["median"] for v in cells],"o-",lw=1.8,color=COLORS[name])
        ax.set_title(f"{NAMES[name]} (n={p['eligible']})",fontsize=10)
        ax.set_xscale("log",base=2)
        ax.set_xticks(RS,RS)
        ax.set_xlabel("Loop at swap")
        ax.grid(axis="y",color="#e4e8e8")
        no_switch+=sum(v["no_stable_switch"] for v in cells)
        trials+=sum(v["n"] for v in cells)
    axs[0,0].set_ylim(bottom=0)
    axs[0,0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True,nbins=6))
    axs[0,0].set_ylabel("Median additional loops\nto a stable switch")
    fig.suptitle("Switch latency by the loop at which the prompt changed",x=.055,ha="left",fontweight="bold",fontsize=14)
    fig.text(.055,.02,f"Swaps without a stable switch by loop 64: {no_switch:,} of {trials:,}.",fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.95))
    finish(fig,out/"latency.png")

def recovery(models,out):
    columns=["huginn","llama4","llama32","ouro","regular","parcae"]
    fig,axs=plt.subplots(2,3,figsize=(10.6,6.1),sharey=True)
    for n,ax in zip(columns,axs.flat):
        p=models[n]["p2"]
        ax.set_title(NAMES[n],fontsize=11)
        if p["status"]!="measured":
            ax.set_axis_off()
            ax.text(0,.8,"Nonfinite clean logits at loop 8.\nStopped before state wipes.",transform=ax.transAxes,color="#555555")
            continue
        data=p["by_wipe"]["8"]
        for key,color,ls in [("clean",GRAY,":"),("donor_last",ORANGE,"--"),("donor_all",BLUE,"-")]:
            series=data[key]["all"]
            values=np.array(series["correct"])/series["n"]
            ax.plot(np.arange(len(values)),values,color=color,ls=ls,lw=2)
        ax.set_xticks([0,2,4,6,8] if n=="regular" else [0,4,8,12,16,20,24])
        ax.set_xlabel("Layers after wipe" if n=="regular" else "Loops after wipe")
        ax.set_ylim(-.025,1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color="#e4e8e8")
    for ax in axs[:,0]:ax.set_ylabel("Gold answer first")
    handles=[Line2D([],[],color=c,ls=ls,lw=2) for c,ls in [(GRAY,":"),(ORANGE,"--"),(BLUE,"-")]]
    fig.legend(handles,["Clean","Donor · last position","Donor · every position"],loc="lower center",ncol=3)
    fig.suptitle("Recovery after a donor-state transplant at depth 8 · 300 prompts per model",x=.055,ha="left",fontweight="bold",fontsize=14)
    fig.tight_layout(rect=(0,.055,1,.95))
    finish(fig,out/"recovery.png")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path,nargs="?",default=BASE/"summary.json")
    p.add_argument("--out",type=Path,default=BASE)
    a=p.parse_args()
    style()
    data=json.loads(a.summary.read_text())["models"]
    paris(data,a.out)
    latencies(data,a.out)
    recovery(data,a.out)
