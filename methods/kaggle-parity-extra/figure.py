"""Plot paired device agreement and the available historical Mac checks."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
NAMES={"huginn":"Huginn-0125","nanbeige":"Nanbeige4.2-3B","parcae":"Parcae 1.3B","dory":"Dory 4B"}


def draw(data,output):
    fig,ax=plt.subplots(1,2,figsize=(10.5,3.8),gridspec_kw={"width_ratios":[1,1.38]})
    for i,(key,name) in enumerate(NAMES.items()):
        row=data["models"][key]
        if row["pairs"]:
            rate=row["matches"]/row["pairs"]
            ax[0].barh(i,rate,height=.48,color="#286879")
            ax[0].text(.02,i,f"{row['matches']}/{row['pairs']}",va="center",color="white",fontsize=9)
        else:
            ax[0].text(.02,i,"Awaiting Kaggle",va="center",color="#5d676c",fontsize=10)
        cells=row["historical"]["mac"]
        labels=[("M0 FP32 complete","M0 IDs"),("M1 FP16 top1","M1 first token"),("M5 clean","M5 IDs¹")]
        parts=[f"{label}  {cells[k]['matches']}/{cells[k]['observed']}" for k,label in labels if k in cells]
        ax[1].text(0,i,"    ".join(parts) or "No saved predictions",va="center",fontsize=10)
    ax[0].axvline(.95,color="#ae5b36",ls="--",lw=1.1)
    ax[0].set(xlim=(0,1.04),xticks=[0,.5,1],yticks=list(range(4)),yticklabels=list(NAMES.values()))
    ax[0].xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax[1].set(xlim=(0,1),xticks=[],yticks=[])
    for a,title in zip(ax,("Kaggle vs. Mac · exact completions","Mac replay vs. archived observations")):
        a.set_ylim(3.5,-.5)
        a.set_title(title,loc="left",fontweight="bold",fontsize=12,pad=13)
        for s in ("top","left","right"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="both",length=0,pad=6)
    ax[1].spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=.17,right=.99,wspace=.12,bottom=.26,top=.85)
    fig.text(.08,.09,"Dashed line marks the 95% device gate.   ¹ M5 counts the saved Huginn clozes through their original stop token.",
             fontsize=9,color="#495963")
    fig.savefig(output,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw(json.loads((HERE/"summary.json").read_text()),HERE/"agreement.png")
