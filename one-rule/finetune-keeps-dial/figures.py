"""Render post-training accuracy on the same scale for the two primary siblings."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(summary, name, destination):
    model = summary["models"][name]
    values = np.array(model["mean_accuracy"])*100
    title = ("Recurrent Llama 4" if name=="llama4" else "Regular Llama")
    subtitle = ("Fine-tuned at four core passes" if name=="llama4" else "Fine-tuned at one middle-block pass")
    fig,ax = plt.subplots(figsize=(6.8,5.6),layout="constrained")
    img=ax.imshow(values,vmin=0,vmax=100,cmap="viridis",aspect="auto",interpolation="nearest")
    ax.set_xticks(range(6),summary["depths"])
    ax.set_yticks(range(8),summary["hops"])
    ax.set_xlabel("Core passes at test" if name=="llama4" else "Passes through the middle six layers at test")
    ax.set_ylabel("Hops in the question")
    ax.set_title(title+"\n"+subtitle,loc="left",fontsize=14,pad=10)
    for i in range(8):
        for j in range(6):
            ax.text(j,i,f"{values[i,j]:.1f}",ha="center",va="center",
                    color="white" if values[i,j]<48 else "#151515",fontsize=10)
    ax.axhline(3.5,color="white",linestyle="--",lw=1.6)
    colorbar=fig.colorbar(img,ax=ax,shrink=.83,ticks=[0,25,50,75,100])
    colorbar.set_label("Correct next token (%)")
    fig.text(0.02,0.005,"Three-seed mean. Training questions had one to four hops.",fontsize=9)
    # Keep the footer separate from the axis labels with the constrained layout.
    fig.get_layout_engine().set(rect=(0,0.047,1,.95))
    fig.savefig(destination/f"{name}-heatmap.png",dpi=175,metadata={"Software":"M6 figures"})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads(args.summary.read_text())
    for name in ("llama4","regular"):
        draw(summary,name,args.output)
