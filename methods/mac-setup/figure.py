"""Plot exact agreement for every referenced model/depth/precision cell."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=json.loads((ROOT/"parity.json").read_text())
COLORS={"float16":"#16586E","float32":"#C45F31","bfloat16":"#7965A6","float16-acc32":"#66912D"}

fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True,layout="constrained")
names={"ouro":"Ouro","qwen":"Qwen","llama4":"Recurrent Llama","regular":"Regular Llama"}
for ax,name in zip(axes.flat,names):
    attempts=DATA["runs"][name]
    labels=[]
    for series,(precision,run) in enumerate(attempts.items()):
        cells=[c for c in run["cells"] if c["passed"] is not None]
        labels=[(c["arm"]+" " if name=="qwen" else "")+str(c["depth"])+(" (digit)" if c["source"]=="00zm" else "")
                for c in cells]
        points=[100*c["fraction"] if c["fraction"] is not None else float("nan") for c in cells]
        offset=(series-(len(attempts)-1)/2)*0.10
        ax.scatter([i+offset for i in range(len(cells))],points,s=35,label=precision,color=COLORS[precision],zorder=3)
    ax.axhline(95,linestyle="--",linewidth=1,color="#716A63")
    ax.set_ylim(-3,103)
    ax.set_xticks(range(len(labels)),labels,rotation=20 if name=="qwen" else 0)
    ax.set_title(names[name],loc="left")
    ax.set_xlabel("Passes")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=8,loc="center left",framealpha=0.85)
axes[0,0].set_ylabel("Agreement with Kaggle (%)")
axes[1,0].set_ylabel("Agreement with Kaggle (%)")
fig.suptitle("Mac MPS replay of archived Kaggle outputs",fontsize=16)
fig.savefig(ROOT/"parity.png",dpi=170)
