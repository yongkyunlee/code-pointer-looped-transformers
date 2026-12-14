"""Render the retention curves and four-bit intervention results from the audited summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

GROUPS = [
    ("shared","Shared, all visits","#166d90","o","-"),
    ("first","Shared, first visit","#a64d79","s",":"),
    ("one","Regular, one layer","#a0661c","^","--"),
    ("six","Regular, six layers","#25826b","D","-."),
]
PANELS = [("digits","digit","Llama · 320 digit questions"),
          ("maze","exact","Maze · 128 exact paths × 8 seed pairs"),
          ("life","cell","Life · 64 boards × 4 seed pairs, cell accuracy")]


def plot(summary, out):
    curves = summary["curves"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(3,2,figsize=(10.8,10),layout="constrained")
    for row,(task,ep,title) in enumerate(PANELS):
        selected = [r for r in curves if r["task"]==task and r["endpoint"]==ep and r["matrix"]=="average" and r["seed"]=="mean"]
        for col,field in enumerate(["fraction","exposure"]):
            ax=axes[row,col]
            ax.set_title(title if col==0 else title.split(" · ")[0]+" · exposure adjusted",loc="left",fontweight="bold")
            ax.axhline(100,color="#bbc1c4",linewidth=.9)
            for group,label,color,marker,style in GROUPS:
                pts=sorted((100*r[field],100*r["retention"]) for r in selected if r["group"]==group and r["retention"] is not None)
                ax.plot([p[0] for p in pts],[p[1] for p in pts],style,marker=marker,markersize=4,
                        color=color,label=label,lw=1.7)
            if col:
                band=summary["bands"][task+"-"+ep]["mean"]["points"]
                if band:
                    ax.vlines([100*b["exposure"] for b in band],[100*b["lower"] for b in band],
                              [100*b["upper"] for b in band],color="#596164",alpha=.35,linewidth=6,zorder=0)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}%"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:g}%"))
            ax.tick_params(axis="x", which="minor", length=2)
            ax.grid(axis="y",alpha=.2)
            ax.set_xlabel("Noise / matrix norm" if col==0 else "Noise / matrix norm × uses")
            if not col:
                ax.set_ylabel("Clean accuracy retained")
        # Match the vertical scale of each paired comparison.
        lim=[a.get_ylim() for a in axes[row]]
        for a in axes[row]:
            a.set_ylim(min(l[0] for l in lim),max(l[1] for l in lim))
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(out/"retention.png",dpi=165)
    plt.close(fig)
    # Use the shared measurement positions for the primary figure. The regular
    # controls bracket the shaded interval after interpolation in log exposure.
    points=summary["bands"]["digits-digit"]["mean"]["points"]
    xs=[100*p["exposure"] for p in points]
    fig,ax=plt.subplots(figsize=(7.2,3.6),layout="constrained")
    full=summary["bands"]["digits-digit"]["mean"]["interpolated"]
    region=[r for r in full if xs[0]-1e-8<=100*r["exposure"]<=xs[-1]+1e-8]
    ax.fill_between([100*r["exposure"] for r in region],[100*r["lower"] for r in region],
                    [100*r["upper"] for r in region],color="#cbdad6",label="Range between regular controls")
    for edge in ("lower","upper"):
        ax.plot([100*r["exposure"] for r in region],[100*r[edge] for r in region],color="#53736c",lw=.9)
    ys=[100*r["shared"] for r in points]
    ax.plot(xs,ys,"o-",color="#166d90",label="Shared matrix, four visits")
    for x,y,p in zip(xs,ys,points):
        ax.vlines(x,100*p["upper"],y,colors="#777777",linestyles="dotted")
        ax.annotate(f"{p['distance_pp']:+.2f} pp",(x,y),xytext=(0,7),
                    textcoords="offset points",ha="center",color="#135575",fontsize=10)
    ax.axhline(100,color="#777777",lw=.7,ls="--",zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(xs,[f"{x:g}%" for x in xs],minor=False)
    ax.minorticks_off()
    ax.set_xlim(xs[0]/1.2,xs[-1]*1.2)
    ax.set_ylim(min(100*r["lower"] for r in region)-.12,max(ys)+.26)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:g}%"))
    ax.grid(axis="y",alpha=.16)
    ax.set_ylabel("Clean digit accuracy retained")
    ax.set_xlabel("Noise / matrix norm × uses")
    ax.legend(loc="upper left",frameon=False)
    fig.savefig(out/"exposure-band.png",dpi=165)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    for ax,(task,ep,title) in zip(axes,PANELS):
        order=["q","k","v","o","up"]
        if task=="digits":
            order.append("gate")
        order.extend(["down","average"])
        for i,(group,label,color,marker,_) in enumerate(GROUPS):
            rows={r["matrix"]:r for r in curves if r["task"]==task and r["endpoint"]==ep and r["seed"]=="rtn" and r["group"]==group}
            ax.scatter([100*rows[m]["retention"] for m in order],[j+(i-1.5)*.13 for j in range(len(order))],
                       color=color,marker=marker,s=29,label=label)
        ax.set_title({"digits":"Llama · digit","maze":"Maze · exact path","life":"Life · cell"}[task],loc="left",fontweight="bold")
        ax.set_yticks(range(len(order)),order)
        ax.invert_yaxis()
        ax.axvline(100,color="#aaa",lw=.8)
        ax.grid(axis="x",alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}%"))
        ax.set_xlabel("Clean accuracy retained")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(out/"four-bit.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("summary",type=Path)
    parser.add_argument("--out",type=Path,default=Path("."))
    args=parser.parse_args()
    plot(json.loads(args.summary.read_text()),args.out)
