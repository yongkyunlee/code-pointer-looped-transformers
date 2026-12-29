"""Draw post figure 21 from summary.json and the raw shards.

    python figures.py            # writes figures/post-figures/out/21_path_independence.png
    python figures.py OUT.png
"""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures/post-figures"))
import primer_figures as pf  # colors, type sizes and helpers shared by the post figures
from analyze import load, outcome, WIPE

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "summary.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
LOOPED = [m for m in ("llama4", "llama32", "huginn", "ouro") if S["models"].get(m, {}).get("status") == "measured"]
DATA = {m: load(m)[1] for m in LOOPED}
SWAP = {m: json.loads((ROOT / "raw" / m / "swapframe.json").read_text()) for m in LOOPED}
SW = "swap"  # frame read from the mixed state at loop 8, before the next loop (display only)
POST_NAMES = {"llama4": "Recurrent Llama 4, re-reading", "llama32": "Recurrent Llama 32, re-reading",
              "huginn": "Huginn, re-reading", "ouro": "Ouro, read-once"}


def counts(m, loop, t="1.0"):
    rows = DATA[m]
    c = {"home": 0, "taken": 0, "neither": 0}
    for r in rows:
        s = SWAP[m][r["id"]][t] if loop == SW else r["pre"][loop - 1] if loop <= WIPE else r["post"][t][loop - WIPE - 1]
        c[outcome(r, s)] += 1
    return c


def stacked_post(out):
    """Post figure 21: per model, the percent of the 300 questions that give each answer, loop 4 to 64, full swap at loop 8."""
    if not LOOPED:
        return
    loops = list(range(4, WIPE + 1)) + [SW] + list(range(WIPE + 1, 65))
    x = np.array([WIPE if L == SW else L for L in loops], float)
    models = [m for m in ("ouro", "llama4", "llama32", "huginn") if m in LOOPED]  # read-once first, as in figure 20
    colors = {"home": pf.AQUA, "taken": pf.RED, "neither": pf.GRAY}
    with plt.rc_context({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        fig, axes = plt.subplots(len(models), 1, figsize=(6.8, 1.62 * len(models) + 0.75), sharex=True)
        fig.subplots_adjust(left=0.13, right=0.965, top=0.9, bottom=0.085, hspace=0.42)
        for ax, m in zip(np.atleast_1d(axes), models):
            c = [counts(m, L) for L in loops]
            ax.stackplot(x, *[np.array([100 * q[k] / len(DATA[m]) for q in c]) for k in colors], colors=list(colors.values()), linewidth=0)
            ax.axvline(WIPE, color=pf.INK, lw=1.6, ls=(0, (3, 2)))
            ax.set_xscale("log", base=2)
            ax.set_xlim(4, 64)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100], labels=["0%", "50%", "100%"])
            pf.chart(ax)
            ax.grid(visible=False)
            ax.spines[["left", "bottom"]].set_visible(False)
            ax.set_title(POST_NAMES[m], fontsize=pf.PANEL, color=pf.PLUM if m == "ouro" else pf.BLUE_D, pad=6)
        axes[0].text(WIPE * 1.04, 1.055, "state swapped", transform=axes[0].get_xaxis_transform(), fontsize=pf.NOTE,
                     va="bottom", color=pf.INK2)
        axes[-1].set_xticks([4, 8, 16, 32, 64], labels=["4", "8", "16", "32", "64"])
        axes[-1].minorticks_off()
        axes[-1].set_xlabel("Loop", fontsize=12.5)
        fig.text(0.022, 0.49, "Percent of 300 questions", fontsize=12.5, color=pf.INK2, rotation=90, ha="center", va="center")
        handles = [Patch(color=colors[k], label=lab)
                   for k, lab in zip(colors, ("Own answer", "Swapped-in answer", "Wrong for both"))]
        fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=pf.BODY, bbox_to_anchor=(0.115, 1.0),
                   handlelength=1.2)
        fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else pf.OUT / "21_path_independence.png"
    stacked_post(out)
    print("wrote", out)
