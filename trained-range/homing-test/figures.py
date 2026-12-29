"""Draw the state-swap figure from summary.json and the raw shards. Usage: python figures.py [OUT.png]"""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from analyze import load, outcome, WIPE

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "summary.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
TEAL, CORAL, GRAY = "#1D9E75", "#D85A30", "#888780"
COL = {"home": TEAL, "taken": CORAL, "neither": GRAY}
LOOPED = [m for m in ("llama4", "llama32", "huginn", "ouro") if S["models"].get(m, {}).get("status") == "measured"]
DATA = {m: load(m)[1] for m in LOOPED}
SWAP = {m: json.loads((ROOT / "raw" / m / "swapframe.json").read_text()) for m in LOOPED}
SW = "swap"  # frame read from the mixed state at loop 8, before the next loop (display only)


def counts(m, loop, t="1.0"):
    rows = DATA[m]
    c = {"home": 0, "taken": 0, "neither": 0}
    for r in rows:
        s = SWAP[m][r["id"]][t] if loop == SW else r["pre"][loop - 1] if loop <= WIPE else r["post"][t][loop - WIPE - 1]
        c[outcome(r, s)] += 1
    return c


POST_NAMES = {"llama4": "Recurrent Llama 4, re-reading", "llama32": "Recurrent Llama 32, re-reading",
              "huginn": "Huginn, re-reading", "ouro": "Ouro, read-once"}


def stacked_post(out):
    """Per model, how many of the 300 questions give each answer, loop 4 to 64, full swap at loop 8."""
    if not LOOPED:
        return
    loops = list(range(4, WIPE + 1)) + [SW] + list(range(WIPE + 1, 65))
    x = np.array([WIPE if L == SW else L for L in loops], float)
    fig, axes = plt.subplots(len(LOOPED), 1, figsize=(8.5, 1.8 * len(LOOPED) + 1.1), sharex=True)
    axes = np.atleast_1d(axes)
    keys = ("home", "taken", "neither")
    for ax, m in zip(axes, LOOPED):
        c = [counts(m, L) for L in loops]
        ys = [np.array([q[k] for q in c]) for k in keys]
        ax.stackplot(x, *ys, colors=[COL[k] for k in keys], alpha=.9, linewidth=0)
        ax.axvline(WIPE, color="#222", lw=1.4, ls=(0, (3, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xlim(4, 64)
        ax.set_ylim(0, len(DATA[m]))
        ax.set_yticks([0, 150, 300])
        ax.tick_params(labelsize=12)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.text(0.99, 0.5, POST_NAMES[m], transform=ax.transAxes, ha="right", va="center", fontsize=14,
                weight="bold", color="white")
    axes[0].text(WIPE * 1.02, len(DATA[LOOPED[0]]) * 1.04, "state swapped", fontsize=12.5, va="bottom", color="#222")
    axes[-1].set_xticks([4, 8, 16, 32, 64], labels=["4", "8", "16", "32", "64"])
    axes[-1].minorticks_off()
    axes[-1].set_xlabel("Loop", fontsize=13.5)
    fig.supylabel("Questions (of 300)", fontsize=13.5)
    handles = [Patch(color=COL[k], label=lab) for k, lab in zip(keys, ("Own answer", "Swapped-in answer", "Neither"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(.53, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=1.0)
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "state-swap.png"
    stacked_post(out)
    print("wrote", out)
