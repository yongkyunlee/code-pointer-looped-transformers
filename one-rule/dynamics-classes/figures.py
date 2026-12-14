"""Render the registered held-out rings and four paired seed means in each system."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from audit import Evidence, HERE
from dynamics import ARMS, CELLS, END, NATIVE, SEEDS, SYSTEMS

LABEL = {"diffusion": "Diffusion", "shift": "One-cell shift", "rule110": "Rule 110",
         "logistic": "Coupled logistic map"}
INK, MUTED = "#192c37", "#506373"
TEAL, BLUE, ORANGE = "#0d7462", "#394888", "#ed752f"
VALUES = LinearSegmentedColormap.from_list("ring_value", ["#f1f4f5", "#8dabb7", "#183e51"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                     "text.color": INK, "axes.edgecolor": "#c2cdd1", "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "savefig.facecolor": "white"})


def spacetime(data, out):
    fig, axs = plt.subplots(4, 3, figsize=(9.2, 9.8))
    fig.subplots_adjust(left=.18, right=.975, bottom=.102, top=.865, hspace=.27, wspace=.13)
    fig.text(.045, .957, "A 72-step forecast on one held-out ring", fontsize=20, weight="bold")
    fig.text(.045, .924, "Training seed 17 · test ring 0 · time runs down · dashed lines mark the end of training",
             fontsize=10.5, color=MUTED)
    for j, title in enumerate(("True", "Looped", "Regular")):
        axs[0, j].set_title(title, fontsize=12, pad=7)
    for i, system in enumerate(SYSTEMS):
        with data.arrays(f"raw/{system}.npz") as z:
            truth = z["truth"][:, 0, :]
        panels = [truth]
        for arm in ARMS:
            with data.arrays(f"raw/{system}-17-{arm}/outputs.npz") as z:
                values = z["outputs"][:, 0, :]
                panels.append((values >= 0).astype(float) if system == "rule110" else values)
        for j, values in enumerate(panels):
            ax = axs[i, j]
            rgb = VALUES(np.clip(values, 0, 1))[:, :, :3]
            rgb[np.abs(values-truth) > .25] = matplotlib.colors.to_rgb(ORANGE)
            ax.imshow(rgb, aspect="auto", interpolation="nearest", origin="upper",
                      extent=(-.5, CELLS-.5, END+.5, .5))
            ax.axhline(NATIVE+.5, color="white", lw=1.6, alpha=.95)
            ax.axhline(NATIVE+.5, color=INK, ls=(0, (3, 3)), lw=.75)
            ax.tick_params(length=2, pad=3, labelsize=8)
            ax.set_yticks([1, 36, END], labels=["1", "36", "72"] if j == 0 else [""]*3)
            ax.set_xticks([0, 31, 63], labels=["0", "31", "63"] if i == 3 else [""]*3)
            if j == 0:
                label = "Coupled\nlogistic map" if system == "logistic" else LABEL[system]
                ax.text(-.22, .50, label, transform=ax.transAxes, ha="right", va="center",
                        fontsize=10.5, weight="bold")
    fig.text(.58, .065, "Cell index", ha="center", fontsize=10)
    cax = fig.add_axes([.19, .025, .2, .012])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap=VALUES), cax=cax,
                 orientation="horizontal", ticks=[0, 1])
    cax.tick_params(length=2, labelsize=8, pad=1)
    fig.text(.085, .025, "Cell value", fontsize=10)
    fig.legend([Patch(facecolor=ORANGE)], ["Absolute cell error > 0.25"],
               loc="center left", bbox_to_anchor=(.53, .032), frameon=False, fontsize=10)
    fig.savefig(out/"space-time.png", dpi=170)
    plt.close(fig)


def dots(summary, out):
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 5.8))
    fig.subplots_adjust(left=.10, right=.97, bottom=.14, top=.77, hspace=.58, wspace=.23)
    fig.text(.055, .932, "When does the first cell miss by more than 0.25?", fontsize=18, weight="bold")
    fig.text(.055, .876, "Each dot averages 64 test rings for one training seed. Rings that survive count as 72 steps.",
             color=MUTED, fontsize=10)
    handles = [Line2D([], [], lw=0, marker="o", markersize=6, color=TEAL, label="Looped"),
               Line2D([], [], lw=0, marker="o", markerfacecolor="white", markeredgewidth=1.5,
                      markersize=8, color=BLUE, label="Regular"),
               Line2D([], [], lw=1.5, color="#8b5c15", ls=":", label="Exact logistic rule, perturbed input")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045, .866),
               frameon=False, ncol=3, fontsize=9.5)
    for i, (system, ax) in enumerate(zip(SYSTEMS, axs.flat)):
        rec = summary["systems"][system]
        ax.set_title(LABEL[system], fontsize=12, loc="left", pad=7)
        ax.axvline(NATIVE, lw=.9, color="#8b989d", ls="--", zorder=1)
        if system == "logistic":
            ax.axvline(rec["perturbed_exact"]["mean_horizon"], color="#8b5c15", lw=1.7, ls=":", zorder=2)
        for j, seed in enumerate(SEEDS):
            pair = rec["fits"][str(seed)]
            looped, regular = (pair[a]["mean_horizon"] for a in ARMS)
            ax.plot([looped, regular], [j, j], lw=1.7, color="#aebdc2", zorder=2)
            ax.plot(regular, j, "o", ms=8.5, mfc="white", mec=BLUE, mew=1.5, zorder=3)
            ax.plot(looped, j, "o", ms=5.0, mfc=TEAL, mec=TEAL, zorder=4)
        ax.set(xlim=(-1.5, 74), ylim=(3.65, -.65), yticks=range(4), yticklabels=[str(s) for s in SEEDS],
               xticks=[1, 8, 24, 48, 72])
        if i % 2 == 0:
            ax.set_ylabel("Seed", fontsize=9)
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#e1e7e9", lw=.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(.54, .055, "Mean first crossing step, capped at 72", ha="center", fontsize=10)
    fig.savefig(out/"horizons.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    data = Evidence(args.zip)
    args.out.mkdir(parents=True, exist_ok=True)
    spacetime(data, args.out)
    dots(json.loads(data.bytes("summary.json")), args.out)
