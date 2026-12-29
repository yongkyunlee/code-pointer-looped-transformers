"""Expert cache figure from the Kaggle outputs e2-244M.json, e2-1040M.json and e3-regular.json beside this file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def load():
    runs = {n: json.loads((HERE / f"e2-{n}.json").read_text()) for n in ("244M", "1040M") if (HERE / f"e2-{n}.json").exists()}
    regular = json.loads((HERE / "e3-regular.json").read_text()) if (HERE / "e3-regular.json").exists() else {}
    return runs, regular


def cache_figure(runs, regular):
    curves = {f"MoEUT {n} (looped)": r["e3"] for n, r in runs.items()}
    names = {"ibm-granite/granite-3.1-1b-a400m-base": "Granite-3.1 1B-A400M", "allenai/OLMoE-1B-7B-0924": "OLMoE-1B-7B"}
    curves.update({names[k]: v for k, v in regular.items() if "hit" in v})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    style(ax, "both")
    style(bx)
    for i, (label, c) in enumerate(curves.items()):
        h = np.array(c["hit"])
        ax.plot(h[:, 0] * 100, h[:, 1] * 100, color=SERIES[i], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label=label)
        share = c["distinct_per_token"] / c["stored"] * 100
        bx.barh(i, share, color=SERIES[i], height=0.6)
        bx.text(share + 0.3, i, f"{c['distinct_per_token']:.0f} of {c['stored']}", va="center", color=TEXT, fontsize=8)
    ax.set_title("Expert cache hit rate, decode order (LRU)", color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("Cache size (% of stored MLP experts)", color=TEXT, fontsize=9)
    ax.set_ylabel("Hit rate (%)", color=TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    bx.set_yticks(range(len(curves)), list(curves), fontsize=8, color=TEXT)
    bx.invert_yaxis()
    bx.set_title("Distinct experts per token", color=TEXT, fontsize=11, loc="left")
    bx.set_xlabel("% of stored MLP experts", color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "expert-cache.png", dpi=160)


if __name__ == "__main__":
    runs, regular = load()
    cache_figure(runs, regular)
