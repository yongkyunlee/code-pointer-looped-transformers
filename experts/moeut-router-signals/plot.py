"""E2-E4 figures from the Kaggle outputs e2-244M.json, e2-1040M.json and e3-regular.json beside this file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

HERE = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SIGNALS = {"maxprob": "Head top-1 probability", "weight": "Router gate weight", "margin": "Router gate margin",
           "neg_entropy": "Router gate entropy", "overlap": "Route overlap with previous pass"}
DOMAINS = ("Prose", "Python", "JSON", "Math")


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


def exit_figure(runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(5.4 * len(runs), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (name, r) in zip(axes, runs.items()):
        style(ax, "both")
        e2 = r["e2"]
        fixed = np.array(e2["fixed"])
        target = fixed[-1, 2] + 0.05
        for color, (key, label) in zip(SERIES, SIGNALS.items()):
            rows = np.array(e2[key])
            ax.plot(rows[:, 1], rows[:, 2], color=color, linewidth=2, label=label)
        ax.plot(fixed[:, 1], fixed[:, 2], color=MUTED, linestyle="none", marker="o", markersize=6,
                markeredgecolor="white", label="Fixed pass for every token")
        o = e2["oracle"][0]
        ax.plot([o[1]], [o[2]], color=TEXT, marker="*", markersize=13, linestyle="none",
                markeredgecolor="white", label="Oracle (top-1 settled)")
        ax.axhline(target, color=MUTED, linestyle="--", linewidth=1)
        ax.text(1.05, target, "pass-9 NLL + 0.05", color=MUTED, fontsize=8, va="bottom")
        lo = min(fixed[:, 2].min(), o[2])
        ax.set_ylim(lo - 0.05, min(fixed[0, 2], fixed[-1, 2] + 1.2))
        ax.set_xlim(1, 9.2)
        ax.set_title(f"MoEUT {name}: early exit by signal", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Mean passes used per token", color=TEXT, fontsize=9)
        ax.set_ylabel("Mean NLL (nats)", color=TEXT, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=7.5, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(HERE / "exit-signals.png", dpi=160)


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


def domain_figure(runs):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, key, chance, title in ((axes[0], "domain_acc", "chance_domain", "Domain from expert set"),
                                   (axes[1], "pass_acc", "chance_pass", "Pass from expert set")):
        style(ax)
        for i, (name, r) in enumerate(runs.items()):
            y = np.array(r["e4"][key]) * 100
            ax.plot(range(1, 10), y, color=SERIES[i], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", label=f"MoEUT {name}")
        ch = next(iter(runs.values()))["e4"][chance] * 100
        ax.axhline(ch, color=MUTED, linestyle="--", linewidth=1)
        ax.text(1, ch + 1, "chance", color=MUTED, fontsize=8)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Pass", color=TEXT, fontsize=9)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Held-out accuracy (%)", color=TEXT, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(HERE / "domain-pass-accuracy.png", dpi=160)

    fig, axes = plt.subplots(len(runs), 1, figsize=(10.4, 2.3 * len(runs)))
    axes = np.atleast_1d(axes)
    palette = np.array([to_rgb(c) for c in SERIES[:4]])
    for ax, (name, r) in zip(axes, runs.items()):
        pref = np.array(r["e4"]["layer0_pref"])  # [pass, expert]
        # Experts sorted by their pass-1 domain, then by how many passes keep that domain.
        order = np.lexsort((-(pref == pref[0]).sum(0), pref[0]))
        share = np.array(r["e4"]["layer0_share"])
        strength = np.clip((share - 0.25) / 0.5, 0, 1)[..., None]
        img = (1 - strength * (1 - palette[pref]))[:, order]
        ax.imshow(img, aspect="auto", interpolation="nearest", extent=(-0.5, pref.shape[1] - 0.5, 9.5, 0.5))
        ax.set_yticks(range(1, 10))
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_ylabel("Pass", color=TEXT, fontsize=9)
        ax.set_title(f"MoEUT {name}, first physical layer: domain that uses each expert most", color=TEXT,
                     fontsize=10, loc="left")
    axes[-1].set_xlabel("MLP expert, sorted by its pass-1 domain", color=TEXT, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(4)]
    axes[0].legend(handles, DOMAINS, frameon=False, fontsize=8, ncol=4, loc="lower right",
                   bbox_to_anchor=(1, 1.12), labelcolor=TEXT)
    fig.text(0.01, 0.005, "Hue: the domain with the highest use rate of the expert at that pass (use rate = share of the "
             "domain's tokens that select it).\nDepth: that domain's share of the four use rates (white = 25%, even; full = 75%+).",
             color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "domain-expert-map.png", dpi=160)


if __name__ == "__main__":
    runs, regular = load()
    exit_figure(runs)
    cache_figure(runs, regular)
    domain_figure(runs)
