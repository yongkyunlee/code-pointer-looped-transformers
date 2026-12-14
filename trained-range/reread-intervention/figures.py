"""Render two directly labeled figures from the audited summary."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker, transforms
from matplotlib.patches import Rectangle
import numpy as np

from common import ALPHAS

ORANGE, BLUE, AQUA = "#eb6834", "#2a78d6", "#1baf7a"
INK, GRID = "#202936", "#d3d8dc"
STYLES = ["-", (0, (4, 1.8)), (0, (1.4, 1)), (0, (6, 1, 1, 1)), (0, (3, 1, 1, 1))]
OURO_TONES = [ORANGE, "#a64220", "#bc552c", "#843c26", "#d87c4f"]


def scale(ax):
    ax.set_yscale("log")
    ax.set_xlim(1, 65)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_xlabel("Complete loops", loc="left", labelpad=9)
    ax.set_ylabel("Distance from the unchanged run\n(× size of the added change)", size=10, color=INK, labelpad=8)
    ax.grid(which="major", color=GRID, linewidth=.45, linestyle="-")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(length=0, pad=5)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.4g}×"))
    ax.axhline(1, color="#89919a", linewidth=.9)


def growth(summary, dest):
    fig, axes = plt.subplots(2, figsize=(10, 7.8))
    fig.subplots_adjust(left=.15, right=.74, bottom=.085, top=.84, hspace=.62)
    fig.text(.06, .962, "Growth of a 0.1% state change", size=22, weight="bold", color=INK)
    fig.text(.06, .916, "Distance from the clean run divided by the injected distance · geometric mean over 100 prompts",
             size=10, color=INK)
    groups = [(list(ALPHAS), "Ouro-1.4B", OURO_TONES, STYLES),
              (["llama4-intact", "llama4-cut"], "Recurrent Llama 4", [BLUE, AQUA], ["-", "-"])]
    for ax, (keys, title, palette, styles) in zip(axes, groups, strict=True):
        scale(ax)
        ax.set_title(title, loc="left", size=13, weight="bold", color=INK, pad=9)
        series = []
        for k, col, style in zip(keys, palette, styles, strict=True):
            a = summary["arms"][k]
            if a["status"] != "measured":
                continue
            values = a["growth"]["geometric_mean"]
            positive = np.asarray(values, dtype=float)
            positive[positive <= 0] = np.nan
            ax.plot(range(1, 65), positive, color=col, linestyle=style, linewidth=1.7)
            label = f"α = {ALPHAS[k]:g}" if k in ALPHAS else ("Intact" if k.endswith("intact") else "Zero after 8")
            series.append((values[-1], label, col))
        if title == "Recurrent Llama 4":
            ax.axvline(8, color="#85909a", linewidth=.85)
        if not series:
            ax.text(.5, .5, "Stopped at gate", transform=ax.transAxes, ha="center")
            continue
        # Separate endpoint labels in axes space while keeping the leader at its measured value.
        ax.autoscale_view()
        fig.canvas.draw()
        endpoints = sorted(series)
        xy = transforms.blended_transform_factory(ax.transAxes, ax.transAxes)
        ys = [float(ax.transAxes.inverted().transform(ax.transData.transform((64, max(v, ax.get_ylim()[0]))))[1])
              for v, _, _ in endpoints]
        gap = .105
        labels = [min(max(y, .04 + gap*i), .98-gap*(len(ys)-1-i)) for i, y in enumerate(ys)]
        for i in range(1, len(labels)):
            labels[i] = max(labels[i], labels[i-1] + gap)
        for (end, name, col), y, ly in zip(endpoints, ys, labels, strict=True):
            ax.plot([.985, 1.045, 1.065], [y, ly, ly], transform=xy, color=col, lw=.8, clip_on=False)
            value = f"{end:,.0f}" if end >= 1000 else f"{end:.3g}"
            ax.text(1.078, ly, f"{name}   {value}×", transform=xy, va="center", size=10, color=INK)
    fig.align_ylabels(axes)
    fig.savefig(dest, dpi=170, facecolor="white")
    plt.close(fig)


def visible(token):
    return token.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")


def france(summary, dest):
    rows = [summary["arms"][k].get("france", {}).get("text", []) for k in ALPHAS]
    runs = []
    short = {}
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    for tokens in rows:
        start = 0
        bands = []
        for token, group in itertools.groupby(tokens):
            n = sum(1 for _ in group)
            word = visible(token)
            if token == " Paris" and n >= 10:
                word = f"{word}  {start+1}–{start+n}"
            if len(word) > n*1.65:
                if token not in short:
                    i = len(short)
                    short[token] = alphabet[i] if i < len(alphabet) else str(i+1)
                word = short[token]
            bands.append((start, n, token, word))
            start += n
        runs.append(bands)
    # A letter inside a narrow interval identifies the exact token in the key.
    items = [f"{code}  {visible(word)}" for word, code in short.items()]
    lines, used = [], 0
    for item in items:
        if not lines or used + len(item) + 5 > 116:
            lines.append([])
            used = 0
        lines[-1].append(item)
        used += len(item) + 5
    height = 3.9 + .25 * len(lines)
    fig = plt.figure(figsize=(13.5, height))
    ax = fig.add_axes([.115, (1.0+.25*len(lines))/height, .86, 1.6/height])
    fig.text(.04, 1-.4/height, "Ouro’s next token on the France prompt", size=21, weight="bold", color=INK)
    fig.text(.04, 1-.76/height, "“The capital of France is”   ·   Each band spans consecutive loops with the same top token.",
             size=11, color=INK)
    for i, bands in enumerate(runs):
        if not bands:
            ax.text(1, i, "Stopped at gate", va="center")
        for j, (start, length, token, label) in enumerate(bands):
            fill = ORANGE if token == " Paris" else ("#edf0f2" if j % 2 == 0 else "#d8dee3")
            ax.add_patch(Rectangle((start+.5, i-.40), length, .8, facecolor=fill, edgecolor="white", lw=.8))
            ax.text(start+.5+length/2, i, label, va="center", ha="center",
                    color="#191d22", fontsize=8.2, family="DejaVu Sans Mono")
    ax.set_yticks(range(len(rows)), [f"α = {v:g}" for v in ALPHAS.values()])
    ax.set_xlim(.5, 64.5)
    ax.set_ylim(len(rows)-.5, -.5)
    ax.set_xticks([1, 4, 8, 16, 23, 32, 40, 48, 56, 64])
    ax.set_xlabel("Complete loops", loc="left", labelpad=5)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=.45, linestyle="-")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, line in enumerate(lines):
        fig.text(.04, (.35+.25*(len(lines)-i))/height, "     ".join(line),
                 family="DejaVu Sans Mono", size=9, color=INK)
    fig.text(.04, .16/height, "␣ marks a space. Orange marks the token ␣Paris.", size=9, color=INK)
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    growth(data, args.out / "growth.png")
    france(data, args.out / "france-tokens.png")
