"""Figures for M12. Reads summary.json and the raw shards.
Usage: python figures.py [OUTDIR], or python figures.py post to write only post figure 21 (stacked_post)."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Patch
from analyze import load, outcome, WIPE, TS

ROOT = Path(__file__).resolve().parent
POST_ONLY = sys.argv[1:] == ["post"]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not POST_ONLY else ROOT
S = json.loads((ROOT / "summary.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "m12", "svg.fonttype": "none"})
TEAL, CORAL, GRAY = "#1D9E75", "#D85A30", "#888780"
COL = {"home": TEAL, "taken": CORAL, "neither": GRAY}
NAMES = {"llama4": "Recurrent Llama\n(trained at 4 loops)", "llama32": "Recurrent Llama\n(trained at 32 loops)",
         "huginn": "Huginn 3.5B\n(trained at ~32 loops)", "ouro": "Ouro 1.4B\n(reads the question once)", "regular": "Regular Llama"}
LOOPED = [m for m in ("llama4", "llama32", "huginn", "ouro") if S["models"].get(m, {}).get("status") == "measured"]
DATA = {m: load(m)[1] for m in LOOPED}
SWAP = {m: json.loads((ROOT / "raw" / m / "swapframe.json").read_text()) for m in LOOPED}
SW = "swap"  # frame read from the mixed state at loop 8, before the next loop (display only)
rng = np.random.default_rng(0)
JIT = {m: rng.normal(0, .012, (len(DATA[m]), 2)) for m in LOOPED}


def frame_points(m, loop, t="1.0"):
    rows = DATA[m]
    pts, cols = [], []
    for r in rows:
        s = SWAP[m][r["id"]][t] if loop == SW else r["pre"][loop - 1] if loop <= WIPE else r["post"][t][loop - WIPE - 1]
        pts.append((s[1], s[0]))
        cols.append(COL[outcome(r, s)])
    return np.array(pts) + JIT[m], cols


def counts(m, loop, t="1.0"):
    rows = DATA[m]
    c = {"home": 0, "taken": 0, "neither": 0}
    for r in rows:
        s = SWAP[m][r["id"]][t] if loop == SW else r["pre"][loop - 1] if loop <= WIPE else r["post"][t][loop - WIPE - 1]
        c[outcome(r, s)] += 1
    return c


def style(ax, title):
    ax.set(xlim=(-.06, 1.06), ylim=(-.06, 1.06), xticks=[0, .5, 1], yticks=[0, .5, 1])
    ax.set_title(title, fontsize=11)
    ax.text(.02, 1.02, "own answer", color=TEAL, fontsize=9, va="bottom")
    ax.text(.98, -.02, "swapped-in answer", color=CORAL, fontsize=9, ha="right", va="top")


def animation():
    if not LOOPED:
        return
    n = len(LOOPED)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.3))
    axes = np.atleast_1d(axes)
    scats, labels = [], []
    for ax, m in zip(axes, LOOPED):
        style(ax, NAMES[m])
        p, c = frame_points(m, 1)
        scats.append(ax.scatter(p[:, 0], p[:, 1], s=14, c=c, alpha=.7, linewidths=0))
        labels.append(ax.text(.5, .5, "", transform=ax.transAxes, ha="center", fontsize=9, color="#444"))
    axes[0].set_ylabel("Probability of its own answer")
    for ax in axes:
        ax.set_xlabel("Probability of the swapped-in answer")
    head = fig.suptitle("", fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .9))
    frames = list(range(1, WIPE + 1)) + [WIPE] * 3 + [SW] * 6 + list(range(WIPE + 1, 65)) + [64] * 8

    def update(k):
        loop = frames[k]
        for sc, lab, m in zip(scats, labels, LOOPED):
            p, c = frame_points(m, loop)
            sc.set_offsets(p)
            sc.set_color(c)
            q = counts(m, loop)
            lab.set_text(f"home {q['home']} · swapped {q['taken']} · neither {q['neither']}")
        if loop == SW:
            head.set_text("Swap: every question's thoughts replaced with another question's")
        elif loop < WIPE:
            head.set_text(f"Loop {loop}: each dot is one question")
        elif loop == WIPE:
            head.set_text("Loop 8: every dot has its own answer")
        else:
            head.set_text(f"Loop {loop}: {loop - WIPE} loops after the swap")
        return scats
    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(OUT / "homing.gif", writer=PillowWriter(fps=6), dpi=80)
    plt.close(fig)


POST_FIG = ROOT.parent.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers" / "21_path_independence.png"
POST_NAMES = {"llama4": "Recurrent Llama 4, re-reading", "llama32": "Recurrent Llama 32, re-reading",
              "huginn": "Huginn, re-reading", "ouro": "Ouro, read-once"}


def stacked_post(out=POST_FIG):
    """Post figure 21: per model, how many of the 300 questions give each answer, loop 4 to 64, full swap at loop 8."""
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


def strip():
    if not LOOPED:
        return
    loops = [WIPE, SW, WIPE + 1, 12, 24, 64]
    fig, axes = plt.subplots(len(LOOPED), len(loops), figsize=(2.6 * len(loops), 2.6 * len(LOOPED)), squeeze=False)
    for i, m in enumerate(LOOPED):
        for j, L in enumerate(loops):
            ax = axes[i, j]
            p, c = frame_points(m, L)
            ax.scatter(p[:, 0], p[:, 1], s=8, c=c, alpha=.7, linewidths=0)
            ax.set(xlim=(-.06, 1.06), ylim=(-.06, 1.06), xticks=[], yticks=[])
            q = counts(m, L)
            ax.set_title(("loop 8, before swap" if L == WIPE else "right after swap" if L == SW else f"loop {L}") + f"\nhome {q['home']}/{len(DATA[m])}", fontsize=9)
            if j == 0:
                ax.set_ylabel(NAMES[m].replace("\n", " "), fontsize=9)
    fig.suptitle("y: probability of own answer, x: probability of swapped-in answer. Full swap at loop 8.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "homing-strip.png", dpi=150)
    plt.close(fig)


def shares():
    if not LOOPED:
        return
    fig, axes = plt.subplots(1, len(LOOPED), figsize=(3.3 * len(LOOPED), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, LOOPED):
        cv = S["models"][m]["curves"]["1.0"]
        x = np.arange(1, len(cv["home"]) + 1)
        for k, lab in (("home", "own answer"), ("taken", "swapped-in answer"), ("neither", "neither")):
            ax.plot(x, np.array(cv[k]) * 100, color=COL[k], label=lab)
        ax.set(title=NAMES[m], xlabel="Loops after the swap", xscale="log")
    axes[0].set_ylabel("Share of questions (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "shares.png", dpi=150)
    plt.close(fig)


def dose():
    fig, ax = plt.subplots(figsize=(6, 3.6))
    tv = [float(t) for t in TS]
    for m in LOOPED:
        ax.plot(tv, [S["models"][m]["at_loop24"][t]["home"]["rate"] * 100 for t in TS], marker="o", label=NAMES[m].replace("\n", " "))
    if S["models"].get("regular", {}).get("status") == "measured":
        ax.plot(tv, [S["models"]["regular"]["at_end"][t]["home"]["rate"] * 100 for t in TS], marker="s", color="black", ls="--", label="Regular Llama (final layer)")
    ax.set(xlabel="How much of the state was swapped (t)", ylabel="Own answer at loop 24 (%)", ylim=(-3, 103))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "dose.png", dpi=150)
    plt.close(fig)


def card():
    M = S["models"]
    rows = [m for m in ("llama4", "huginn", "ouro") if M.get(m, {}).get("status") == "measured"]
    if not rows:
        return
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    ax.text(8, 8.2, "Halfway through, we replaced an AI's thoughts with another question's", ha="center", fontsize=26, weight="bold")
    ax.text(8, 7.5, "16 loops later, did it answer its own question again?", ha="center", fontsize=19, color="#444")
    plain = {"llama4": ("Looped AI", "re-reads the question every loop"), "huginn": ("Bigger looped AI", "re-reads the question every loop"),
             "ouro": ("Looped AI", "reads the question only once")}
    for i, m in enumerate(rows):
        y = 5.6 - i * 2.05
        a = M[m]["at_loop24"]["1.0"]
        n = a["home"]["n"]
        name, sub = plain[m]
        ax.add_patch(FancyBboxPatch((1.0, y), 5.6, 1.6, boxstyle="round,pad=0.02,rounding_size=0.18", fc="#F1EFE8", ec="#444441", lw=1.5))
        ax.text(3.8, y + 1.0, name, ha="center", va="center", fontsize=22, weight="bold", color="#444441")
        ax.text(3.8, y + .45, sub, ha="center", va="center", fontsize=14, color="#444441")
        good = a["home"]["rate"] >= .5
        fc, ec = ("#E1F5EE", TEAL) if good else ("#FAECE7", CORAL)
        ax.add_patch(FancyBboxPatch((7.2, y), 7.8, 1.6, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.5))
        ax.text(11.1, y + 1.0, "Found its way back" if good else "Stayed lost", ha="center", va="center", fontsize=24, weight="bold", color=ec)
        base = M[m]["at_loop24"]["0.0"]["home"]["count"]
        ax.text(11.1, y + .48, f"{a['home']['count']} of {n} back to their own answer, {a['taken']['count']} took the other answer",
                ha="center", va="center", fontsize=13.5, color=ec)
        if base < n:
            ax.text(11.1, y + .17, f"Without any swap, {base} of {n} still had their answer at this loop", ha="center", va="center", fontsize=11.5, color=ec)
    ax.text(8, 0.55, "Looped AI: Recurrent Llama-3.2-1B (4 loops). Bigger looped AI: Huginn-0125 (3.5B). Reads once: Ouro-1.4B.",
            ha="center", fontsize=12, color="#666")
    ax.text(8, 0.2, "Thoughts replaced at loop 8, at every word position. Questions: capitals, opposites, translations and sums.",
            ha="center", fontsize=12, color="#666")
    fig.savefig(OUT / "social-card.png")
    fig.savefig(OUT / "social-card.svg")
    plt.close(fig)


if __name__ == "__main__":
    if POST_ONLY:
        stacked_post()
        print("wrote", POST_FIG.name)
    else:
        for f in (strip, shares, dose, card, animation):
            f()
        print("figures written to", OUT)
