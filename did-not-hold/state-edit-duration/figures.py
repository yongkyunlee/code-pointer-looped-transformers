"""Figures from summary.json only. Usage: python figures.py [SUMMARY] [OUTDIR]."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
S = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "summary.json").read_text())
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "m11b", "svg.fonttype": "none"})
BLUE, ORANGE, GRAY, TEAL, CORAL = "#185FA5", "#D85A30", "#888780", "#0F6E56", "#993C1D"


def eff(m, a):
    b = S[m][a]["counterfactual"]
    return b["rate"] * 100, [b["ci95"][0] * 100, b["ci95"][1] * 100]


def line(ax, m, arms, xs, color, label, style="-"):
    ys, lo, hi = zip(*[(e[0], e[1][0], e[1][1]) for e in (eff(m, a) for a in arms)])
    ax.plot(xs, ys, style, color=color, marker="o", label=label)
    ax.fill_between(xs, lo, hi, color=color, alpha=.12, linewidth=0)


fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
line(a, "llama4", [f"single/{v}" for v in range(1, 5)], range(1, 5), BLUE, "Edit at one loop")
line(a, "llama4", [f"prefix/{k}" for k in range(1, 5)], range(1, 5), BLUE, "Edit at loops 1 to k", "--")
line(a, "llama4", [f"cut-single/{v}" for v in range(1, 4)], range(1, 4), ORANGE, "One loop, prompt input cut after it")
a.set(xticks=range(1, 5), xlabel="Loop k (native depth 4)", ylabel="Answers giving the donor's answer (%)", ylim=(-3, 103),
      title=f"Recurrent Llama 4 (n = {S['n_facts']})")
a.legend(frameon=False, fontsize=9)
line(b, "regular", [f"single/{l}" for l in range(1, 17)], range(1, 17), GRAY, "Edit at one layer")
line(b, "regular", [f"prefix/{l}" for l in range(1, 17)], range(1, 17), GRAY, "Edit at layers 1 to l", "--")
b.set(xticks=range(1, 17), xlabel="Layer l (16 layers)", ylim=(-3, 103), title="Regular Llama sibling, same facts")
b.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "duration.png", dpi=160)

fig, ax = plt.subplots(figsize=(8.5, 3.9))
rows = [("Regular Llama, layer 1", "regular", "single/1"), ("Regular Llama, layer 4", "regular", "single/4"), ("Regular Llama, layer 10", "regular", "single/10"),
        ("Recurrent Llama, loop 1 (layer pass 10)", "llama4", "single/1"), ("Recurrent Llama, loop 1, input cut", "llama4", "cut-single/1"),
        ("Recurrent Llama, input cut only", "llama4", "cut-only/1")]
for i, (lab, m, arm) in enumerate(rows[::-1]):
    left = 0
    for o, c in (("original", TEAL), ("counterfactual", ORANGE), ("other", GRAY)):
        w = S[m][arm][o]["rate"] * 100
        ax.barh(i, w, left=left, color=c, label=o if i == 0 else None)
        if w >= 7:
            ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", color="white", fontsize=9)
        left += w
ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(0, 100), xlabel="Share of facts (%)")
ax.legend(["Original answer", "Donor's answer", "Other"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, 1.18), fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "outcomes.png", dpi=160)

if "france" in S:
    fr = S["france"]["llama4"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for arm, c, st in (("clean", GRAY, "-"), ("single/1", BLUE, "-"), ("prefix/4", BLUE, "--"), ("cut-only/1", ORANGE, ":"), ("cut-single/1", ORANGE, "-")):
        d = fr[arm]["visit_diffs"]
        ax.plot(range(1, len(d) + 1), d, st, color=c, marker="o", label=f"{arm} → {fr[arm]['outcome']}")
    ax.axhline(0, color="black", lw=.6)
    ax.set(xticks=range(1, 5), xlabel="Loop", ylabel="logit(Tokyo) − logit(Paris)", title="“The capital of France is”, Japan's state patched in")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, .5))
    fig.tight_layout()
    fig.savefig(OUT / "france-logits.png", dpi=160)


def card():
    n = S["n_facts"]
    ex = S["exploratory_not_preregistered"]
    tiles = [  # row, col, answer, count text, flipped?
        (0, 0, "Tokyo", f'{S["regular"]["single/1"]["counterfactual"]["count"]} of {n} flipped', True),
        (0, 1, "Paris", f'{ex["regular"]["late-all/10-16"]["original"]["count"]} of {n} stayed correct', False),
        (1, 0, "Tokyo", f'{ex["llama4"]["input"]["counterfactual"]["count"]} of {n} flipped', True),
        (1, 1, "Paris", f'{S["llama4"]["prefix/4"]["original"]["count"]} of {n} stayed correct', False)]
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    ax.text(8, 8.25, "We swapped one word inside an AI's head: France \u2192 Japan", ha="center", fontsize=28, weight="bold")
    ax.text(8, 7.6, "Question: \u201cThe capital of France is ___\u201d.  Did the AI answer Tokyo?", ha="center", fontsize=19, color="#444")

    def box(x, y, w, h, fc, ec, txt, sub=None, big=24, subsize=14):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2 + (0.28 if sub else 0), txt, ha="center", va="center", fontsize=big, weight="bold", color=ec)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.42, sub, ha="center", va="center", fontsize=subsize, color=ec)
    cols = [("Edit early", "before the model reads the fact"), ("Edit late", "after the model has read it")]
    for j, (t, sub) in enumerate(cols):
        ax.text(7.6 + j * 4.7, 6.8, t, ha="center", fontsize=20, weight="bold", color="#444441")
        ax.text(7.6 + j * 4.7, 6.35, sub, ha="center", fontsize=14, color="#666")
    rows = [("Regular AI", "early: layer 1\nlate: every layer from 10"), ("Looped AI", "early: the input it re-reads\nlate: after every loop")]
    for i, (name, how) in enumerate(rows):
        y = 3.85 - i * 2.45
        box(1.0, y, 4.2, 2.0, "#F1EFE8", "#444441", name, None, big=26)
        ax.texts[-1].set_position((3.1, y + 1.45))
        ax.text(3.1, y + 0.7, how, ha="center", va="center", fontsize=13, color="#444441", linespacing=1.5)
        for (ri, cj, ans, cnt, flip) in tiles:
            if ri != i:
                continue
            fc, ec = ("#FAECE7", CORAL) if flip else ("#E1F5EE", TEAL)
            box(5.6 + cj * 4.7, y, 4.0, 2.0, fc, ec, ans, cnt, big=30)
    ax.text(8, 0.85, "Looping did not protect the answer. Timing did: late edits barely moved either model.",
            ha="center", fontsize=16, weight="bold")
    ax.text(8, 0.42, f"Regular: Llama-3.2-1B sibling, 16 layers. Looped: the same Llama retrofitted to run a 6-layer core 4 times. {n} capital and continent facts.",
            ha="center", fontsize=12, color="#666")
    ax.text(8, 0.1, "The late regular arm and the re-read-input arm were added after the preregistered run.", ha="center", fontsize=12, color="#666")
    fig.savefig(OUT / "social-card.png")
    fig.savefig(OUT / "social-card.svg")


card()
print("figures written to", OUT)
