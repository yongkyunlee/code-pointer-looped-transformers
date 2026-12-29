"""Figures from summary.json (no drawn titles).

The PNGs here show every loop count that was run. The post copies show loops 1 to 4 and one count past the
trained depth, 8. They go to
figures/post-figures/out/. `figures.py post` writes only the post copies."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "figures/post-figures"))
import primer_figures as pf  # noqa: E402

plt = pf.plt
S = json.loads((HERE / "summary.json").read_text())
BASE = json.loads((HERE / "surface_baseline.json").read_text())  # post-hoc, see posthoc.py
MODELS = ["regular", "ouro", "llama4"]  # regular first, then read-once, then re-reading
COLORS = {"regular": pf.ORANGE_D, "ouro": pf.PLUM, "llama4": pf.BLUE_D}  # each model name in its own color
NAMES = {"ouro": "Ouro-1.4B", "llama4": "Recurrent Llama 4", "regular": "Regular Llama"}
POST = {"side-by-side.png": "31_loops_vs_written.png", "corrupted-steps.png": "32_corrupted_steps.png",
        "hidden-step-probes.png": "33_hidden_step_probes.png"}


def out(fig, name, post):
    path = pf.OUT / POST[name] if post else HERE / name
    # The post shows figures at half their pixel width, so its copies keep the exact canvas size.
    fig.savefig(path, dpi=200, **({} if post else dict(bbox_inches="tight", pad_inches=0.15)))
    plt.close(fig)
    print("wrote", path)


def counts(m, keys, post):
    """Sorted loop counts. The post copies keep 1 to 4 and 8; the regular model's 16 layers always stay."""
    ds = sorted(int(d) for d in keys)
    return [d for d in ds if d <= 4 or d == 8] if post and m != "regular" else ds


def side(post=False):
    """Accuracy grid: one row per answer format and loop count, one column per chain length."""
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("greens", ["#f1faf6", "#9fdcc3", pf.AQUA, "#0a4a33"])
    X0, CW, RH = 196, 58, 27  # left edge of the grid, cell width, row height
    rows, y = [], 62
    for m in MODELS:
        rows.append(("model", y, m))
        y += 22
        for fmt, label in (("direct", "Direct"), ("written", "Written")):
            rows.append(("format", y, label))
            for d in counts(m, S["side"][m][fmt], post):
                unit = "16 layers" if m == "regular" else f"{d} loop{'s' if d > 1 else ''}"
                rows.append(("cells", y, (unit, d == 4, S["side"][m][fmt][str(d)]["by_k"])))
                y += RH
            y += 7
        y += 25
    fig, ax = pf.canvas(680, y + 20)
    pf.text(ax, X0 + 4 * CW, 14, "Chain length (steps)", size=12.5, color=pf.INK2, ha="center")
    for k in range(1, 9):
        pf.text(ax, X0 + (k - 0.5) * CW, 38, str(k), size=pf.PANEL, weight="bold", ha="center")
    for kind, y0, v in rows:
        if kind == "model":
            pf.text(ax, 16, y0, NAMES[v], size=pf.PANEL, weight="bold", color=COLORS[v])
        elif kind == "format":
            pf.text(ax, 16, y0 + RH / 2 + 5, v, size=pf.BODY, va="baseline")
        else:
            unit, trained, by_k = v
            pf.text(ax, X0 - 12, y0 + RH / 2 + 5, unit, size=pf.BODY, va="baseline", ha="right", color=pf.INK if trained else pf.INK2,
                    weight="bold" if trained else "normal")
            for k in range(1, 9):
                acc = by_k[str(k)]
                ax.add_patch(pf.Rectangle((X0 + (k - 1) * CW + 1, y0 + 1), CW - 2, RH - 2, fc=ramp(acc), ec="none"))
                pf.text(ax, X0 + (k - 0.5) * CW, y0 + RH / 2 + 5, f"{100 * acc:.0f}%", size=pf.BODY, va="baseline", ha="center",
                        color="white" if acc >= 0.8 else pf.INK)
    note = "Each cell: correct answers on 40 chains. Bold: trained depth (4 loops)."
    pf.text(ax, 16, y - 4, note, size=pf.NOTE, color=pf.INK2)
    out(fig, "side-by-side.png", post)


def corrupted(post=False):
    """One horizontal bar per model and loop count, so every share is labeled at the post's width."""
    H, X0, W = 27, 118, 540
    models = MODELS
    top = max(v["follows_problem"] for m in models for v in S["t2"][m].values())
    bars = sum(len(counts(m, S["t2"][m], post)) for m in models)
    fig, ax = pf.canvas(680, 60 + 41 * len(models) + H * bars + (22 if post else 2))
    parts = [("follows_writing", pf.RED, "follows the written error"),
             ("follows_problem", pf.AQUA, f"follows the problem (at most {100 * top:.1f}%)"),
             ("other", "#dddbd2", "neither")]
    x = 16
    for (_, color, label), step in zip(parts, (226, 316, 0)):
        ax.add_patch(pf.Rectangle((x, 12), 18, 16, fc=color, ec="none"))
        pf.text(ax, x + 25, 25, label, size=pf.BODY, va="baseline")
        x += step
    y = 60
    for m in models:
        pf.text(ax, 16, y, NAMES[m], size=pf.PANEL, weight="bold", color=COLORS[m])
        y += 17
        for d in counts(m, S["t2"][m], post):
            v, x = S["t2"][m][str(d)], X0
            unit = "16 layers" if m == "regular" else f"{d} loop{'s' if d > 1 else ''}"
            pf.text(ax, X0 - 12, y + H / 2 + 5, unit, size=pf.BODY, va="baseline", ha="right",
                    color=pf.INK if d == 4 else pf.INK2, weight="bold" if d == 4 else "normal")
            for key, color, _ in parts:
                w = W * v[key]
                if w < 0.5:
                    continue
                ax.add_patch(pf.Rectangle((x, y + 2), w, H - 4, fc=color, ec="none"))
                if key != "follows_problem" and v[key] > 0.05:
                    pf.text(ax, x + w / 2, y + H / 2 + 5, f"{100 * v[key]:.0f}%", size=pf.BODY, va="baseline", ha="center",
                            weight="bold" if key == "follows_writing" else "normal",
                            color="white" if key == "follows_writing" else pf.INK)
                x += w
            y += H
        y += 24
    if post:
        pf.text(ax, 16, y + 4, "Bold: trained depth (4 loops).", size=pf.NOTE, color=pf.INK2)
    out(fig, "corrupted-steps.png", post)


def probes(post=False):
    """One row per value, one column per model, sized for the post's 680 pixels. The start value (near 100%
    everywhere) and the shuffled-label probes (6% to 17%) are left to the post's text."""
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 7.7), sharey=True, sharex="col")
    rows = [("first step b", "First computed value (b)", pf.PURPLE),
            ("input to last step", "Input to the last step (c)", pf.PURPLE),
            ("final answer", "Final answer (d)", pf.PURPLE)]
    for i, (key, label, color) in enumerate(rows):
        for j, m in enumerate(MODELS):
            ax, t = axes[i, j], S["t3"][m]
            depths = sorted(int(d) for d in t["depths"])
            if post and m != "regular":
                depths = [d for d in depths if d <= 8]
            probe = [t["depths"][str(d)][key]["probe"] for d in depths]
            base = BASE[key]["pooled"]
            ax.axhline(base, color=pf.INK2, lw=1.6, ls="--")
            ax.plot(depths, probe, "-", lw=2.8, color=color, solid_capstyle="round")
            if m != "regular":
                pf.ring(ax, 4, probe[3], color, "trained depth" if i == 0 else None, (0, 21))
            if key == "final answer":
                ax.plot(depths, [t["model_direct"][str(d)] for d in depths], "-", color=pf.AQUA, lw=2.8,
                        solid_capstyle="round", clip_on=False)
            if j == 0:
                ax.text(8, base - 0.03, f"{100 * base:.0f}%", fontsize=pf.BODY, color=pf.INK2, va="top", ha="center")
                ax.text(0, 1.06, label, transform=ax.transAxes, fontsize=pf.PANEL, weight="bold", color=pf.INK)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.set_xticks([1, 4, 8] if depths[-1] == 8 else [1, 4, 8, 12, 16])
            pf.chart(ax)
            if i == 2:
                ax.set_xlabel("Layer" if m == "regular" else "Loop", fontsize=12.5)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.9, bottom=0.17, hspace=0.36, wspace=0.12)
    for i, v in enumerate("bcd"):
        box = axes[i, 0].get_position()
        fig.text(0.012, (box.y0 + box.y1) / 2, f"{v} guessed correctly", fontsize=12, color=pf.INK2, rotation=90,
                 ha="left", va="center")
    for j, m in enumerate(MODELS):
        box = axes[0, j].get_position()
        fig.text((box.x0 + box.x1) / 2, 0.965, NAMES[m], fontsize=pf.PANEL, weight="bold", ha="center", color=COLORS[m])
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=pf.PURPLE, lw=2.8), Line2D([], [], color=pf.INK2, lw=1.6, ls="--"), Line2D([], [], color=pf.AQUA, lw=2.8)],
               ["probe on the hidden state", "probe on the prompt only", "model's own answer is correct"],
               handlelength=3, frameon=False, fontsize=12,
               loc="lower center", ncol=2, columnspacing=1.6)
    out(fig, "hidden-step-probes.png", post)


def setup():
    """Post figure 30: the prompt, the output and the check in each test, for one 3-step chain.
    Prompts follow tasks.py without the three solved examples; no measured data."""
    W, H = 680, 866
    fig, ax = pf.canvas(W, H)
    SIZE, CH = 11.5, 9.52  # Menlo point size and the width of one character in canvas pixels
    X = 118  # left edge of the content column
    PROBLEM = "Problem: a=4, b=a+3, c=b-2, d=c+1."

    def mono(x, y, s, **kw):
        pf.text(ax, x, y + 4.5, s, size=SIZE, va="baseline", family="Menlo", **kw)

    def label(y, s):
        pf.text(ax, 30, y, s, size=12, weight="bold")

    def prompt(y, end, wrong=()):
        """The prompt in one gray box; wrong lists the values in it that we changed."""
        s = f"{PROBLEM} {end}"
        label(y, "Prompt")
        pf.box(ax, X, y - 14, CH * len(s) + 16, 28, pf.GRAY_L, pf.GRAY, r=4, lw=1.1)
        for w in wrong:
            pf.box(ax, X + 8 + CH * s.index(w) - 2, y - 10, CH * len(w) + 4, 20, pf.RED_L, pf.RED, r=3, lw=1.1)
        mono(X + 8, y, s)

    def output(y, s, note=None):
        label(y, "Output")
        w = CH * len(s) + 16
        pf.box(ax, X, y - 14, w, 28, pf.PAPER, pf.INK2, r=4, lw=1.3)
        mono(X + 8, y, s)
        if note:
            pf.text(ax, X + w + 12, y, note, size=11.5, color=pf.INK2)

    def panel(y, h, name, question):
        pf.box(ax, 14, y, W - 28, h, "#ffffff", pf.AXIS, r=8, lw=1.1)
        pf.text(ax, 30, y + 22, name, size=pf.PANEL, weight="bold")
        pf.text(ax, 30, y + 44, question, size=12, color=pf.INK2)

    for x, fc, ec, s in [(30, pf.GRAY_L, pf.GRAY, "given to the model"),
                         (228, pf.PAPER, pf.INK2, "written by the model"),
                         (440, pf.RED_L, pf.RED, "wrong value we put in")]:
        pf.box(ax, x, 17, 22, 18, fc, ec, r=4, lw=1.3)
        pf.text(ax, x + 30, 26, s, size=11.5)

    y = 54
    panel(y, 290, "Test 1: loops or writing", "Can more loops replace the written steps?")
    pf.text(ax, 30, y + 74, "Direct format", size=12, color=pf.INK2, style="italic")
    prompt(y + 102, "Answer: d=")
    output(y + 136, "6")
    pf.text(ax, 30, y + 170, "Written format", size=12, color=pf.INK2, style="italic")
    prompt(y + 198, "Work:")
    output(y + 232, "b=7, c=5, d=6. Answer: d=6")
    label(y + 266, "We check")
    pf.text(ax, X, y + 266, "whether the final answer is 6, in each format and at each loop count", size=12)

    y = 358
    panel(y, 236, "Test 2: an error in the written steps", "Does the answer use the written steps or the problem?")
    prompt(y + 80, "Work: b=8, c=6, d=", wrong=("b=8", "c=6"))
    pf.text(ax, X, y + 108, "We wrote b=8 instead of 7, then c=6 from it.", size=11.5, color=pf.INK2)
    output(y + 140, "?", "one value for d")
    label(y + 178, "We check")
    for i, (v, how, c) in enumerate([("7", "6 + 1, so the model followed the written error", pf.RED),
                                     ("6", "5 + 1, so the model followed the problem", pf.AQUA)]):
        yy = y + 178 + 30 * i
        pf.box(ax, X, yy - 11, 28, 22, c, None, v, color="white", size=12, weight="bold", r=4)
        pf.text(ax, X + 38, yy, how, size=12)

    y = 608
    panel(y, 238, "Test 3: reading the unwritten steps", "Can a probe find each value inside the model?")
    prompt(y + 80, "Answer: d=")
    label(y + 122, "We read")
    pf.box(ax, X, y + 106, 362, 32, "#eef4fc", pf.BLUE, "hidden state of the last token, after each loop", size=11.5)
    pf.arrow(ax, X + 368, y + 122, X + 396, y + 122, ms=11)
    pf.box(ax, X + 402, y + 106, 72, 32, pf.PURPLE_L, pf.PURPLE, "probe", size=12)
    label(y + 164, "We check")
    pf.text(ax, X, y + 164, "whether the probe guesses each value correctly", size=12)
    for i, (v, name) in enumerate([("a=4", "start value"), ("b=7", "first computed"),
                                   ("c=5", "input to last step"), ("d=6", "final answer")]):
        x = X + 134 * i
        pf.box(ax, x, y + 180, 126, 46, pf.PURPLE_L, None, r=6)
        pf.text(ax, x + 63, y + 194, v, size=12, weight="bold", ha="center", family="Menlo")
        pf.text(ax, x + 63, y + 213, name, size=10.5, color=pf.INK2, ha="center")
    pf.save(fig, "30_written_steps_setup.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    only_post = "post" in args
    for f in [a for a in args if a != "post"] or ["setup", "side", "corrupted", "probes"]:
        if f == "setup":
            setup()
            continue
        if not only_post:
            globals()[f]()
        globals()[f](post=True)
