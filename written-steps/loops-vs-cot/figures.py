"""M14 figures from summary.json. Writes PNGs here and post copies (no drawn titles)."""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "post-figures"))
import primer_figures as pf  # noqa: E402

plt = pf.plt
S = json.loads((HERE / "summary.json").read_text())
BASE = json.loads((HERE / "surface_baseline.json").read_text())  # post-hoc, see posthoc.py
NAMES = {"ouro": "Ouro-1.4B", "llama4": "Recurrent Llama 4", "regular": "Regular Llama"}
POST = {"side-by-side.png": "44_loops_vs_written.png", "corrupted-steps.png": "45_corrupted_steps.png",
        "hidden-step-probes.png": "46_hidden_step_probes.png"}
SHADES = ["#c9dcf3", "#9cc0ea", "#6fa3e0", "#2a78d6", "#1d5aa6", "#123b70"]


def out(fig, name):
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    shutil.copy(HERE / name, pf.OUT / POST[name])
    print("wrote", name, "->", POST[name])


def side():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    for ax, m in zip(axes, ["ouro", "llama4", "regular"]):
        s = S["side"][m]
        ks = sorted(int(k) for k in next(iter(s["direct"].values()))["by_k"])
        depths = sorted(int(d) for d in s["direct"])
        for i, d in enumerate(depths):
            v = s["direct"][str(d)]["by_k"]
            color = pf.ORANGE if m == "regular" else SHADES[min(i, len(SHADES) - 1)]
            label = "direct, 16 layers" if m == "regular" else f"direct, {d} loop{'s' if d > 1 else ''}"
            ax.plot(ks, [v[str(k)] for k in ks], "-o", ms=3.5, lw=1.6, color=color, label=label)
        for d in sorted(int(d) for d in s["written"]):
            v = s["written"][str(d)]["by_k"]
            trained = d == (16 if m == "regular" else 4)
            ax.plot(ks, [v[str(k)] for k in ks], "--" if not trained else "-", marker="s", ms=4,
                    lw=2.4 if trained else 1.4, color=pf.INK if trained else pf.MUTED,
                    label="written steps" + ("" if m == "regular" else f", {d} loop{'s' if d > 1 else ''}"))
        ax.axhline(0.1, color=pf.GRAY, lw=1, ls=":")
        ax.set_title(NAMES[m], fontsize=12, color=pf.INK, loc="left")
        ax.set_xlabel("Steps in the chain (k)")
        ax.set_xticks(ks)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color=pf.GRID)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    axes[0].set_ylabel("Correct answers")
    fig.tight_layout()
    out(fig, "side-by-side.png")


def corrupted():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True, gridspec_kw={"width_ratios": [5, 5, 1.4], "wspace": 0.12})
    for ax, m in zip(axes, ["ouro", "llama4", "regular"]):
        t = S["t2"][m]
        depths = sorted(int(d) for d in t)
        x = range(len(depths))
        fw = [t[str(d)]["follows_writing"] for d in depths]
        fp = [t[str(d)]["follows_problem"] for d in depths]
        ot = [t[str(d)]["other"] for d in depths]
        ax.bar(x, fw, color=pf.BLUE, width=0.7, label="follows the written error")
        ax.bar(x, fp, bottom=fw, color=pf.AQUA, width=0.7, label="follows the problem")
        ax.bar(x, ot, bottom=[a + b for a, b in zip(fw, fp)], color=pf.GRAY_L, width=0.7, label="other")
        for xi, v in zip(x, fw):
            ax.text(xi, v / 2, f"{100 * v:.0f}%", ha="center", va="center", color="white", fontsize=9.5, weight="bold")
        ax.set_xticks(list(x), [str(d) for d in depths] if m != "regular" else ["16 layers"])
        ax.set_xlabel("Loops" if m != "regular" else "")
        ax.set_title(NAMES[m], fontsize=12, color=pf.INK, loc="left")
    axes[0].set_ylabel("Share of answers")
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(1.05, -0.18), ncol=3)
    out(fig, "corrupted-steps.png")


def probes():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    colors = {"start a": pf.GRAY, "first step b": pf.PURPLE, "input to last step": pf.BLUE, "final answer": pf.AQUA}
    for ax, m in zip(axes, ["ouro", "llama4", "regular"]):
        t = S["t3"][m]
        depths = sorted(int(d) for d in t["depths"])
        for name, c in colors.items():
            ax.plot(depths, [t["depths"][str(d)][name]["probe"] for d in depths], "-o", ms=3, lw=1.8, color=c,
                    label=f"probe: {name}")
        for name in ("input to last step", "final answer"):
            ax.axhline(BASE[name]["pooled"], color=colors[name], lw=1.3, ls="-.", alpha=0.9,
                       label=f"prompt-only probe: {name}")
        sh = [max(v["shuffled"] for v in t["depths"][str(d)].values()) for d in depths]
        ax.plot(depths, sh, ":", color=pf.MUTED, lw=1.4, label="probe, shuffled labels (max)")
        ax.plot(depths, [t["model_direct"][str(d)] for d in depths], "--", color=pf.INK, lw=1.6,
                label="model's own direct answer")
        ax.set_title(NAMES[m], fontsize=12, color=pf.INK, loc="left")
        ax.set_xlabel("Loop" if m != "regular" else "Layer")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=pf.GRID)
    axes[0].set_ylabel("Test accuracy (10 classes)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc="lower center", ncol=4)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    out(fig, "hidden-step-probes.png")


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["side", "corrupted", "probes"]):
        globals()[f]()
