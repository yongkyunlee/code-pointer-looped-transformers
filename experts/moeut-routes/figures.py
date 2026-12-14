"""Render preregistered panels from audit summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec import SCALES


def render(summary, out, prompts):
    for name, result in summary["models"].items():
        if "r1" not in result:
            continue
        target = out / name
        target.mkdir(exist_ok=True)
        clean = result["r1"]["clean"]
        grid = np.asarray(clean["expert_grid"])
        experts = np.unique(grid)
        fig, axs = plt.subplots(1, 2, figsize=(9, max(4, len(experts) * 0.095)), sharey=True)
        for b, ax in enumerate(axs):
            matrix = (grid[b, :, :, None] == experts).any(axis=1).T
            ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"C4 document {prompts[b]['doc']} · token ID {prompts[b]['ids'][7]}")
            ax.set_xticks(range(len(grid[b])), range(1, len(grid[b]) + 1))
            ax.set_xlabel("Visit to physical layer 1")
        step = max(1, len(experts) // 28)
        axs[0].set_yticks(range(0, len(experts), step), experts[::step], fontsize=7)
        axs[0].set_ylabel("MLP expert ID")
        fig.suptitle(f"MoEUT {name} · experts selected at token eight")
        fig.tight_layout()
        fig.savefig(target / "expert-grid.png", dpi=150)
        plt.close(fig)

        names = list(clean["lenses"])
        fig, axes = plt.subplots(
            2, len(names), squeeze=False, figsize=(4.5 * len(names), 7.8), constrained_layout=True
        )
        for row, cond in enumerate(("clean", "shuffle")):
            for col, lens in enumerate(names):
                ax = axes[row, col]
                counts = np.array(result["r1"][cond]["lenses"][lens]["counts"])
                im = ax.imshow(counts, origin="lower", cmap="magma", interpolation="nearest")
                ax.set_title(f"{cond} text · {lens} lens")
                ticks = range(len(counts))
                ax.set_xticks(ticks, range(1, len(counts) + 1))
                ax.set_yticks(ticks, range(1, len(counts) + 1))
                ax.set(xlabel="Prediction settle visit", ylabel="MLP route settle visit")
                fig.colorbar(im, ax=ax, label="Tokens")
        fig.savefig(target / "settle-map.png", dpi=150)
        plt.close(fig)

        r2 = result["r2"]
        if r2["status"] == "complete":
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
            labels = r2["eligible"]
            arms = r2["arms"]
            matrices = {
                m: np.array([[row["delta_nll"] for row in tasks[t]] for t in labels], dtype=float)
                for m, tasks in arms.items()
            }
            limit = max(1e-6, np.nanmax([np.nanmax(abs(matrix)) for matrix in matrices.values()]))
            for ax, (mode, matrix) in zip(axes.ravel(), matrices.items()):
                im = ax.imshow(matrix, aspect="auto", cmap=plt.get_cmap("RdBu_r").with_extremes(bad="0.78"), vmin=-limit, vmax=limit)
                for y, x in zip(*np.where(~np.isfinite(matrix))):
                    ax.text(x, y, "NA", ha="center", va="center", fontsize=8)
                ax.set_yticks(range(len(labels)), labels)
                ax.set_xticks(range(matrix.shape[1]), range(1, matrix.shape[1] + 1))
                ax.set(xlabel="Intervention visit", title=mode)
            fig.colorbar(im, ax=axes.ravel().tolist(), label="Change in nats per scored token")
            fig.savefig(target / "tasks-by-visit.png", dpi=150)
            plt.close(fig)

        curve = result["r4"]["curve"]
        fig, (grid_ax, ax) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        grid_ax.imshow(
            result["nudge_grid"],
            aspect="auto",
            cmap="Blues",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            extent=(0.5, len(curve["relative_depth"]) + 0.5, 40.5, 0.5),
        )
        grid_ax.axhline(7.5, color="gray", linewidth=0.6)
        grid_ax.set(
            xlabel="Physical layer pass",
            ylabel="Token position",
            title="First prompt · 1% nudge at token eight",
        )
        for scale in SCALES:
            answers = curve["answer_change_share"][scale]
            ax.plot(
                curve["relative_depth"],
                curve["route_change_share"][scale],
                label=f"{100 * float(scale):g}% nudge · {answers:.0%} answers changed",
            )
        ax.set(
            xlabel="Fraction of native depth",
            ylabel="Share of token positions with a changed MLP set",
            title=f"MoEUT {name} · 100 prompts",
        )
        ax.legend()
        fig.savefig(target / "route-changes.png", dpi=150)
        plt.close(fig)
