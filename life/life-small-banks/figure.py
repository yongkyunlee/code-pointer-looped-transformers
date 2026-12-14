"""Plot the two held-out endpoints for every registered fit."""
from design import ARMS, GENERATIONS, PEAK_LR, SEEDS, SIZES, STEPS, fit_id


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#12645f", "#a83e21")
    labels = ("Looped", "Regular")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8, 4.9))
    fig.subplots_adjust(left=.08, right=.98, bottom=.20, top=.79, wspace=.08)
    for ax, generation in zip(axes, GENERATIONS):
        for index, size in enumerate(SIZES):
            for arm_index, arm in enumerate(ARMS):
                for i, seed in enumerate(SEEDS):
                    x = index + (arm_index - .5) * .39 + (i - 1.5) * .09
                    name = fit_id((seed, size, arm, STEPS, PEAK_LR))
                    count = summary["fits"][name][str(generation)]
                    ax.scatter(x, count, color=colors[arm_index], s=24, linewidths=0, zorder=3)
        ax.set(title=f"Generation {generation}", xticks=range(len(SIZES)), xticklabels=SIZES,
               xlabel="Distinct training boards", xlim=(-.48, len(SIZES)-.52), ylim=(-3, 67),
               yticks=(0, 16, 32, 48, 64))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=.7)
        if generation == 8:
            ax.axhline(64 * .95, color="#777777", ls=":", lw=1)
    axes[0].set_ylabel("Exact held-out boards (out of 64)")
    fig.suptitle("Life predictions after 16,384 updates", y=.97, fontsize=16)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in zip(colors, labels)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
    fig.text(.5, .045, "Within each color, seeds run left to right: 17, 29, 43, 71.   Dotted line: 95% at generation 8.",
             ha="center", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)
