"""Look inside each Life layer: the hidden-state format it writes and the neighbors it attends to.

Run on the Mac CPU with ~/.venvs/loop-mac/bin/python layer_views.py. Writes views.json,
hidden-state-colors.png and neighbor-attention.png.

Format. For every layer, cells are grouped by their state and live-neighbor count in the
generation that layer outputs. The mean hidden state of each group is that layer's
encoding of the case. Cosine similarity between two layers' encodings of the same cases
measures whether they use the same format.

Attention. Each block attends from a cell to its eight neighbors only. The analysis
records the weight on the most-attended neighbor (an even split gives 1/8) and the share
of weight on live neighbors.
"""
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import ARCHIVE, DEPTH, load, neighbors  # noqa: E402
from train import HEAD_WIDTH, OFFSETS, life_step  # noqa: E402

SEEDS = (17, 29, 43, 71)
SIZES = (4, 64)
ARMS = ("regular_every", "tied_every")
N_BOARDS = 512
BOARD_SEED = 20261204
MIN_CELLS = 20
TEAL, RUST, INK, MUTED, GRID = "#12645f", "#a83e21", "#1b2a28", "#5d6b67", "#dddddd"


def fit_name(seed, size, arm):
    return f"{seed}-{size}-{arm}-16384-0.002"


@torch.inference_mode()
def run(model, boards):
    """Hidden state after each block and attention inside each block."""
    x = torch.from_numpy(boards).float()
    state = model.start(x, DEPTH)
    model.advance(state, 1)
    index = model._neighbors[(state.device, boards.shape[1], boards.shape[2])]
    hidden, attention = [], []
    for step in range(1, DEPTH + 1):
        block = model.blocks[step - 1 if model.regular else 0]
        tokens = state.reshape(state.shape[0], -1, state.shape[-1])
        query, key_value = block.qkv(block.norm1(tokens)).split([HEAD_WIDTH, 2 * HEAD_WIDTH], dim=-1)
        keys = key_value[:, index].split(HEAD_WIDTH, dim=-1)[0]
        weights = ((query.unsqueeze(-2) * keys).sum(-1) / math.sqrt(HEAD_WIDTH)).softmax(-1)
        attention.append(weights.numpy())
        state = model.advance(state, step)
        hidden.append(state.numpy())
    return np.stack(hidden), np.stack(attention)


def case_of(board):
    return (board.astype(np.int64) * 9 + neighbors(board)).reshape(len(board), -1)


def centroids(hidden, truth):
    out = np.full((DEPTH, 18, hidden.shape[-1]), np.nan)
    for k in range(DEPTH):
        case = case_of(truth[k + 1]).reshape(-1)
        flat = hidden[k].reshape(-1, hidden.shape[-1])
        for c in range(18):
            if (case == c).sum() >= MIN_CELLS:
                out[k, c] = flat[case == c].mean(0)
    return out


def cosine_matrix(cents):
    m = np.zeros((DEPTH, DEPTH))
    for i in range(DEPTH):
        for j in range(DEPTH):
            ok = ~np.isnan(cents[i, :, 0]) & ~np.isnan(cents[j, :, 0])
            a, b = cents[i, ok], cents[j, ok]
            m[i, j] = np.mean((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
    return m


def attention_stats(attention, truth):
    rows = []
    for k in range(DEPTH):
        board = truth[k]
        live = np.stack([np.roll(board, (-dy, -dx), axis=(1, 2)) for dy, dx in OFFSETS], -1)
        live = live.reshape(len(board), -1, 8)
        a = attention[k]
        rows.append(dict(layer=k + 1, top_weight=float(a.max(-1).mean()),
                         live_share_by_count=[float((a * live).sum(-1)[live.sum(-1) == n].mean())
                                              for n in range(1, 5)]))
    return rows


def projection(hidden):
    """Top three principal components of all cells over all layers, scaled to 0..1."""
    flat = hidden.reshape(-1, hidden.shape[-1])
    mean = flat.mean(0)
    _, _, vt = np.linalg.svd(flat[::7] - mean, full_matrices=False)
    basis = vt[:3].T
    proj = (flat - mean) @ basis
    lo, hi = np.percentile(proj, 1, 0), np.percentile(proj, 99, 0)
    return lambda h: np.clip(((h - mean) @ basis - lo) / (hi - lo), 0, 1)


def color_figure(examples, path, board_index, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14.5, 9.6))
    top = fig.add_gridspec(2, DEPTH, left=.085, right=.99, top=.86, bottom=.47, hspace=.28, wspace=.07)
    labels = (("Regular", "Layer"), ("Looped", "Loop"))
    for row, (arm, (title, unit)) in enumerate(zip(ARMS, labels)):
        hidden, truth, to_rgb, _ = examples[arm]
        for k in range(DEPTH):
            ax = fig.add_subplot(top[row, k])
            ax.imshow(to_rgb(hidden[k, board_index]), interpolation="nearest")
            live = np.argwhere(truth[k + 1, board_index] == 1)
            ax.scatter(live[:, 1], live[:, 0], s=3.5, color="white", linewidths=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{unit} {k + 1}", fontsize=9.5, color=INK, pad=3)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if k == 0:
                ax.set_ylabel(title, fontsize=12, color=INK, labelpad=8)
    bottom = fig.add_gridspec(1, 2, left=.085, right=.99, top=.33, bottom=.06, wspace=.12)
    for col, (arm, (title, unit)) in enumerate(zip(ARMS, labels)):
        _, _, to_rgb, cents = examples[arm]
        swatch = np.ones((DEPTH, 18, 3))
        for k in range(DEPTH):
            for c in range(18):
                if not np.isnan(cents[k, c, 0]):
                    swatch[k, c] = to_rgb(cents[k, c])
        ax = fig.add_subplot(bottom[0, col])
        ax.imshow(swatch, aspect="auto", interpolation="nearest")
        ax.axvline(8.5, color="white", lw=4)
        ax.set_xticks(range(18), [str(i % 9) for i in range(18)], fontsize=8)
        ax.set_yticks(range(DEPTH), [f"{unit} {k + 1}" for k in range(DEPTH)], fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_title(f"{title}: one color per case, per {unit.lower()}", fontsize=11, color=INK, pad=20)
        ax.text(4, -.9, "dead cell, live neighbors", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.text(13, -.9, "live cell, live neighbors", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.5, .955, "The format each layer writes: regular layers change it, the loop keeps it",
             ha="center", fontsize=16, color=INK)
    fig.text(.5, .915, f"Seed {seed}, 64 training boards. Each cell's 32-number hidden state is shown as a color "
             "(top three principal components of that model's states, all layers pooled). White dots are live cells.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.text(.5, .415, "Below, each swatch is the average state of all cells in that case. Same color down a "
             "column means the same encoding at every depth. Blank: fewer than 20 cells.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def attention_figure(views, crops, path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cmap = LinearSegmentedColormap.from_list("teal", ["#f7f5ef", TEAL])
    panels = [("Regular, 64 boards", "Layer"), ("Looped, 64 boards", "Loop"), ("Regular, 4 boards", "Layer")]
    fig = plt.figure(figsize=(14.5, 10.2))
    top = fig.add_gridspec(3, DEPTH, left=.11, right=.99, top=.86, bottom=.43, hspace=.42, wspace=.12)
    for row, ((title, unit), rows) in enumerate(zip(panels, crops)):
        for k, crop in enumerate(rows):
            ax = fig.add_subplot(top[row, k])
            weights, live = crop
            grid = np.full((3, 3), np.nan)
            for (dy, dx), w in zip(OFFSETS, weights):
                grid[dy + 1, dx + 1] = w
            ax.imshow(np.nan_to_num(grid, nan=0), cmap=cmap, vmin=0, vmax=.45)
            for (dy, dx), w, alive in zip(OFFSETS, weights, live):
                ax.text(dx + 1, dy + 1, f"{w:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if w > .25 else INK, fontweight=700 if alive else 400)
                if alive:
                    ax.add_patch(plt.Rectangle((dx + .5, dy + .5), 1, 1, fill=False, ec=RUST, lw=1.8))
            ax.add_patch(plt.Rectangle((.5, .5), 1, 1, fc="#ffffff", ec=INK, lw=1))
            ax.text(1, 1, "?", ha="center", va="center", fontsize=10, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{unit} {k + 1}", fontsize=9, color=INK, pad=3)
            if k == 0:
                ax.set_ylabel(title, fontsize=10.5, color=INK, labelpad=8)
    fig.text(.5, .955, "Where each layer looks: an even split over the eight neighbors", ha="center", fontsize=16,
             color=INK)
    fig.text(.5, .915, f"Seed {seed}. For each layer, one dead cell with 3 live neighbors (outlined in red) in "
             "the board it receives. Numbers are attention weights. An even split is 0.125.",
             ha="center", fontsize=9.5, color=MUTED)

    ax = fig.add_axes((.11, .07, .88, .27))
    x = np.arange(1, DEPTH + 1)
    for arm, size, color, style in (("regular_every", 4, RUST, "-"), ("tied_every", 4, TEAL, "-"),
                                    ("regular_every", 64, RUST, ":"), ("tied_every", 64, TEAL, ":")):
        for s in SEEDS:
            stats = views[fit_name(s, size, arm)]["attention"]
            ax.plot(x, [100 * r["top_weight"] for r in stats], color=color, ls=style, lw=1.8, marker="o", ms=4,
                    alpha=.9)
    ax.axhline(12.5, color=MUTED, lw=1, ls="--")
    ax.text(.75, 10.6, "even split (12.5%)", va="center", fontsize=8.5, color=MUTED)
    ax.set(xticks=x, xlim=(.7, 8.4), ylim=(9, 70))
    ax.set_xlabel("Layer (regular) or loop (looped)", fontsize=10)
    ax.set_ylabel("Weight on the top neighbor (%)", fontsize=10)
    ax.set_title("All four seeds. Mean over cells of the largest of the eight attention weights.", fontsize=10,
                 color=MUTED, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.legend(handles=[Line2D([], [], color=RUST, lw=2, label="Regular, 4 boards"),
                       Line2D([], [], color=TEAL, lw=2, label="Looped, 4 boards"),
                       Line2D([], [], color=RUST, lw=2, ls=":", label="Regular, 64 boards"),
                       Line2D([], [], color=TEAL, lw=2, ls=":", label="Looped, 64 boards")],
              loc="upper left", frameon=False, fontsize=9, ncol=2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def crop_for(attention, truth, k, board_index=0):
    """Attention of the first dead cell with exactly 3 live neighbors in layer k's input board."""
    board = truth[k, board_index]
    candidates = np.argwhere((board == 0) & (neighbors(board) == 3))
    y, x = candidates[0]
    weights = attention[k, board_index, y * board.shape[1] + x]
    live = [int(board[(y + dy) % board.shape[0], (x + dx) % board.shape[1]]) for dy, dx in OFFSETS]
    return weights, live


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(BOARD_SEED)
    boards = (rng.random((N_BOARDS, 16, 16)) < .30).astype(np.uint8)
    truth = [boards]
    for _ in range(DEPTH):
        truth.append(life_step(truth[-1]))
    truth = np.stack(truth)

    views, examples, crops = {}, {}, {}
    with ZipFile(ARCHIVE) as archive:
        for seed in SEEDS:
            for size in SIZES:
                for arm in ARMS:
                    model, _ = load(archive, seed, size, arm)
                    hidden, attention = run(model, boards)
                    cents = centroids(hidden, truth)
                    name = fit_name(seed, size, arm)
                    views[name] = dict(format_cosine=cosine_matrix(cents).round(4).tolist(),
                                       attention=attention_stats(attention, truth))
                    if seed == SEEDS[0]:
                        crops[(size, arm)] = [crop_for(attention, truth, k) for k in range(DEPTH)]
                        if size == 64:
                            examples[arm] = (hidden, truth, projection(hidden), cents)
                    m = np.array(views[name]["format_cosine"])
                    top = [r["top_weight"] for r in views[name]["attention"]]
                    print(name, "min cos %.2f" % m.min(), "top weight", " ".join(f"{t:.2f}" for t in top),
                          flush=True)
    (HERE / "views.json").write_text(json.dumps(dict(n_boards=N_BOARDS, board_seed=BOARD_SEED, fits=views),
                                                indent=1, sort_keys=True) + "\n")
    color_figure(examples, HERE / "hidden-state-colors.png", 0, SEEDS[0])
    attention_figure(views, [crops[(64, "regular_every")], crops[(64, "tied_every")], crops[(4, "regular_every")]],
                     HERE / "neighbor-attention.png", SEEDS[0])


if __name__ == "__main__":
    main()
