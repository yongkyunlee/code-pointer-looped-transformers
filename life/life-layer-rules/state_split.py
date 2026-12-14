"""Split each Life hidden state into the part the readout uses and the rest.

Run on the Mac CPU with ~/.venvs/loop-mac/bin/python state_split.py. Writes state-split.json,
which post-figures/primer_figures.py (state_split) draws as Figure 15 of post 40.

The readout is LayerNorm(32) followed by Linear(32, 1). LayerNorm removes the mean of a
cell's 32 numbers, divides by their spread and scales by its weight g. Up to that division,
the alive score changes only when the state moves along w * g with its mean removed, where w
is the Linear weight. That unit vector is the readout direction. Every other direction is
the rest of the state: the readout does not use it, and the next block reads it.

For each depth, cells are split by whether they are alive in the generation that depth
outputs, as in layer_views.py, and the 32 numbers are averaged over the live cells and over
the dead cells. The "rest" axis is the direction, orthogonal to the readout direction, along
which those two averages move most across the eight depths (top singular vector of the
averages, each centered over depth). Every fit also stores the 32-number live and dead
averages at each depth (live_mean, dead_mean), and seed 17 stores a sample of single cells.
"""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import ARCHIVE, DEPTH, load  # noqa: E402
from layer_views import ARMS, BOARD_SEED, N_BOARDS, SEEDS, fit_name, run  # noqa: E402
from train import life_step  # noqa: E402

SIZE = 64
SAMPLE_SEED = 17
SAMPLE_BOARDS = 64
CELLS_PER_STATE = 120


def readout_direction(model):
    u = model.head[1].weight.detach().numpy()[0] * model.head[0].weight.detach().numpy()
    u = u - u.mean()
    return u / np.linalg.norm(u)


def split(hidden, truth, u, sample):
    alive = truth[1:DEPTH + 1].astype(bool)
    live = np.array([hidden[k][alive[k]].mean(0) for k in range(DEPTH)])
    dead = np.array([hidden[k][~alive[k]].mean(0) for k in range(DEPTH)])
    moves = np.concatenate([live - live.mean(0), dead - dead.mean(0)])
    rest = moves - np.outer(moves @ u, u)
    v = np.linalg.svd(rest, full_matrices=False)[2][0]
    if (live @ v)[-1] < (live @ v)[0]:
        v = -v
    out = dict(
        live_score=(live @ u).round(4).tolist(), dead_score=(dead @ u).round(4).tolist(),
        live_rest=(live @ v).round(4).tolist(), dead_rest=(dead @ v).round(4).tolist(),
        readout_share=round(float(((moves @ u) ** 2).sum() / (moves ** 2).sum()), 4),
        rest_axis_share=round(float(((moves @ v) ** 2).sum() / (moves ** 2).sum()), 4),
        min_score_gap=round(float((live @ u - dead @ u).min()), 4),
        max_live_distance=round(float(max(np.linalg.norm(a - b) for a in live for b in live)), 4),
        live_steps=np.linalg.norm(np.diff(live, axis=0), axis=1).round(4).tolist(),
        mean_live_norm=round(float(np.linalg.norm(live, axis=1).mean()), 4),
        live_mean=live.round(4).tolist(), dead_mean=dead.round(4).tolist())
    if sample:
        rng = np.random.default_rng(0)
        cells = {key: [] for key in ("live_score", "live_rest", "dead_score", "dead_rest")}
        for k in range(DEPTH):
            flat = hidden[k, :SAMPLE_BOARDS].reshape(-1, hidden.shape[-1])
            state = alive[k, :SAMPLE_BOARDS].reshape(-1)
            for name, mask in (("live", state), ("dead", ~state)):
                pick = flat[rng.choice(np.flatnonzero(mask), CELLS_PER_STATE, replace=False)]
                cells[f"{name}_score"].append((pick @ u).round(3).tolist())
                cells[f"{name}_rest"].append((pick @ v).round(3).tolist())
        out["cells"] = cells
    return out


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(BOARD_SEED)
    boards = (rng.random((N_BOARDS, 16, 16)) < .30).astype(np.uint8)
    truth = [boards]
    for _ in range(DEPTH):
        truth.append(life_step(truth[-1]))
    truth = np.stack(truth)

    fits = {}
    with ZipFile(ARCHIVE) as archive:
        for seed in SEEDS:
            for arm in ARMS:
                model, _ = load(archive, seed, SIZE, arm)
                hidden, _ = run(model, boards)
                name = fit_name(seed, SIZE, arm)
                fits[name] = split(hidden, truth, readout_direction(model), seed == SAMPLE_SEED)
                f = fits[name]
                print(name, "readout share %.3f" % f["readout_share"], "max live distance %.2f" % f["max_live_distance"],
                      "steps", " ".join(f"{s:.2f}" for s in f["live_steps"]), flush=True)
    (HERE / "state-split.json").write_text(json.dumps(
        dict(n_boards=N_BOARDS, board_seed=BOARD_SEED, size=SIZE, sample_seed=SAMPLE_SEED,
             sample_boards=SAMPLE_BOARDS, cells_per_state=CELLS_PER_STATE, fits=fits), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
