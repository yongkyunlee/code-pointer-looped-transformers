"""Measure the Life rule each layer applies, and test swapping regular layers.

Run on the Mac CPU with ~/.venvs/loop-mac/bin/python analyze.py.

Inputs are the 40 small-bank checkpoints (4 seeds x banks 4, 8, 16, 32, 64 x looped
and regular). Each layer's rule table is measured on fresh random boards. A cell
counts for layer k only when the readout after layer k-1 is correct on that cell and
its eight neighbors, so layer k starts from a correct local board.
"""
import argparse
import io
import json
import platform
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BANKS = HERE.parent / "life-small-banks"
sys.path.insert(0, str(BANKS))
from design import ARMS, PEAK_LR, SEEDS, SIDE, SIZES, STEPS, bank, digest, fit_id, packed  # noqa: E402
from train import OFFSETS, LifeTransformer, life_step  # noqa: E402

ARCHIVE = BANKS / "life-small-banks-results.zip"
DEPTH = 8
N_BOARDS = 1024
BOARD_SEED = 20261204
BATCH = 64


def neighbors(board):
    return sum(np.roll(board, (dy, dx), axis=(-2, -1)) for dy, dx in OFFSETS)


def local_ok(pred, truth):
    """True where a cell and its eight neighbors are all predicted correctly."""
    ok = pred == truth
    out = ok.copy()
    for dy, dx in OFFSETS:
        out &= np.roll(ok, (dy, dx), axis=(-2, -1))
    return out


def load(archive, seed, size, arm):
    folder = f"raw/matched/{fit_id((seed, size, arm, STEPS, PEAK_LR))}"
    data = archive.read(f"{folder}/checkpoint.pt")
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if (payload["seed"], payload["size"], payload["arm"]) != (seed, size, arm):
        raise ValueError(f"Wrong checkpoint identity in {folder}")
    model = LifeTransformer(arm)
    model.load_state_dict(payload["weights"], strict=True)
    return model.eval(), digest(data)


@torch.inference_mode()
def states(model, boards):
    """Hidden state before each block (index 0..7) and readout after each block (1..8)."""
    inputs, reads = [], []
    for start in range(0, len(boards), BATCH):
        x = torch.from_numpy(boards[start:start + BATCH]).float()
        state = model.start(x, DEPTH)
        ins, outs = [], []
        for step in range(1, DEPTH + 1):
            ins.append(state)
            state = model.advance(state, step)
            outs.append((model.read(state) >= 0).numpy().astype(np.uint8))
        inputs.append(torch.stack(ins))
        reads.append(np.stack(outs))
    return torch.cat(inputs, 1), np.concatenate(reads, 1)


def tabulate(prev_truth, out, mask):
    """Counts per (current state, live neighbors): cells and cells predicted alive."""
    case = prev_truth.astype(np.int64) * 9 + neighbors(prev_truth)
    cells = np.bincount(case[mask], minlength=18)
    alive = np.bincount(case[mask], weights=out[mask], minlength=18)
    return cells.astype(int).tolist(), alive.astype(int).tolist()


def rule_table_rows(reads, truth):
    rows = []
    for k in range(DEPTH):
        prev_pred = truth[0] if k == 0 else reads[k - 1]
        mask = local_ok(prev_pred, truth[k])
        cells, alive = tabulate(truth[k], reads[k], mask)
        correct = int(((reads[k] == truth[k + 1]) & mask).sum())
        rows.append(dict(layer=k + 1, eligible_cells=int(mask.sum()), correct_cells=correct,
                         case_cells=cells, case_alive=alive,
                         exact_boards=int((reads[k] == truth[k + 1]).all((-2, -1)).sum())))
    return rows


@torch.inference_mode()
def swap_matrix(model, inputs, reads, truth):
    """Rule accuracy when block j runs at position i, on that position's native input."""
    neighbors_index = None
    matrix = []
    for i in range(DEPTH):
        prev_pred = truth[0] if i == 0 else reads[i - 1]
        mask = local_ok(prev_pred, truth[i])
        row = []
        for j in range(DEPTH):
            outs = []
            for start in range(0, inputs.shape[1], BATCH):
                state = inputs[i, start:start + BATCH]
                if neighbors_index is None:
                    model.advance(state, 1)  # fills the neighbor cache
                    neighbors_index = model._neighbors[(state.device, SIDE, SIDE)]
                new = model.blocks[j](state, neighbors_index, model.gate)
                outs.append((model.read(new) >= 0).numpy().astype(np.uint8))
            out = np.concatenate(outs)
            row.append(dict(correct=int(((out == truth[i + 1]) & mask).sum()), eligible=int(mask.sum()),
                            exact_boards=int((out == truth[i + 1]).all((-2, -1)).sum())))
        matrix.append(row)
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "summary.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()

    rng = np.random.default_rng(BOARD_SEED)
    boards = (rng.random((N_BOARDS, SIDE, SIDE)) < .30).astype(np.uint8)
    training = set()
    for seed in SEEDS:
        training |= {packed(b) for b in bank(seed)[:max(SIZES)]}
    overlap = sum(packed(b) in training for b in boards)
    if overlap:
        raise ValueError(f"{overlap} test boards appear in a training bank")
    truth = [boards]
    for _ in range(DEPTH):
        truth.append(life_step(truth[-1]))
    truth = np.stack(truth)

    # Replay gate: the original 64 test boards must give the archived generation-8 counts.
    gate_boards = (np.random.default_rng(481518).random((64, SIDE, SIDE)) < .30).astype(np.uint8)
    gate_truth = gate_boards
    for _ in range(DEPTH):
        gate_truth = life_step(gate_truth)
    archived = json.loads((BANKS / "summary.json").read_text())["fits"]

    result = dict(n_boards=N_BOARDS, board_seed=BOARD_SEED, density=.30, depth=DEPTH,
                  archive_sha256=digest(ARCHIVE.read_bytes()), fits={},
                  python=platform.python_version(), torch=torch.__version__)
    with ZipFile(ARCHIVE) as archive:
        for seed in SEEDS:
            for size in SIZES:
                for arm in ARMS:
                    name = fit_id((seed, size, arm, STEPS, PEAK_LR))
                    model, sha = load(archive, seed, size, arm)
                    _, gate_reads = states(model, gate_boards)
                    gate_exact = int((gate_reads[-1] == gate_truth).all((-2, -1)).sum())
                    if gate_exact != archived[name]["8"]:
                        raise ValueError(f"{name}: replay {gate_exact}/64, archive {archived[name]['8']}/64")
                    inputs, reads = states(model, boards)
                    fit = dict(checkpoint_sha256=sha, gate_exact_of_64=gate_exact,
                               layers=rule_table_rows(reads, truth))
                    if model.regular:
                        fit["swap"] = swap_matrix(model, inputs, reads, truth)
                    result["fits"][name] = fit
                    acc = [r["correct_cells"] / max(r["eligible_cells"], 1) for r in fit["layers"]]
                    print(name, gate_exact, " ".join(f"{a:.4f}" for a in acc), flush=True)
    result["seconds"] = round(time.monotonic() - started, 1)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("wrote", args.out, result["seconds"], "s")


if __name__ == "__main__":
    main()
