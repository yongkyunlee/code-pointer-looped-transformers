"""Measure paths and a frozen frontier reader on the original maze generator."""

import argparse
import base64
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from data import FLOOR, make_maze
from evaluate import as_grid, features, fit_binary, selected_frames
from train import load_model


TEST_COUNTS = {9: 128, 17: 128, 33: 32, 65: 8}
TIED_EXITS = (2, 4, 8, 16, 32, 64)  # Executed blocks. One loop calls two blocks.
PROBE_N = 24


def hash_grid(example):
    return hashlib.sha256(example.grid.tobytes()).hexdigest()


def pack(mask):
    bits = np.packbits(mask.ravel(), bitorder="little")
    return base64.b64encode(bits.tobytes()).decode("ascii")


@contextmanager
def row_writer(path):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as output:
        def write(row):
            output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

        yield write
    temporary.replace(path)


def paths(model, split, size, metadata, write):
    count = 64 if split == "pilot" else TEST_COUNTS[size]
    depths = TIED_EXITS if model.kind == "tied" else (model.depth,)
    # Match A's batch shape at sizes 9 and 17. Limit quadratic attention
    # memory on larger boards without changing the set of keys seen by a query.
    batch_size = 1 if size == 65 else max(1, min(32, 12000 // size**2))
    for offset in range(0, count, batch_size):
        indices = range(offset, min(offset + batch_size, count))
        examples = [make_maze(size, split, index) for index in indices]
        grid = as_grid(examples, "cuda")
        records = [
            dict(metadata, split=split, size=size, index=index,
                 grid_sha256=hash_grid(e), distance=int(e.distance[e.goal]), truth_mask=pack(e.path))
            for index, e in zip(indices, examples)
        ]
        native = None
        for depth, state in selected_frames(model, grid, depths):
            logits = model.read(state)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite logits: size={size}, offset={offset}, blocks={depth}")
            predicted = (logits >= 0).cpu().numpy()
            if model.kind == "tied" and depth == 8:
                native = predicted
            for j, (record, e, p) in enumerate(zip(records, examples, predicted)):
                t = e.path
                row = dict(record, blocks=depth, pred_mask=pack(p),
                           tp=int((p & t).sum()), fp=int((p & ~t).sum()),
                           fn=int((~p & t).sum()), tn=int((~p & ~t).sum()),
                           erased_true=None, erased_false=None, added_true=None, added_false=None)
                if native is not None:
                    erased = native[j] & ~p
                    added = ~native[j] & p
                    row.update(erased_true=int((erased & t).sum()), erased_false=int((erased & ~t).sum()),
                               added_true=int((added & t).sum()), added_false=int((added & ~t).sum()))
                write(row)
    print(f"{metadata['recipe']} {split}: {count} boards at {size}x{size}", flush=True)


def fit_readers(model, depths):
    examples = [make_maze(17, "probe-fit", index) for index in range(PROBE_N)]
    floors = np.stack([e.grid == FLOOR for e in examples])
    distances = np.stack([e.distance for e in examples])[floors]
    if (distances < 0).any():
        raise ValueError("Kruskal maze contains an unreachable floor cell")
    readers = {}
    fixed4 = None
    for depth, state in selected_frames(model, as_grid(examples, "cuda"), depths):
        x = state.cpu().numpy()[floors]
        y = distances <= depth
        # On a finite set of 17x17 trees the 64-block target can saturate.
        # An unavailable refit does not affect either frozen reader.
        readers[depth] = fit_binary(x, y) if y.any() and not y.all() else None
        if depth == 8:
            fixed4 = fit_binary(x, distances <= 4)
    if readers[8] is None or fixed4 is None:
        raise ValueError("Missing frozen probe")
    return readers, fixed4


def probes(model, metadata, output):
    if model.kind == "tied":
        depths = (2, 4, 6, 8, 16, 32, 64)
    else:
        depths = tuple(range(1, 9)) + ((16, 32) if model.depth == 32 else ())
    readers, fixed4 = fit_readers(model, depths)
    frozen = readers[8]
    # The weights and the separate fit split make the decoder reusable.
    np.savez(output / "frontier-readers.npz", frozen=frozen, fixed4=fixed4,
             **{f"blocks_{k}": v for k, v in readers.items() if v is not None})
    examples = [make_maze(17, "probe-test", index) for index in range(PROBE_N)]
    records = [dict(metadata, size=17, index=i, split="probe-test", grid_sha256=hash_grid(e))
               for i, e in enumerate(examples)]
    with row_writer(output / "probe.jsonl") as write:
        for depth, state in selected_frames(model, as_grid(examples, "cuda"), depths):
            h = state.cpu().numpy()
            for record, e, board in zip(records, examples, h):
                floor = e.grid == FLOOR
                d = e.distance[floor]
                x = features(board[floor])
                positive = x @ frozen >= 0.5
                within4 = x @ fixed4 >= 0.5
                refit = None if readers[depth] is None else x @ readers[depth] >= 0.5
                for radius in np.unique(d):
                    selected = d == radius
                    write(dict(record, blocks=depth, distance=int(radius), n=int(selected.sum()),
                               frozen_positive=int(positive[selected].sum()),
                               fixed4_positive=int(within4[selected].sum()),
                               refit_positive=None if refit is None else int(refit[selected].sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", required=True, type=int, nargs="+", choices=TEST_COUNTS)
    parser.add_argument("--split", default="test", choices=("test", "pilot"))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.split == "pilot" and (args.sizes != [17] or args.probe):
        parser.error("The pilot measures path predictions on 17x17 boards.")
    if args.probe and 17 not in args.sizes:
        parser.error("The frontier probe uses 17x17 boards.")
    if not torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run measurement inside the Kaggle GPU notebook.")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(seed=args.seed, recipe=args.recipe,
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    model = load_model(args.checkpoint, "cuda")
    with torch.inference_mode():
        with row_writer(args.out / "paths.jsonl") as write:
            for size in args.sizes:
                paths(model, args.split, size, metadata, write)
        if args.probe:
            probes(model, metadata, args.out)


if __name__ == "__main__":
    main()
