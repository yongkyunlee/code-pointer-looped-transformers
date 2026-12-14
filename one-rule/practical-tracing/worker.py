"""Run a slice of the P1 Stage A fits on one GPU and save one JSON per fit."""
import json
import sys
import time
import traceback
from pathlib import Path

import torch

import tracing as T


def jobs():
    return [(seed, size, arm) for seed in T.SEEDS for size in T.SIZES for arm in T.ARMS]


def main(out, part, parts, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for n, (seed, size, arm) in enumerate(jobs()):
        if n % parts != part:
            continue
        path = out / f"{seed}-{size}-{arm}.json"
        if path.exists():
            continue
        try:
            model, meta = T.fit(seed, size, arm, device)
            t = time.monotonic()
            meta["scores"] = T.score(model, device)
            meta["score_seconds"] = time.monotonic() - t
            T.dump(path, meta)
            print("done", seed, size, arm, {h: v["exact"] for h, v in meta["scores"].items()}, flush=True)
        except Exception:
            (out / f"{seed}-{size}-{arm}.error.txt").write_text(traceback.format_exc())
            print("FAILED", seed, size, arm, traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
