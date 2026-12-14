"""Run the paired Kaggle jobs, preserving each seed and architecture separately."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

SOURCE = Path(__file__).resolve().parent
OUT = Path("/kaggle/working/maze")
SEEDS = (1729, 1730, 1731)
CARDS = torch.cuda.device_count()


def run(card, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=SOURCE, env=env, check=True)


def pair(fn, kinds):
    with concurrent.futures.ThreadPoolExecutor(max_workers=CARDS) as pool:
        # These batches contain at most one job per visible card.
        for start in range(0, len(kinds), CARDS):
            pending = [pool.submit(fn, card, kind)
                       for card, kind in enumerate(kinds[start:start + CARDS])]
            for job in pending:
                job.result()


def checkpoint(seed, kind):
    return OUT / "fits" / f"{seed}-{kind}.pt"


def fit(seed, kinds, steps):
    def worker(card, kind):
        target = checkpoint(seed, kind)
        run(card, "train.py", "--out", target, "--kind", kind, "--seed", seed,
            "--steps", steps, "--batch-size", 32, "--device", "cuda")
    pair(worker, kinds)


def measure(seed, kinds, split, count, sizes, mechanisms=False):
    def worker(card, kind):
        folder = OUT / split / (f"{seed}-{kind}-{sizes[0]}" if split == "large" else f"{seed}-{kind}")
        folder.mkdir(parents=True, exist_ok=True)
        run(card, "evaluate.py", "--checkpoint", checkpoint(seed, kind), "--out", folder,
            "--sizes", *sizes, "--count", count, "--device", "cuda", "--split", "test" if split == "large" else split,
            *(["--mechanisms"] if mechanisms and kind in ("tied", "untied") else []))
    pair(worker, kinds)


def bundle():
    shutil.make_archive("/kaggle/working/maze-results", "zip", OUT)


def main():
    if not CARDS:
        raise RuntimeError("Enable GPU T4 x2 in the Kaggle notebook.")
    (OUT / "fits").mkdir(parents=True, exist_ok=True)
    sources = OUT / "source"
    sources.mkdir(exist_ok=True)
    for script in SOURCE.glob("*.py"):
        shutil.copy(script, sources)
    meta = dict(seeds=SEEDS, torch=str(torch.__version__),
                gpus=[torch.cuda.get_device_name(i) for i in range(CARDS)],
                source={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sources.glob("*.py")})
    (OUT / "run.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    start = time.monotonic()
    main_kinds = ("tied", "untied")
    steps = 1200
    fit(SEEDS[0], main_kinds, steps)
    measure(SEEDS[0], main_kinds, "qualification", 64, (9,))
    native = []
    for kind in main_kinds:
        path = OUT / "qualification" / f"{SEEDS[0]}-{kind}" / "metrics.json"
        native.extend(r["exact"] for r in json.loads(path.read_text())["scores"]
                      if r["arm"] == kind and r["blocks"] == 8)
    if min(native) < .75:
        print("9x9 qualification below 75%; using the longer matched budget", native, flush=True)
        shutil.copytree(OUT / "fits", OUT / "initial-fits")
        steps = 3600
        fit(SEEDS[0], main_kinds, steps)
    meta["steps"] = steps
    measure(SEEDS[0], main_kinds, "pilot", 64, (9, 17))
    pilot = {}
    for kind in main_kinds:
        rows = json.loads((OUT / "pilot" / f"{SEEDS[0]}-{kind}" / "metrics.json").read_text())["scores"]
        pilot[kind] = {(r["size"], r["blocks"]): r["exact"] for r in rows if r["arm"] == kind}
    expand = (min(pilot[k][9, 8] for k in main_kinds) >= .75 and
              pilot["tied"][17, 32] > max(pilot[k][17, 8] for k in main_kinds))
    print(f"Pilot exact-path rates: {pilot}; expand to 33/65: {expand}", flush=True)
    meta["expand_sizes"] = expand
    (OUT / "run.json").write_text(json.dumps(meta, indent=2))
    bundle()
    print("Pilot outputs saved", flush=True)
    for seed in SEEDS:
        if seed != SEEDS[0]:
            fit(seed, main_kinds, steps)
        measure(seed, main_kinds, "test", 128, (9, 17), mechanisms=True)
        bundle()
    fit(SEEDS[0], ("narrow", "deep"), steps)
    measure(SEEDS[0], ("narrow", "deep"), "test", 128, (9, 17))
    if expand:
        for size, count in ((33, 32), (65, 8)):
            measure(SEEDS[0], main_kinds, "large", count, (size,))
            bundle()
    run(0, "evaluate.py", "--report", OUT)
    bundle()
    run(0, "build_demo.py", OUT / "fits", OUT / "demo-input.json", "--export-data")
    bundle()
    print(f"Completed in {(time.monotonic() - start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
