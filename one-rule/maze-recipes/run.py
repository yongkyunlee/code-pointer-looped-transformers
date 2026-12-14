"""Run the preregistered comparisons in one private Kaggle T4 x2 notebook."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from threading import Lock
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import torch

from fit_recipe import RECIPES, TRAIN_GRID_HASHES


SOURCE = Path(__file__).resolve().parent
WORKING = Path("/kaggle/working")
PACK = ("train.py", "data.py", "evaluate.py", "build_demo.py", "fit_recipe.py",
        "measure.py", "run.py", "PREREGISTRATION.md")
SEEDS = tuple(TRAIN_GRID_HASHES)
TIED = tuple(r for r in RECIPES if not r.startswith("regular"))
RECOVERY_LOCK = Lock()


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def job(card, script, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-u", str(SOURCE / script), *map(str, args)],
                   cwd=SOURCE, env=env, check=True)


def dispatch(tasks, run_one):
    pending = Queue()
    for task in tasks:
        pending.put(task)

    def worker(card):
        while True:
            try:
                args = pending.get_nowait()
            except Empty:
                return
            run_one(card, *args)

    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(worker, card) for card in range(2)]
        for future in jobs:
            future.result()


def pairs(recipes):
    return [(seed, recipe) for recipe in recipes for seed in SEEDS]


def checkpoint(root, seed, recipe):
    return root / "fits" / f"{seed}-{recipe}.pt"


def bundle(root, target, files, compression):
    temporary = target.with_suffix(".partial")
    with ZipFile(temporary, "w", compression=compression) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(root))
    temporary.replace(target)


def recovery(root, target):
    # A metadata file appears only after fit_recipe closes its CSV and saves
    # its model. Keep completed fits even if a later GPU worker fails.
    with RECOVERY_LOCK:
        files = list((root / "source").iterdir()) + [root / "runtime.json"]
        for marker in sorted((root / "fits").glob("*.json")):
            if marker.stat().st_size:
                files.extend([marker, marker.with_suffix(".pt"), marker.with_suffix(".csv")])
        bundle(root, target, files, ZIP_STORED)


def pilot_decision(root):
    f1 = {}
    for seed, recipe in pairs(TIED):
        groups = defaultdict(list)
        path = root / "pilot" / f"{seed}-{recipe}" / "paths.jsonl"
        for line in path.open():
            row = json.loads(line)
            denominator = 2 * row["tp"] + row["fp"] + row["fn"]
            groups[row["blocks"]].append(2 * row["tp"] / denominator)
        if set(groups) != {2, 4, 8, 16, 32, 64} or any(len(v) != 64 for v in groups.values()):
            raise RuntimeError(f"Incomplete pilot: {path}")
        for block, vals in groups.items():
            f1[recipe, seed, block] = statistics.mean(vals)

    def mean_at(recipe, blocks):
        return statistics.mean(f1[recipe, seed, blocks] for seed in SEEDS)

    eligible = sorted(r for r in TIED if mean_at(r, 8) >= .75 and
                      all(f1[r, s, b] >= f1[r, s, 8] - .02 for s in SEEDS for b in (16, 32, 64)))
    winner = min(eligible or TIED, key=lambda r: (-mean_at(r, 64), -mean_at(r, 32), r))
    large = sorted(set(eligible) | {"fixed4", "regular8", "regular32"}) if eligible else []
    return dict(eligible=eligible, winner=winner, large=large)


def main(source_commit):
    if not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a full Git source commit SHA")
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not WORKING.is_dir() or len(gpus) != 2 or not all("T4" in gpu for gpu in gpus):
        raise RuntimeError(f"Select GPU T4 x2 in the Kaggle notebook; visible cards: {gpus}")
    started = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix="maze-recipes-run-", dir="/kaggle/temp"))
    (root / "fits").mkdir()
    (root / "source").mkdir()
    for name in PACK:
        shutil.copyfile(SOURCE / name, root / "source" / name)
    record = dict(source_commit=source_commit, started_utc=utc(), gpus=gpus,
                  pytorch=str(torch.__version__), cuda=torch.version.cuda, python=sys.version,
                  seed_order=SEEDS)
    write_json(root / "runtime.json", record)
    partial = WORKING / "maze-recipes-checkpoints.zip"
    final = WORKING / "maze-recipes-results.zip"
    print(f"Raw rows and source in {root}; recovery archive at {partial}", flush=True)

    def fit(card, seed, recipe):
        pt = checkpoint(root, seed, recipe)
        job(card, "fit_recipe.py", "--recipe", recipe, "--seed", seed, "--out", pt,
            "--source-commit", source_commit)
        meta = json.loads(pt.with_suffix(".json").read_text())
        if meta["stream_hash"] != TRAIN_GRID_HASHES[seed] or meta["checkpoint_sha256"] != sha(pt):
            raise RuntimeError(f"Checkpoint or training-stream digest mismatch: {pt}")
        recovery(root, partial)

    def measure(stage, recipes):
        sizes = {"pilot": (17,), "test": (9, 17), "large": (33, 65)}[stage]
        def run_one(card, seed, recipe):
            job(card, "measure.py", "--checkpoint", checkpoint(root, seed, recipe),
                "--recipe", recipe, "--seed", seed, "--sizes", *sizes,
                "--split", "pilot" if stage == "pilot" else "test",
                "--out", root / stage / f"{seed}-{recipe}", *(["--probe"] if stage == "test" else []))
        dispatch(pairs(recipes), run_one)

    # Complete the three replications before beginning any new recipe.
    dispatch(pairs(("fixed4",)), fit)
    measure("test", ("fixed4",))
    remaining = [r for r in RECIPES if r != "fixed4"]
    dispatch(pairs(remaining), fit)
    measure("pilot", TIED)
    decision = pilot_decision(root)
    write_json(root / "decision.json", decision)
    print(f"Pilot decision: {decision}", flush=True)
    measure("test", remaining)
    measure("large", decision["large"])

    # The original explorer expects these two filenames and untied block count.
    with tempfile.TemporaryDirectory(dir="/kaggle/temp") as tmp:
        links = Path(tmp)
        for recipe, kind in ((decision["winner"], "tied"), ("regular8", "untied")):
            os.link(checkpoint(root, 1729, recipe), links / f"1729-{kind}.pt")
        job(0, "build_demo.py", links, root / "demo-input.json", "--export-data")

    record.update(finished_utc=utc(), elapsed_seconds=time.monotonic() - started)
    write_json(root / "runtime.json", record)
    files = [p for p in root.rglob("*") if p.is_file()]
    manifest = dict(source_commit=source_commit, sha256={str(p.relative_to(root)): sha(p) for p in files})
    write_json(root / "manifest.json", manifest)
    bundle(root, final, [*files, root / "manifest.json"], ZIP_DEFLATED)
    partial.unlink()
    print(f"Complete: {final} sha256={sha(final)} elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-commit", required=True)
    main(**vars(cli.parse_args()))
