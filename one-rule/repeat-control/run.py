"""Run 16 fits and replay frozen T4 endpoints on a private Kaggle T4 ×2 notebook."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from control_data import locate_archive, verify_controls
from w1_run import SOURCE, WORKING, sha, stage_sources, verify_environment, write_json


TASKS = ("maze", "carry")
SEEDS = tuple(range(1729, 1737))
RECIPES = ("trained_middle", "tied", "regular_middle", "regular_last")


def check_fit(path, task, seed, recipe, revision):
    names = {"fit.json", "checkpoint.pt", "predictions.jsonl.gz", "ref.npz"}
    if recipe == "trained_middle":
        names.add("steps.csv.gz")
    receipt = json.loads((path / "completed.json").read_text())
    fit = json.loads((path / "fit.json").read_text())
    for key, expected in dict(task=task, seed=seed, recipe=recipe, source_commit=revision).items():
        if fit[key] != expected or receipt[key] != expected:
            raise ValueError(f"Fit identity mismatch: {path} {key}")
    if (set(receipt["sha256"]) != names
            or {p.name for p in path.iterdir()} != names | {"completed.json"}
            or any(sha(path / name) != receipt["sha256"][name] for name in names)
            or receipt["sha256"]["checkpoint.pt"] != fit["checkpoint_sha256"]):
        raise ValueError(f"Fit payload differs from its receipt: {path}")


def bundle(path, root, files):
    partial = path.with_suffix(".partial")
    with ZipFile(partial, "w", compresslevel=3) as z:
        for file in files:
            mode = ZIP_STORED if file.suffix in (".npz", ".gz") else ZIP_DEFLATED
            z.write(file, file.relative_to(root), compress_type=mode)
    partial.replace(path)


def run_fit(device, task, seed, recipe, root, controls, revision, progress, prior):
    dest = root / "fits" / task / str(seed) / recipe
    checkpoint_zip = f"{task}-{seed}-{recipe}.zip"
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with TemporaryDirectory(dir=root.parent) as tmp:
            work = Path(tmp) / "fit"
            work.mkdir()
            saved = next((p / checkpoint_zip for p in prior if (p / checkpoint_zip).is_file()), None)
            if saved:
                with ZipFile(saved) as z:
                    for name in z.namelist():
                        if Path(name).name != name or name in ("", ".", ".."):
                            raise ValueError(f"Invalid recovery member: {name}")
                        with (work / name).open("xb") as target:
                            target.write(z.read(name))
            else:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                print(f"GPU {device}: {task} {seed} {recipe}", flush=True)
                subprocess.run([sys.executable, "-u", str(SOURCE / "worker.py"), "--task", task,
                                "--recipe", recipe, "--seed", str(seed), "--out", str(work),
                                "--source-commit", revision, "--controls", str(controls)],
                               cwd=SOURCE, env=env, check=True)
                hashes = {p.name: sha(p) for p in sorted(work.iterdir())}
                write_json(work / "completed.json", dict(task=task, seed=seed, recipe=recipe, gpu=device,
                                                         source_commit=revision, sha256=hashes))
            check_fit(work, task, seed, recipe, revision)
            work.rename(dest)
    check_fit(dest, task, seed, recipe, revision)
    if not (progress / checkpoint_zip).exists():
        bundle(progress / checkpoint_zip, dest, sorted(dest.iterdir()))


def run_device(device, seeds, root, controls, revision, progress, prior):
    for seed in seeds:
        for task in TASKS:
            for recipe in RECIPES:
                run_fit(device, task, seed, recipe, root, controls, revision, progress, prior)


def main(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use the frozen source commit.")
    mounted = locate_archive()
    runtime = verify_environment()
    base = Path("/kaggle/temp/repeat-control") / revision
    root, controls = base / "evidence", base / "controls"
    root.mkdir(parents=True, exist_ok=True)
    stage_sources(root, revision)
    write_json(root / "controls.json", verify_controls(mounted, controls))
    progress = WORKING / "repeat-control-resume" / revision
    progress.mkdir(parents=True, exist_ok=True)
    prior = [progress, *sorted(Path("/kaggle/input").glob(f"**/repeat-control-resume/{revision}"))]
    runtime.update(source_commit=revision, tasks=TASKS, recipes=RECIPES, seeds=SEEDS,
                   control_archive=str(mounted), started_utc=datetime.now(timezone.utc).isoformat())
    write_json(root / "runtime.json", runtime)
    print(f"Verified 32 T4 checkpoints. Starting {revision} on {runtime['gpus']}.", flush=True)
    start = time.monotonic()
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(cards) != 2:
        cards = ["0", "1"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_device, card.strip(), SEEDS[i::2], root, controls, revision, progress, prior)
                for i, card in enumerate(cards)]
        for job in jobs:
            job.result()
    runtime.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start)
    write_json(root / "runtime.json", runtime)
    manifest = root / "manifest.json"
    files = sorted(p for p in root.rglob("*") if p.is_file() and p != manifest)
    write_json(manifest, dict(source_commit=revision, sha256={p.relative_to(root).as_posix(): sha(p) for p in files}))
    archive = WORKING / "repeat-control-results.zip"
    bundle(archive, root, [*files, manifest])
    digest = sha(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")
    print(f"{archive.name} {archive.stat().st_size:,} bytes SHA-256 {digest}", flush=True)
    for seed in SEEDS:
        for task in TASKS:
            for recipe in RECIPES:
                (progress / f"{task}-{seed}-{recipe}.zip").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    main(parser.parse_args().source_commit)
