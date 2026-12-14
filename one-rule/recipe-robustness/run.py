"""Execute the registered fits in one Kaggle notebook, one worker per Tesla T4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


SOURCE = Path(__file__).resolve().parent
WORKING = Path("/kaggle/working")
TASKS = ("maze", "carry")
RECIPES = ("fixed4", "fixed5", "random_all", "regular8", "regular32")
SEEDS = tuple(range(1729, 1741))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_environment():
    if not WORKING.is_dir() or not Path("/kaggle/temp").is_dir():
        raise RuntimeError("Run in a private Kaggle notebook with GPU T4 ×2 and Internet on.")
    import numpy as np
    import torch

    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(cards) != 2 or not all("T4" in name for name in cards):
        raise RuntimeError(f"Select GPU T4 ×2 in Session options. Visible devices: {cards}")
    # These tiny public resources are outside Kaggle's internal services.
    errors = []
    for url in ("https://pypi.org/robots.txt", "https://huggingface.co/robots.txt"):
        try:
            with urlopen(url, timeout=12) as response:
                if response.status == 200 and response.read(1):
                    return dict(gpus=cards, internet_probe=url, numpy=np.__version__,
                                torch=str(torch.__version__), cuda=torch.version.cuda, python=sys.version)
        except (URLError, TimeoutError, OSError) as error:
            errors.append(str(error))
    raise RuntimeError(f"Internet check failed. Enable Internet under Session options. {errors}")


def stage_sources(root, revision):
    index_file = SOURCE / "source-index.json"
    index = json.loads(index_file.read_text())
    if index["source_commit"] != revision:
        raise ValueError("Embedded source index differs from the requested Git revision.")
    archived = root / "source"
    archived.mkdir(exist_ok=True)
    for name, entry in index["sources"].items():
        if sha(SOURCE / name) != entry["sha256"]:
            raise ValueError(f"Source differs from the pinned Git blob: {name}")
        shutil.copyfile(SOURCE / name, archived / name)
    shutil.copyfile(index_file, archived / index_file.name)


def train_one(device, task, seed, recipe, root, revision):
    destination = root / "fits" / task / str(seed) / recipe
    complete = destination / "completed.json"
    if complete.exists():
        record = json.loads(complete.read_text())
        if (record.get("source_commit") == revision and record["sha256"]
                and all(sha(destination / name) == digest for name, digest in record["sha256"].items())):
            print(f"Reusing verified fit {task} {seed} {recipe}", flush=True)
            return
        raise RuntimeError(f"Checksum mismatch in previous fit: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    started = time.monotonic()
    print(f"Starting GPU {device} {task} {seed} {recipe}", flush=True)
    # Only complete result directories are promoted into fits/. A failed or
    # interrupted fit can be retried without mixing outputs from two attempts.
    with TemporaryDirectory(dir=root.parent, prefix=f"w1-{task}-{seed}-{recipe}-") as tmp:
        work = Path(tmp) / "fit"
        work.mkdir()
        subprocess.run([sys.executable, "-u", str(SOURCE / "worker.py"), "--task", task,
                        "--recipe", recipe, "--seed", str(seed), "--out", str(work),
                        "--source-commit", revision], cwd=SOURCE, env=env, check=True)
        for name in ("fit.json", "predictions.jsonl.gz", "ref.npz", "steps.csv.gz", "checkpoint.pt"):
            if not (work / name).is_file() or not (work / name).stat().st_size:
                raise ValueError(f"Missing worker output: {task} {seed} {recipe} {name}")
        files = {p.relative_to(work).as_posix(): sha(p) for p in sorted(work.rglob("*")) if p.is_file()}
        fit = json.loads((work / "fit.json").read_text())
        if ((fit["task"], fit["seed"], fit["recipe"], fit["source_commit"]) != (task, seed, recipe, revision)
                or fit["checkpoint_sha256"] != files["checkpoint.pt"]):
            raise ValueError(f"Fit identity or checkpoint mismatch: {task} {seed} {recipe}")
        write_json(work / "completed.json", dict(task=task, seed=seed, recipe=recipe, gpu=device,
                   source_commit=revision, sha256=files, elapsed_seconds=time.monotonic() - started))
        work.rename(destination)
    print(f"Finished GPU {device} {task} {seed} {recipe} in {time.monotonic()-started:.1f}s", flush=True)


def dispatch(root, revision):
    jobs = Queue()
    for seed in SEEDS:
        for task in TASKS:
            for recipe in RECIPES:
                jobs.put((task, seed, recipe))
    stop = Event()

    def consume(device):
        while not stop.is_set():
            try:
                task, seed, recipe = jobs.get_nowait()
            except Empty:
                return
            try:
                train_one(device, task, seed, recipe, root, revision)
            except Exception:
                stop.set()
                raise

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2:
        # The runtime preflight has already verified exactly two CUDA devices.
        devices = ["0", "1"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(consume, device.strip()) for device in devices]
        for future in futures:
            future.result()


def bundle(root, revision):
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p != root / "manifest.json"]
    manifest = {p.relative_to(root).as_posix(): sha(p) for p in files}
    write_json(root / "manifest.json", dict(source_commit=revision, sha256=manifest))
    final = WORKING / "recipe-robustness-results.zip"
    temporary = final.with_suffix(".partial")
    with ZipFile(temporary, "w", compresslevel=3) as archive:
        for path in [*files, root / "manifest.json"]:
            mode = ZIP_STORED if path.suffix in {".gz", ".npz"} else ZIP_DEFLATED
            archive.write(path, path.relative_to(root), compress_type=mode)
    temporary.replace(final)
    digest = sha(final)
    final.with_suffix(".zip.sha256").write_text(f"{digest}  {final.name}\n")
    print(f"Complete: {final} ({final.stat().st_size:,} bytes) SHA-256 {digest}", flush=True)


def main(revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("The registered study requires a full source commit SHA.")
    runtime = verify_environment()
    root = Path("/kaggle/temp/recipe-robustness") / revision / "evidence"
    root.mkdir(parents=True, exist_ok=True)
    stage_sources(root, revision)
    runtime.update(source_commit=revision, started_utc=datetime.now(timezone.utc).isoformat(),
                   tasks=TASKS, recipes=RECIPES, seeds=SEEDS)
    write_json(root / "runtime.json", runtime)
    print(f"Starting registered study {revision} on {runtime['gpus']}", flush=True)
    started = time.monotonic()
    dispatch(root, revision)
    runtime.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.monotonic() - started)
    write_json(root / "runtime.json", runtime)
    bundle(root, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    main(parser.parse_args().source_commit)
