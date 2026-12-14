"""Run each paired fit and its frozen evaluation on the same Kaggle worker."""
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
import tempfile
import time
import zipfile

SOURCE = Path(__file__).resolve().parent
FILES = ("train.py", "measure.py", "run.py", "PREREGISTRATION.md")
SEEDS = (17, 29, 43, 71)
ARMS = ("tied_final", "regular_final", "tied_fixed", "tied_every", "regular_every", "tied_gate")


def digest(path):
    with path.open("rb") as stream:
        hash_value = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            hash_value.update(block)
    return hash_value.hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")


def worker(root, seed, arm, revision):
    import train
    import measure
    path = root / "jobs" / f"{seed}-{arm}"
    path.mkdir(parents=True)
    train.fit(seed, arm, path, revision)
    model = train.load_model(seed, arm, path, revision)
    measure.evaluate(model, seed, arm, path)
    print(f"Measured {seed} {arm}", flush=True)


def run(revision):
    import torch
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("A full source commit is required")
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not Path("/kaggle/working").is_dir() or len(cards) != 2 or any("T4" not in c for c in cards):
        raise RuntimeError(f"Use the private Kaggle notebook with two T4s. Visible GPUs: {cards}")
    temp_dir = Path("/kaggle/temp")
    temp_dir.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="life-loop-", dir=temp_dir))
    (root / "source").mkdir()
    for name in FILES:
        shutil.copyfile(SOURCE / name, root / "source" / name)
    runtime = dict(source_commit=revision, gpus=cards, torch=str(torch.__version__),
                   cuda=torch.version.cuda, python=sys.version, seeds=SEEDS, arms=ARMS,
                   started_utc=datetime.now(timezone.utc).isoformat())
    write_json(root / "runtime.json", runtime)
    todo = Queue()
    for seed in SEEDS:
        for arm in ARMS:
            todo.put((seed, arm))

    def consume(card):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
        while True:
            try:
                seed, arm = todo.get_nowait()
            except Empty:
                return
            start = time.monotonic()
            print(f"Starting {seed} {arm} on T4 {card}", flush=True)
            subprocess.run([sys.executable, "-u", str(SOURCE / "run.py"), "--source-commit", revision,
                            "--job", str(root), str(seed), arm], check=True, env=env)
            print(f"Completed {seed} {arm} in {time.monotonic()-start:.1f}s", flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(consume, card) for card in range(2)]
        for future in futures:
            future.result()
    runtime["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(root / "runtime.json", runtime)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    write_json(root / "manifest.json", dict(source_commit=revision, sha256={
        str(p.relative_to(root)): digest(p) for p in files}))
    destination = Path("/kaggle/working/life-loop-results.zip")
    partial = destination.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in [*files, root / "manifest.json"]:
            archive.write(path, path.relative_to(root))
    partial.replace(destination)
    print(f"Complete: {destination.name} sha256={digest(destination)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--job", nargs=3, metavar=("ROOT", "SEED", "ARM"))
    args = parser.parse_args()
    if args.job:
        root, seed, arm = args.job
        worker(Path(root), int(seed), arm, args.source_commit)
    else:
        run(args.source_commit)

