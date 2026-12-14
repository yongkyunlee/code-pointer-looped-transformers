"""Run the preregistered sweep in one private Kaggle T4 ×2 notebook."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
from tempfile import TemporaryDirectory
from threading import Event
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from w1_run import sha, stage_sources, train_one, verify_environment, write_json


WORKING = Path("/kaggle/working")
TASKS = ("maze", "carry")
RECIPES = ("regular", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "tied")
SEEDS = tuple(range(1729, 1737))
REQUIRED = {"fit.json", "steps.csv.gz", "predictions.jsonl.gz", "ref.npz", "checkpoint.pt", "distances.csv"}
LIMIT = 90_000_000


def check_fit(path, task, seed, recipe, revision):
    record = json.loads((path / "completed.json").read_text())
    keys = ("task", "seed", "recipe", "source_commit")
    if tuple(record.get(key) for key in keys) != (task, seed, recipe, revision):
        raise ValueError(f"Fit identity mismatch at {path}")
    hashes = record["sha256"]
    files = {p.name for p in path.iterdir() if p.is_file()}
    if not REQUIRED.issubset(hashes) or files != set(hashes) | {"completed.json"}:
        raise ValueError(f"Incomplete fit or additional untracked files at {path}")
    for name, digest in hashes.items():
        if Path(name).name != name or sha(path / name) != digest:
            raise ValueError(f"Damaged fit payload at {path}/{name}")
    meta = json.loads((path / "fit.json").read_text())
    if tuple(meta.get(key) for key in keys) != (task, seed, recipe, revision):
        raise ValueError(f"Checkpoint metadata identity mismatch at {path}")
    if meta["checkpoint_sha256"] != hashes["checkpoint.pt"]:
        raise ValueError(f"Checkpoint digest mismatch at {path}")


def write_zip(archive, root, files):
    temporary = archive.with_suffix(".partial")
    with ZipFile(temporary, "w", compresslevel=3) as out:
        for path in files:
            mode = ZIP_STORED if path.suffix in {".npz", ".gz"} else ZIP_DEFLATED
            out.write(path, path.relative_to(root), compress_type=mode)
    temporary.replace(archive)


def run_fit(device, job, root, revision, progress, recover_from):
    task, seed, recipe = job
    destination = root / "fits" / task / str(seed) / recipe
    filename = f"{task}-{seed}-{recipe}.zip"
    # A prior run of this source revision may have preserved completed fit archives.
    # Restore only ordinary flat files, then check all receipt hashes before promotion.
    if not (destination / "completed.json").exists():
        candidate = next((d / filename for d in recover_from if (d / filename).is_file()), None)
        if candidate is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root.parent) as tmp:
                work = Path(tmp) / "fit"
                work.mkdir()
                with ZipFile(candidate) as archive:
                    for name in archive.namelist():
                        if Path(name).name != name or name in {"", ".", ".."}:
                            raise ValueError(f"Unexpected recovery member {name}")
                        target = work / name
                        with target.open("xb") as stream:
                            stream.write(archive.read(name))
                check_fit(work, task, seed, recipe, revision)
                work.rename(destination)
            print(f"Restored {candidate}", flush=True)
    if not (destination / "completed.json").exists():
        train_one(device, task, seed, recipe, root, revision)
    check_fit(destination, task, seed, recipe, revision)
    if not (progress / filename).exists():
        write_zip(progress / filename, destination, sorted(destination.iterdir()))
    print(f"Fit verified {task} {seed} {recipe}", flush=True)


def dispatch(root, revision, progress):
    recover_from = [progress, *sorted(Path("/kaggle/input").glob(f"**/tying-dial-resume/{revision}"))]
    jobs = Queue()
    for seed in SEEDS:
        for task in TASKS:
            for recipe in RECIPES:
                jobs.put((task, seed, recipe))
    stop = Event()

    def consume(device):
        while not stop.is_set():
            try:
                job = jobs.get_nowait()
            except Empty:
                return
            try:
                run_fit(device, job, root, revision, progress, recover_from)
            except Exception:
                stop.set()
                raise

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2:
        devices = ["0", "1"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(consume, device.strip()) for device in devices]
        for future in futures:
            future.result()


def write_digest(path):
    digest = sha(path)
    path.with_suffix(".zip.sha256").write_text(f"{digest}  {path.name}\n")
    print(f"{path.name} {path.stat().st_size:,} bytes SHA-256 {digest}", flush=True)
    return digest


def bundle(root, revision):
    manifest_path = root / "manifest.json"
    slim_path = root / "slim.json"
    files = sorted(p for p in root.rglob("*") if p.is_file() and p not in (manifest_path, slim_path))
    hashes = {p.relative_to(root).as_posix(): sha(p) for p in files}
    write_json(manifest_path, dict(source_commit=revision, sha256=hashes))
    files.append(manifest_path)
    full = WORKING / "tying-dial-results.zip"
    write_zip(full, root, files)
    full_hash = write_digest(full)
    if full.stat().st_size >= LIMIT:
        omitted = {name: digest for name, digest in hashes.items() if name.endswith("/checkpoint.pt")}
        details = dict(original_filename=full.name, original_zip_sha256=full_hash,
                       original_zip_bytes=full.stat().st_size,
                       source_commit=revision, omitted=omitted)
        write_json(slim_path, details)
        slim = WORKING / "tying-dial-results-slim.zip"
        kept = [p for p in files if p.relative_to(root).as_posix() not in omitted]
        write_zip(slim, root, [*kept, slim_path])
        write_digest(slim)
        if slim.stat().st_size >= LIMIT:
            raise ValueError("The slim evidence archive exceeds the repository file size limit.")


def main(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pass the full study source commit SHA.")
    runtime = verify_environment()
    root = Path("/kaggle/temp/tying-dial") / revision / "evidence"
    progress = WORKING / "tying-dial-resume" / revision
    root.mkdir(parents=True, exist_ok=True)
    progress.mkdir(parents=True, exist_ok=True)
    stage_sources(root, revision)
    runtime.update(source_commit=revision, tasks=TASKS, seeds=SEEDS, recipes=RECIPES,
                   started_utc=datetime.now(timezone.utc).isoformat())
    write_json(root / "runtime.json", runtime)
    print(f"Starting {revision} on {runtime['gpus']}", flush=True)
    start = time.monotonic()
    dispatch(root, revision, progress)
    runtime.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.monotonic() - start)
    write_json(root / "runtime.json", runtime)
    bundle(root, revision)
    # These exact progress files are redundant once the full archive has been saved.
    for seed in SEEDS:
        for task in TASKS:
            for recipe in RECIPES:
                (progress / f"{task}-{seed}-{recipe}.zip").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    main(parser.parse_args().source_commit)
