"""Run the paired checkpoint experiment in a single private Kaggle T4 x2 notebook."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from data import batch, make_maze
from diagnostics import gradient_rows, path_probe_rows
from train import Net


SOURCE = Path(__file__).resolve().parent
OUT = Path("/kaggle/temp/maze-film-raw")
ARCHIVE = Path("/kaggle/working/maze-film-results.zip")
SEEDS = tuple(range(1729, 1745))
UPDATES = tuple(range(0, 3601, 300))
A_COMMIT = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
PINNED_A = {
    "data.py": "cac5e6226966805ca52e427bb3599064a666a9e7cca28f928012345336c50b26",
    "train.py": "c35562074bb025647c62ce69aac7c1c4782dde4dc48ded8ed4a090ec997b8e84",
}
WIDTH = 48
BATCH = 32
FIXTURES = {"test9": (9, "maze-film-test", 128), "test17": (17, "maze-film-test", 128),
            "select17": (17, "maze-film-select", 64)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    partial.replace(path)


def write_fixtures():
    directory = OUT / "fixtures"
    directory.mkdir(exist_ok=True)
    for name, (size, split, count) in FIXTURES.items():
        boards = [make_maze(size, split, i) for i in range(count)]
        np.savez_compressed(directory / (name + ".npz"),
                            grid=np.stack([b.grid for b in boards]).astype(np.uint8),
                            path=np.stack([b.path for b in boards]),
                            distance=np.stack([b.distance for b in boards]).astype(np.int16))
    return {p.name: sha(p) for p in sorted(directory.glob("*.npz"))}


def regular_predictions(model, grid):
    # Layer five is index four. Always run the original layers six to eight
    # after the repeated copies, preserving the model's input reinjections.
    h = x = model.embed(grid)
    for index in range(5):
        h = model.step(h, x, index)
    for extra in range(25):
        if extra in (0, 4, 8, 24):
            tail = h
            for block in (5, 6, 7):
                tail = model.step(tail, x, block + extra, block_index=block)
            label = "native_08" if extra == 0 else f"repeat_{extra + 8:02d}"
            yield label, model.read(tail)
        if extra < 24:
            h = model.step(h, x, 5 + extra, block_index=4)


def tied_predictions(model, grid, loops):
    h = x = model.embed(grid)
    for i in range(2 * max(loops)):
        h = model.step(h, x, i)
        if (i + 1) % 2 == 0 and (i + 1) // 2 in loops:
            yield f"tied_{(i+1)//2:02d}", model.read(h)


@torch.no_grad()
def save_masks(model, fixtures, prefix):
    for name, grids in fixtures.items():
        results = {}
        for grid in grids.split(16):
            if name == "test9":
                predictions = [("native_08", model(grid))]
            elif model.kind == "untied":
                predictions = regular_predictions(model, grid)
            else:
                loops = (4, 16) if name == "select17" else range(1, 17)
                predictions = tied_predictions(model, grid, loops)
            for condition, logits in predictions:
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite logits on {name}, {condition}")
                mask = (logits >= 0).flatten(1).cpu().numpy()
                results.setdefault(condition, []).append(
                    np.packbits(mask, axis=1, bitorder="little"))
        np.savez_compressed(f"{prefix}-{name}.npz",
                            **{k: np.concatenate(v) for k, v in results.items()})


def initial_hash(model):
    # Compare the actual common weights, including embeddings, readout and
    # the initial pair. Check that the remaining physical layers are copies.
    digest = hashlib.sha256()
    for p in (model.embed, model.blocks[0], model.blocks[1], model.head):
        for key, tensor in p.state_dict().items():
            digest.update(key.encode("ascii"))
            digest.update(tensor.cpu().numpy().tobytes())
    for idx in range(2, len(model.blocks)):
        for twin, actual in zip(model.blocks[idx % 2].parameters(), model.blocks[idx].parameters()):
            if not torch.equal(twin, actual):
                raise AssertionError("Initial regular blocks differ from the corresponding pair")
    return digest.hexdigest()


def checkpoint(model, step, directory, fixtures, meta):
    prefix = directory / f"{step:04d}"
    path = prefix.with_suffix(".pt")
    model.eval()
    torch.save(dict(state=model.state_dict(), width=WIDTH, kind=model.kind,
                    seed=meta["seed"], update=step, source_commit=meta["source_commit"]), path)
    meta["checkpoints"][str(step)] = sha(path)
    save_masks(model, fixtures, prefix)
    if model.kind == "untied":
        suffix, rows = "probes", path_probe_rows(model)
    elif meta["seed"] in SEEDS[:3]:
        suffix, rows = "gradients", gradient_rows(model)
    else:
        suffix, rows = None, ()
    if suffix:
        save_json(Path(f"{prefix}-{suffix}.json"),
                  [dict(row, seed=meta["seed"], update=step, kind=model.kind) for row in rows])
    model.train()

def worker(kind, seed, source_commit):
    directory = OUT / "fits" / str(seed) / kind
    directory.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    for name in FIXTURES:
        if name != "select17" or kind == "tied":
            with np.load(OUT / "fixtures" / (name + ".npz")) as loaded:
                fixtures[name] = torch.as_tensor(loaded["grid"], device="cuda", dtype=torch.long)

    torch.manual_seed(seed)
    model = Net(kind, WIDTH).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda")
    images, labels = hashlib.sha256(), hashlib.sha256()
    meta = dict(kind=kind, seed=seed, source_commit=source_commit, initial_pair_hash=initial_hash(model),
                params=sum(p.numel() for p in model.parameters()), checkpoints={}, log=[],
                image_prefixes={}, label_prefixes={})
    start = time.monotonic()
    # "Update" follows Experiment A's attempted batch count. Preserve AMP
    # overflow information even when GradScaler skips applying an update.
    skipped = 0
    for step in range(UPDATES[-1] + 1):
        if step:
            grids, targets = batch(9, "train", (step - 1) * BATCH, BATCH, seed=seed)
            images.update(grids.tobytes())
            labels.update(targets.tobytes())
            x = torch.as_tensor(grids, device="cuda")
            y = torch.as_tensor(targets, device="cuda").float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=y.new_tensor(3.))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < scale_before
            lr = .0001 + .0009 * (1 + math.cos(math.pi * step / UPDATES[-1])) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
        if step in UPDATES:
            checkpoint(model, step, directory, fixtures, meta)
            meta["image_prefixes"][str(step)] = images.hexdigest()
            meta["label_prefixes"][str(step)] = labels.hexdigest()
            meta["log"].append(dict(update=step, skipped_so_far=skipped,
                                    loss=float(loss.detach()) if step else None,
                                    elapsed_seconds=time.monotonic()-start))
            print(f"evaluated seed={seed} {kind} update={step}", flush=True)
    meta.update(stream_hash=images.hexdigest(), label_stream_hash=labels.hexdigest())
    save_json(directory / "fit.json", meta)


def pair_matches(seed):
    fits = OUT / "fits" / str(seed)
    tied, regular = [json.loads((fits / kind / "fit.json").read_text()) for kind in ("tied", "untied")]
    for key in ("initial_pair_hash", "image_prefixes", "label_prefixes"):
        if tied[key] != regular[key]:
            raise ValueError(f"Pair failed {key} for seed {seed}")


def run_worker(card, seed, kind, source_commit):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-u", __file__, "--source-commit", source_commit,
                    "--kind", kind, "--seed", str(seed)], env=env, cwd=SOURCE, check=True)


def launch(source_commit):
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Launch this experiment from a Kaggle notebook")
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(cards) != 2 or not all("T4" in name for name in cards):
        raise RuntimeError(f"Select GPU T4 x2 in Kaggle. Visible devices: {cards}")
    for name, expected in PINNED_A.items():
        if sha(SOURCE / name) != expected:
            raise ValueError(f"{name} differs from Experiment A commit {A_COMMIT}")
    OUT.mkdir(parents=True, exist_ok=True)
    archive_source = OUT / "source"
    archive_source.mkdir(exist_ok=True)
    old_run = OUT / "run.json"
    if old_run.exists():
        previous = json.loads(old_run.read_text())
        if (previous["source_commit"] != source_commit
                or any(sha(SOURCE / name) != digest for name, digest in previous["source"].items())):
            raise RuntimeError("Scratch results belong to a different study revision; use a fresh session")
    for path in [*sorted(SOURCE.glob("*.py")), SOURCE / "PREREGISTRATION.md"]:
        shutil.copyfile(path, archive_source / path.name)
    manifest = dict(source_commit=source_commit, experiment_a_commit=A_COMMIT, seeds=SEEDS,
                    updates=UPDATES, hardware=cards, torch=str(torch.__version__),
                    numpy=np.__version__, python=sys.version, cuda=torch.version.cuda,
                    source={p.name: sha(p) for p in sorted(archive_source.iterdir())},
                    fixtures=write_fixtures(), fixture_specs=FIXTURES)
    save_json(OUT / "run.json", manifest)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in SEEDS:
            jobs = []
            for card, kind in enumerate(("tied", "untied")):
                # fit.json is written only after the complete checkpoint sweep.
                directory = OUT / "fits" / str(seed) / kind
                if (directory / "fit.json").is_file():
                    fit = json.loads((directory / "fit.json").read_text())
                    if fit["source_commit"] != source_commit:
                        raise ValueError(f"Source pin mismatch at {directory}")
                    if all(sha(directory / f"{step:04d}.pt") == fit["checkpoints"][str(step)]
                           for step in UPDATES):
                        print(f"reusing completed {seed} {kind}", flush=True)
                        continue
                jobs.append(pool.submit(run_worker, card, seed, kind, source_commit))
            for job in jobs:
                job.result()
            pair_matches(seed)
            print(f"paired seed {seed} complete", flush=True)
    manifest["elapsed_seconds"] = time.monotonic() - start
    save_json(OUT / "run.json", manifest)
    archive = ARCHIVE
    partial = archive.with_suffix(".part")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(OUT))
    partial.replace(archive)
    print(f"completed {archive.name}, {archive.stat().st_size} bytes, sha256={sha(archive)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--kind", choices=["tied", "untied"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.source_commit):
        parser.error("--source-commit requires the full Git SHA of the frozen study sources")
    if (args.seed is None) != (args.kind is None):
        parser.error("a worker needs both --seed and --kind")
    if args.kind:
        worker(args.kind, args.seed, args.source_commit)
    else:
        launch(args.source_commit)


if __name__ == "__main__":
    main()
