"""Fit one prespecified recipe. Package Experiment A's train.py and data.py alongside."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from data import batch
from train import Net

STEPS = 3600
BATCH_SIZE = 32
WIDTH = 48
A_COMMIT = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
TRAIN_GRID_HASHES = {
    1729: "2c241e85b1e033e2b3b08faa2de5f5b34bbc38828d2dc727058dd23224fad88e",
    1730: "c9a344f7f0452af24100c08db0b657251208401e615de81f2e0a41a913051368",
    1731: "b0c4962bfbcbd8a121499664ab4057771f04c4ca4b23fccb7c3facd224445c87",
}
PINNED_SOURCES = {
    "data.py": "cac5e6226966805ca52e427bb3599064a666a9e7cca28f928012345336c50b26",
    "train.py": "c35562074bb025647c62ce69aac7c1c4782dde4dc48ded8ed4a090ec997b8e84",
}
FIXED_LOOPS = {"fixed4": 4, "fixed5": 5, "fixed9": 9, "fixed16": 16,
               "regular8": 4, "regular32": 16}
RECIPES = (*FIXED_LOOPS, "random_last", "random_all", "random_trunc")


def schedule(recipe, seed):
    if recipe in FIXED_LOOPS:
        return [FIXED_LOOPS[recipe]] * STEPS
    high = 16 if recipe == "random_trunc" else 8
    repeats, extra = divmod(STEPS, high - 1)
    counts = list(range(2, high + 1)) * repeats
    # 3600 = 514 * 7 + 2. Allocate the two residual batches symmetrically
    # around five. 3600 is divisible by 15 for the truncated recipe.
    rng = random.Random(f"maze-recipes/v1/{seed}/{high}")
    if extra:
        assert high == 8 and extra == 2
        lower = rng.randint(2, 4)
        counts.extend([lower, 10 - lower])
    rng.shuffle(counts)
    assert len(counts) == STEPS and 2 * sum(counts) == STEPS * (2 + high)
    return counts


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_hash(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode() + b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def path_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=target.new_tensor(3.))


def batch_loss(model, grid, target, recipe, loops):
    if recipe in FIXED_LOOPS:
        with torch.autocast("cuda", dtype=torch.float16):
            return path_loss(model(grid), target)
    # Preserve gradients through input recall in the differentiable suffix.
    # Separate autocast regions prevent reuse of no-grad casts of the weights.
    prefix = max(0, loops - 4) if recipe == "random_trunc" else 0
    x = h = model.embed(grid)
    if prefix:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for block in range(2 * prefix):
                h = model.step(h, x, block)
    with torch.autocast("cuda", dtype=torch.float16):
        losses = []
        for loop in range(prefix, loops):
            h = model.step(h, x, 2 * loop)
            h = model.step(h, x, 2 * loop + 1)
            if recipe == "random_all":
                losses.append(path_loss(model.read(h), target))
        if losses:
            return torch.stack(losses).mean()
        return path_loss(model.read(h), target)


def fit(recipe, seed, out, source_commit):
    if not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a full Git SHA for the source commit")
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This training worker requires a Kaggle T4")
    source_dir = Path(__file__).resolve().parent
    for name, expected in PINNED_SOURCES.items():
        if file_hash(source_dir / name) != expected:
            raise ValueError(f"Experiment A source digest differs for {name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    kind = {"regular8": "untied", "regular32": "deep"}.get(recipe, "tied")
    model = Net(kind, WIDTH)
    initial = {"embed": module_hash(model.embed), "head": module_hash(model.head),
               "blocks": [module_hash(block) for block in model.blocks]}
    model = model.to("cuda")
    model.depth = 2 * FIXED_LOOPS.get(recipe, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda")
    grid_stream, label_stream = hashlib.sha256(), hashlib.sha256()
    validation = []
    started = time.monotonic()
    fields = ("step", "grid_sha256", "label_sha256", "loops", "forward_blocks",
              "backward_blocks", "supervised_exits", "optimizer_step")
    with out.with_suffix(".csv").open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(fields)
        for step, loops in enumerate(schedule(recipe, seed), start=1):
            g, y = batch(9, "train", (step - 1) * BATCH_SIZE, BATCH_SIZE, seed=seed)
            grids, labels = g.tobytes(), y.tobytes()
            grid_stream.update(grids)
            label_stream.update(labels)
            grid = torch.as_tensor(g, device="cuda")
            target = torch.as_tensor(y, device="cuda").float()
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, grid, target, recipe, loops)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            lr = .0001 + .0009 * (1 + math.cos(math.pi * step / STEPS)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            backward_loops = min(loops, 4) if recipe == "random_trunc" else loops
            writer.writerow((step, hashlib.sha256(grids).hexdigest(), hashlib.sha256(labels).hexdigest(),
                             loops, 2 * loops, 2 * backward_loops, loops if recipe == "random_all" else 1,
                             int(scaler.get_scale() >= scale_before)))
            if step % 200 == 0:
                g, y = batch(9, "validation", 0, 64)
                with torch.no_grad():
                    prediction = model(torch.as_tensor(g, device="cuda")) >= 0
                    correct = (prediction == torch.as_tensor(y, device="cuda")).flatten(1).all(1)
                record = dict(step=step, exact=int(correct.sum()), boards=len(g), blocks=model.depth,
                              loss=float(loss.detach()), elapsed=time.monotonic() - started)
                validation.append(record)
                print(seed, recipe, record, flush=True)
    if grid_stream.hexdigest() != TRAIN_GRID_HASHES[seed]:
        raise RuntimeError("Training stream failed Experiment A digest check")
    checkpoint = dict(kind=kind, width=WIDTH, seed=seed, recipe=recipe,
                      source_commit=source_commit, experiment_a_commit=A_COMMIT)
    torch.save(dict(checkpoint, state=model.state_dict()), out)
    meta = dict(checkpoint, stream_hash=grid_stream.hexdigest(), label_stream_hash=label_stream.hexdigest(),
                steps=STEPS, batch_size=BATCH_SIZE, params=sum(p.numel() for p in model.parameters()),
                checkpoint_sha256=file_hash(out), initial_state_hashes=initial, log=validation,
                fit_source_sha256=file_hash(Path(__file__)), step_rows_sha256=file_hash(out.with_suffix(".csv")))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--seed", required=True, type=int, choices=list(TRAIN_GRID_HASHES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    fit(**vars(parser.parse_args()))
