"""Train and evaluate one final checkpoint of the T4 tying sweep on Kaggle."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

import w1_worker as w1
from fit_recipe import PINNED_SOURCES, TRAIN_GRID_HASHES, file_hash, module_hash


PENALTIES = {"regular": 0.0, **{f"l{i}": 10.0 ** (i - 7) for i in range(1, 8)}, "tied": None}
EXITS = (4, 16)


def new_model(task, recipe):
    _, width = w1.SETTINGS[task]
    return w1.new_model(task, "fixed4" if recipe == "tied" else "regular8", width)


def block_penalty(block_parameters):
    """Unnormalized sum of squared deviations within the two parity groups."""
    vectors = [torch.cat([p.reshape(-1) for p in params]) for params in block_parameters]
    pairs = torch.stack(vectors).reshape(4, 2, -1)
    return (pairs - pairs.mean(dim=0)).square().sum()


def train(task, recipe, seed, model, out):
    if recipe in ("regular", "tied"):
        return w1.train(task, "regular8" if recipe == "regular" else "fixed4", seed, model, out)
    coefficient = PENALTIES[recipe]
    blocks = [list(block.parameters()) for block in model.blocks]
    if len(blocks) != 8 or any(p.dtype != torch.float32 for block in blocks for p in block):
        raise ValueError("The sharing penalty requires eight FP32 master blocks.")
    steps, _ = w1.SETTINGS[task]
    size = 9 if task == "maze" else 8
    positive_weight = torch.tensor(3.0 if task == "maze" else 1.0, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda")
    grid_digest, label_digest = hashlib.sha256(), hashlib.sha256()
    skipped_steps = 0
    with gzip.open(out / "steps.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "loops", "examples", "forward_blocks", "backward_blocks", "head_calls",
                         "skipped", "grids_sha256", "labels_sha256"))
        for step in range(1, steps + 1):
            g, y = w1.examples(task, seed, "train", (step - 1) * w1.BATCH, w1.BATCH, size, 0)
            inputs, labels = g.tobytes(), y.tobytes()
            grid_digest.update(inputs)
            label_digest.update(labels)
            grid = torch.as_tensor(g, device="cuda", dtype=torch.long)
            target = torch.as_tensor(y, device="cuda", dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                task_loss = F.binary_cross_entropy_with_logits(model(grid).float(), target,
                                                               pos_weight=positive_weight)
            loss = task_loss + coefficient * block_penalty(blocks)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            skipped = int(scaler.get_scale() < scale_before)
            skipped_steps += skipped
            writer.writerow((step, 4, len(g), 8, 8, 1, skipped, hashlib.sha256(inputs).hexdigest(),
                             hashlib.sha256(labels).hexdigest()))
            lr = 0.0001 + 0.0009 * (1 + math.cos(math.pi * step / steps)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            if step % 200 == 0:
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                print(task, recipe, seed, step, "loss", value, flush=True)
    if task == "maze" and seed in TRAIN_GRID_HASHES and grid_digest.hexdigest() != TRAIN_GRID_HASHES[seed]:
        raise ValueError("Maze training inputs differ from W1")
    return dict(steps=steps, examples=steps * w1.BATCH, forward_blocks=steps * 8,
                backward_blocks=steps * 8, head_calls=steps, skipped=skipped_steps,
                grids_sha256=grid_digest.hexdigest(), labels_sha256=label_digest.hexdigest(),
                scaler=scaler.state_dict())


def predictions(model, grid):
    """Run blocks 1..8 then append 12 repetitions of the last pair."""
    h = x = model.embed(grid)
    for i in range(32):
        physical = i if i < 8 else 6 + i % 2
        # Absolute call index i controls the alternating input recall.
        index = i % 2 if model.kind == "tied" else physical
        h = model.step(h, x, i, block_index=index)
        if i + 1 in (8, 32):
            yield (i + 1) // 2, model.read(h)


@torch.inference_mode()
def check_reference(task, model, out):
    size, chain, _ = w1.TIERS[task]["native"]
    g, _ = w1.examples(task, 0, w1.TEST_SPLIT, 0, 8, size, chain)
    grid = torch.as_tensor(g, device="cuda", dtype=torch.long)

    def as_arrays():
        return {loops: logits.float().cpu().numpy() for loops, logits in predictions(model, grid)}

    with torch.autocast("cuda", dtype=torch.float16):
        amp = model(grid).float().cpu().numpy()
        manual = as_arrays()
    fp32 = as_arrays()
    np.savez_compressed(out / "ref.npz", amp=amp, manual=manual[4], fp32=fp32[4],
                        manual32=manual[16], fp32_32=fp32[16])
    ref = {}
    for loops in EXITS:
        a, b = manual[loops], fp32[loops]
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        max_diff = float(np.max(np.abs(a - b))) if finite else None
        bound = 0.05 + 0.02 * float(np.max(np.abs(b))) if finite else None
        agree = float(np.mean((a >= 0) == (b >= 0))) if finite else None
        native_ok = loops != 4 or np.array_equal(amp, a)
        passed = bool(finite and native_ok and max_diff <= bound and agree >= 0.98)
        ref[str(2 * loops)] = dict(loops=loops, examples=len(g), max_abs_error=max_diff,
                                   tolerance=bound, decision_agreement=agree, passed=passed)
    return ref


@torch.inference_mode()
def evaluate(task, model, out):
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for tier, (size, chain, chunk) in w1.TIERS[task].items():
            g, y = w1.examples(task, 0, w1.TEST_SPLIT, 0, w1.TEST_COUNT, size, chain)
            for start in range(0, len(g), chunk):
                grids, truth = g[start:start + chunk], y[start:start + chunk]
                rows = [dict(tier=tier, item=start + j, truth=w1.packed(target), n=target.size,
                             grid_sha256=hashlib.sha256(inputs.tobytes()).hexdigest())
                        for j, (inputs, target) in enumerate(zip(grids, truth))]
                grid = torch.as_tensor(grids, device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.float16):
                    for loops, logits in predictions(model, grid):
                        if not torch.isfinite(logits).all() or tuple(logits.shape) != truth.shape:
                            raise ValueError(f"Invalid test logits at {task}, {tier}, {start}, {loops}")
                        masks = (logits >= 0).cpu().numpy()
                        for row, mask in zip(rows, masks):
                            stream.write(json.dumps(dict(row, loops=loops, pred=w1.packed(mask)),
                                                    separators=(",", ":")) + "\n")


def write_distances(model, out):
    # Use FP64 to report squared norms from the reloaded FP32 master weights.
    blocks = [dict(b.named_parameters()) for b in model.blocks]
    if model.kind == "tied":
        blocks = blocks * 4
    with (out / "distances.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("block", "parameter", "count", "deviation_ss", "weight_ss"))
        for name in blocks[0]:
            values = np.stack([b[name].detach().cpu().numpy().astype(np.float64) for b in blocks])
            for parity in range(2):
                mean = values[parity::2].mean(axis=0)
                for i in range(parity, 8, 2):
                    v = values[i]
                    writer.writerow((i + 1, name, v.size, np.square(v - mean).sum(), np.square(v).sum()))


def run(task, recipe, seed, out, source_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a full source commit SHA")
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Run only on a Kaggle T4.")
    for name, expected in PINNED_SOURCES.items():
        if file_hash(Path(__file__).resolve().parent / name) != expected:
            raise ValueError(f"W1 maze source mismatch in {name}")
    started = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    if (out / "fit.json").exists():
        raise FileExistsError(out)
    _, width = w1.SETTINGS[task]
    torch.manual_seed(seed)
    model = new_model(task, recipe)
    initial = [module_hash(part) for part in (model.embed, model.head, model.blocks[0], model.blocks[1])]
    if any(module_hash(block) != initial[2 + i % 2] for i, block in enumerate(model.blocks)):
        raise ValueError("All copies within an initial parity group must be identical.")
    identity = dict(task=task, recipe=recipe, seed=seed, source_commit=source_commit,
                    width=width, kind=model.kind, penalty_lambda=PENALTIES[recipe])
    meta = dict(identity, native_blocks=model.depth, initial=initial,
                params=sum(p.numel() for p in model.parameters()), training_dtype="fp16 autocast; FP32 master weights",
                eval_dtype="fp16 autocast", torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                device=torch.cuda.get_device_name())
    model = model.cuda()
    meta.update(train(task, recipe, seed, model, out))
    checkpoint = out / "checkpoint.pt"
    torch.save(dict(identity, depth=model.depth, state=model.state_dict()), checkpoint)
    del model
    meta["checkpoint_sha256"] = file_hash(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(saved[k] != v for k, v in identity.items()) or saved["depth"] != 8:
        raise ValueError("Reloaded checkpoint identity differs.")
    model = new_model(task, recipe)
    model.load_state_dict(saved["state"], strict=True)
    write_distances(model, out)
    model = model.cuda().eval()
    meta["ref"] = check_reference(task, model, out)
    evaluate(task, model, out)
    meta["runtime_seconds"] = time.monotonic() - started
    (out / "fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(task, recipe, seed, "complete", meta["runtime_seconds"], "reference", meta["ref"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=w1.SETTINGS, required=True)
    parser.add_argument("--recipe", choices=PENALTIES, required=True)
    parser.add_argument("--seed", type=int, choices=range(1729, 1737), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    run(**vars(parser.parse_args()))
