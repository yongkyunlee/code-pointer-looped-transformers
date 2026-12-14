"""Train one recipe in the private Kaggle notebook and measure its reloaded weights."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from carry import generate
from carry_model import Net as CarryNet
from data import batch
from fit_recipe import PINNED_SOURCES, TRAIN_GRID_HASHES, file_hash, module_hash, schedule
from train import Net as MazeNet


BATCH = 32
TEST_COUNT = 128
EXITS = (4, 5, 8, 16)
# For random_all, four is the reference exit used to check both forward paths.
REFERENCE_LOOPS = {"fixed4": 4, "fixed5": 5, "random_all": 4, "regular8": 4, "regular32": 16}
SETTINGS = {"maze": (3600, 48), "carry": (1400, 32)}
TIERS = {
    "maze": {"native": (9, 0, 16), "transfer": (17, 0, 8), "large": (25, 0, 4)},
    "carry": {"native": (8, 4, 32), "transfer": (24, 4, 32), "large": (24, 12, 32)},
}
TEST_SPLIT = "recipe-robustness-test"


def training_depths(task, recipe, seed):
    steps, _ = SETTINGS[task]
    if recipe != "random_all":
        return [REFERENCE_LOOPS[recipe]] * steps
    if task == "maze":
        depths = schedule("random_all", seed)
    else:
        depths = list(range(2, 9)) * (steps // 7)
        random.Random(f"recipe-robustness/carry/{seed}").shuffle(depths)
    assert len(depths) == steps and sum(depths) == 5 * steps
    return depths


def examples(task, seed, split, offset, count, size, chain):
    if task == "maze":
        return batch(size, split, offset, count, seed=seed)
    return generate(seed, split, offset, count, size, chain)


def new_model(task, recipe, width):
    kind = {"regular8": "untied", "regular32": "deep"}.get(recipe, "tied")
    model = (MazeNet if task == "maze" else CarryNet)(kind, width)
    model.depth = 2 * REFERENCE_LOOPS[recipe]
    return model


def predictions(model, grid, exits):
    """Read chosen outputs; repeat regular layer five before its original tail."""
    h = x = model.embed(grid)
    if model.kind == "untied":
        if min(exits) < 4:
            raise ValueError("Regular layer-repeat intervention requires at least eight block calls")
        for i in range(5):
            h = model.step(h, x, i)
        extra_max = 2 * max(exits) - 8
        for extra in range(extra_max + 1):
            if extra % 2 == 0 and 4 + extra // 2 in exits:
                tail = h
                for block in (5, 6, 7):
                    tail = model.step(tail, x, block + extra, block_index=block)
                yield 4 + extra // 2, model.read(tail)
            if extra < extra_max:
                h = model.step(h, x, 5 + extra, block_index=4)
        return
    if model.kind == "deep" and tuple(exits) != (16,):
        raise ValueError("The 32-layer stack must be read at its native depth")
    for loop in range(1, max(exits) + 1):
        h = model.step(h, x, 2 * loop - 2)
        h = model.step(h, x, 2 * loop - 1)
        if loop in exits:
            yield loop, model.read(h)


def train(task, recipe, seed, model, out):
    depths = training_depths(task, recipe, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda")
    positive_weight = torch.tensor(3.0 if task == "maze" else 1.0, device="cuda")
    input_stream, label_stream = hashlib.sha256(), hashlib.sha256()
    counters = dict(steps=0, examples=0, forward_blocks=0, backward_blocks=0, head_calls=0, skipped=0)
    size = 9 if task == "maze" else 8
    with gzip.open(out / "steps.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "loops", "examples", "forward_blocks", "backward_blocks", "head_calls",
                         "skipped", "grids_sha256", "labels_sha256"))
        for step, loops in enumerate(depths, 1):
            g, y = examples(task, seed, "train", (step - 1) * BATCH, BATCH, size, 0)
            inputs, targets = g.tobytes(), y.tobytes()
            input_stream.update(inputs)
            label_stream.update(targets)
            grid = torch.as_tensor(g, dtype=torch.long, device="cuda")
            target = torch.as_tensor(y, dtype=torch.float32, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                if recipe == "random_all":
                    losses = [F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=positive_weight)
                              for _, logits in predictions(model, grid, range(1, loops + 1))]
                    loss = torch.stack(losses).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(model(grid).float(), target,
                                                              pos_weight=positive_weight)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            skipped = int(scaler.get_scale() < scale_before)
            head_calls = loops if recipe == "random_all" else 1
            writer.writerow((step, loops, BATCH, 2 * loops, 2 * loops, head_calls, skipped,
                             hashlib.sha256(inputs).hexdigest(), hashlib.sha256(targets).hexdigest()))
            counters["steps"] += 1
            counters["examples"] += len(g)
            counters["forward_blocks"] += 2 * loops
            counters["backward_blocks"] += 2 * loops
            counters["head_calls"] += head_calls
            counters["skipped"] += skipped
            lr = 0.0001 + 0.0009 * (1 + math.cos(math.pi * step / len(depths))) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            if step % 200 == 0:
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite training loss at step {step}")
                print(task, recipe, seed, step, "loss", value, flush=True)
    if task == "maze" and seed in TRAIN_GRID_HASHES and input_stream.hexdigest() != TRAIN_GRID_HASHES[seed]:
        raise ValueError("Maze input stream differs from the original study")
    return dict(counters, grids_sha256=input_stream.hexdigest(), labels_sha256=label_stream.hexdigest(),
                scaler=scaler.state_dict())


@torch.inference_mode()
def check_reference(task, recipe, model, out):
    size, chain, _ = TIERS[task]["native"]
    g, _ = examples(task, 0, TEST_SPLIT, 0, 8, size, chain)
    grid = torch.as_tensor(g, device="cuda", dtype=torch.long)
    loops = REFERENCE_LOOPS[recipe]
    with torch.autocast("cuda", dtype=torch.float16):
        amp = model(grid).float().cpu().numpy()
        _, manual = next(predictions(model, grid, (loops,)))
        manual = manual.float().cpu().numpy()
    fp32 = model(grid).float().cpu().numpy()
    np.savez_compressed(out / "ref.npz", amp=amp, manual=manual, fp32=fp32)
    if not all(np.isfinite(a).all() for a in (amp, manual, fp32)):
        raise FloatingPointError("Nonfinite reference logits")
    if not np.array_equal(manual, amp):
        raise ValueError("FP16 native and explicit forward paths differ")
    max_diff = float(np.max(np.abs(manual - fp32)))
    bound = 0.05 + 0.02 * float(np.max(np.abs(fp32)))
    agree = float(np.mean((manual >= 0) == (fp32 >= 0)))
    if max_diff > bound or agree < 0.98:
        raise ValueError(f"FP16/FP32 check failed: {max_diff=} {bound=} {agree=}")
    return dict(loops=loops, examples=len(g), max_abs_error=max_diff, tolerance=bound, decision_agreement=agree)


def packed(mask):
    return np.packbits(np.ravel(mask), bitorder="big").tobytes().hex()


@torch.inference_mode()
def evaluate(task, recipe, model, out):
    exits = (16,) if recipe == "regular32" else EXITS
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for tier, (size, chain, chunk) in TIERS[task].items():
            g, y = examples(task, 0, TEST_SPLIT, 0, TEST_COUNT, size, chain)
            for start in range(0, len(g), chunk):
                grids = g[start:start + chunk]
                truth = y[start:start + chunk]
                grid = torch.as_tensor(grids, device="cuda", dtype=torch.long)
                rows = [dict(tier=tier, item=start + j, truth=packed(target), n=target.size,
                             grid_sha256=hashlib.sha256(inputs.tobytes()).hexdigest())
                        for j, (inputs, target) in enumerate(zip(grids, truth))]
                with torch.autocast("cuda", dtype=torch.float16):
                    for loops, logits in predictions(model, grid, exits):
                        if not torch.isfinite(logits).all() or tuple(logits.shape) != truth.shape:
                            raise ValueError(f"Invalid output shape or logits: {task}, {recipe}, {tier}, {start}")
                        masks = (logits >= 0).cpu().numpy()
                        for row, mask in zip(rows, masks):
                            stream.write(json.dumps(dict(row, loops=loops, pred=packed(mask)),
                                                    separators=(",", ":")) + "\n")


def run(task, recipe, seed, out, source_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a full source commit SHA")
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("The worker requires a Kaggle Tesla T4 GPU")
    source = Path(__file__).resolve().parent
    for name, expected in PINNED_SOURCES.items():
        if file_hash(source / name) != expected:
            raise ValueError(f"Upstream maze file changed: {name}")

    out.mkdir(exist_ok=True, parents=True)
    if (out / "fit.json").exists():
        raise FileExistsError(f"Fit already completed: {out}")
    started = time.monotonic()
    _, width = SETTINGS[task]
    torch.manual_seed(seed)
    model = new_model(task, recipe, width)
    hashes = [module_hash(part) for part in (model.embed, model.head, model.blocks[0], model.blocks[1])]
    if any(module_hash(block) != hashes[2 + i % 2] for i, block in enumerate(model.blocks)):
        raise ValueError("Initial regular blocks do not match the shared pair")
    meta = dict(task=task, recipe=recipe, seed=seed, source_commit=source_commit, width=width,
                kind=model.kind, native_blocks=model.depth, initial=hashes,
                params=sum(p.numel() for p in model.parameters()),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                device=torch.cuda.get_device_name(), training_dtype="fp16 autocast; FP32 master weights",
                eval_dtype="fp16 autocast")
    model = model.cuda()
    meta.update(train(task, recipe, seed, model, out))
    checkpoint = out / "checkpoint.pt"
    torch.save(dict(task=task, recipe=recipe, seed=seed, source_commit=source_commit, width=width,
                    kind=model.kind, depth=model.depth, state=model.state_dict()), checkpoint)
    del model
    meta["checkpoint_sha256"] = file_hash(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(saved[key] != meta[key] for key in ("task", "recipe", "seed", "source_commit", "width", "kind")):
        raise ValueError("Reloaded checkpoint metadata differs")
    model = new_model(task, recipe, width)
    model.load_state_dict(saved["state"], strict=True)
    model = model.cuda().eval()
    meta["ref"] = check_reference(task, recipe, model, out)
    evaluate(task, recipe, model, out)
    meta["runtime_seconds"] = time.monotonic() - started
    temporary = out / "fit.json.partial"
    temporary.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(out / "fit.json")
    print(task, recipe, seed, "complete", meta["runtime_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SETTINGS, required=True)
    parser.add_argument("--recipe", choices=REFERENCE_LOOPS, required=True)
    parser.add_argument("--seed", type=int, choices=range(1729, 1741), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    run(**vars(parser.parse_args()))
