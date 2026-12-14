"""Train the middle-repeat arm or evaluate one immutable T4 checkpoint on Kaggle."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np
import torch

import w1_worker as w1
from control_data import T4_SOURCE
from fit_recipe import file_hash, module_hash


RECIPES = ("trained_middle", "tied", "regular_middle", "regular_last")
DEPTHS = (8, 32)


def block_order(recipe, calls):
    """One-based physical block numbers, in order; absolute call index controls input recall."""
    if calls not in DEPTHS:
        raise ValueError(f"Unexpected evaluation depth {calls}")
    if recipe == "trained_middle":
        return (1, 2) + (3, 4) * ((calls - 4) // 2) + (5, 6)
    if recipe == "tied":
        return (1, 2) * (calls // 2)
    if recipe == "regular_middle":
        return (1, 2) + (3, 4) * ((calls - 6) // 2) + (5, 6, 7, 8)
    if recipe == "regular_last":
        return (1, 2, 3, 4, 5, 6) + (7, 8) * ((calls - 6) // 2)
    raise ValueError(f"Unrecognized repetition rule {recipe}")


class MiddleRepeat:
    """Keep six physical blocks; train them through W1's native eight-call update."""

    def __init__(self, width):
        # Create the entire W1 model first so the embedding, head and both initial
        # blocks consume exactly the same random draws as the archived endpoints.
        super().__init__("untied", width)
        self.blocks = self.blocks[:6]
        self.kind = "trained_middle"

    def forward(self, grid):
        h = x = self.embed(grid)
        for call, physical in enumerate((0, 1, 2, 3, 2, 3, 4, 5)):
            h = self.step(h, x, call, block_index=physical)
        return self.read(h)


class MiddleMaze(MiddleRepeat, w1.MazeNet):
    pass


class MiddleCarry(MiddleRepeat, w1.CarryNet):
    pass


def new_model(task, recipe):
    _, width = w1.SETTINGS[task]
    if recipe == "trained_middle":
        return (MiddleMaze if task == "maze" else MiddleCarry)(width)
    return w1.new_model(task, "fixed4" if recipe == "tied" else "regular8", width)


def predict(model, grid, order):
    h = x = model.embed(grid)
    for call, physical in enumerate(order):
        h = model.step(h, x, call, block_index=physical - 1)
    return model.read(h)


@torch.inference_mode()
def reference(task, model, orders, out):
    size, chain, _ = w1.TIERS[task]["native"]
    g, _ = w1.examples(task, 0, w1.TEST_SPLIT, 0, 8, size, chain)
    grid = torch.as_tensor(g, dtype=torch.long, device="cuda")

    def logits_by_depth():
        return {d: predict(model, grid, orders[d]).float().cpu().numpy() for d in DEPTHS}

    with torch.autocast("cuda", dtype=torch.float16):
        native = model(grid).float().cpu().numpy()
        manual = logits_by_depth()
    full = logits_by_depth()
    np.savez_compressed(out / "ref.npz", amp=native, manual=manual[8], fp32=full[8],
                        manual32=manual[32], fp32_32=full[32])
    result = {}
    for d in DEPTHS:
        a, b = manual[d], full[d]
        finite = np.isfinite(a).all() and np.isfinite(b).all()
        error = float(np.max(np.abs(a - b))) if finite else None
        tolerance = 0.05 + 0.02 * float(np.max(np.abs(b))) if finite else None
        agree = float(np.mean((a >= 0) == (b >= 0))) if finite else None
        native_ok = d != 8 or np.array_equal(native, a)
        result[str(d)] = dict(loops=d // 2, examples=len(g), max_abs_error=error,
                              tolerance=tolerance, decision_agreement=agree,
                              passed=bool(finite and native_ok and error <= tolerance and agree >= 0.98))
    return result


@torch.inference_mode()
def evaluate(task, model, orders, out):
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for tier, (size, chain, chunk) in w1.TIERS[task].items():
            g, y = w1.examples(task, 0, w1.TEST_SPLIT, 0, w1.TEST_COUNT, size, chain)
            for start in range(0, len(g), chunk):
                inputs, truth = g[start:start + chunk], y[start:start + chunk]
                rows = [dict(tier=tier, item=start + i, n=target.size, truth=w1.packed(target),
                             grid_sha256=hashlib.sha256(item.tobytes()).hexdigest())
                        for i, (item, target) in enumerate(zip(inputs, truth))]
                grid = torch.as_tensor(inputs, dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    for d in DEPTHS:
                        logits = predict(model, grid, orders[d])
                        if tuple(logits.shape) != truth.shape or not torch.isfinite(logits).all():
                            raise ValueError(f"Invalid logits at {task} {tier} {start} {d}")
                        for row, mask in zip(rows, (logits >= 0).cpu().numpy()):
                            stream.write(json.dumps(dict(row, loops=d // 2, pred=w1.packed(mask)),
                                                    separators=(",", ":")) + "\n")


def run(task, recipe, seed, out, source_commit, controls):
    if not re.fullmatch(r"[a-f0-9]{40}", source_commit):
        raise ValueError("Expected the frozen study source SHA.")
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("A Kaggle T4 is required.")
    started = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty work directory: {out}")
    archived_recipe = "tied" if recipe == "tied" else "regular"
    baseline = controls / "fits" / task / str(seed) / archived_recipe
    original = json.loads((baseline / "fit.json").read_text())
    if (original["task"], original["seed"], original["source_commit"], original["recipe"]) != (
            task, seed, T4_SOURCE, archived_recipe):
        raise ValueError(f"Incorrect archived T4 identity at {baseline}")

    torch.manual_seed(seed)
    model = new_model(task, recipe)
    initial = [module_hash(part) for part in (model.embed, model.head, model.blocks[0], model.blocks[1])]
    if initial != original["initial"] or any(
            module_hash(b) != initial[2 + i % 2] for i, b in enumerate(model.blocks)):
        raise ValueError("Embedding, head or initial block copying differs from T4.")
    orders = {d: block_order(recipe, d) for d in DEPTHS}
    width = w1.SETTINGS[task][1]
    new_fit = recipe == "trained_middle"
    weight_origin = dict(task=task, seed=seed, width=width, kind=model.kind, depth=model.depth,
                         recipe=recipe if new_fit else archived_recipe,
                         source_commit=source_commit if new_fit else T4_SOURCE)
    meta = dict(task=task, seed=seed, recipe=recipe, source_commit=source_commit, kind=model.kind,
                checkpoint_recipe=weight_origin["recipe"], checkpoint_source_commit=weight_origin["source_commit"],
                width=width, native_blocks=model.depth, params=sum(p.numel() for p in model.parameters()),
                block_order=orders, initial=initial, training_dtype="fp16 autocast; FP32 master weights",
                eval_dtype="fp16 autocast", device=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    checkpoint = out / "checkpoint.pt"
    if new_fit:
        model.cuda()
        # The W1 regular8 path calls model(grid) once, applies one loss at the
        # final output and uses its original data, scaler, clipping and optimizer.
        meta.update(w1.train(task, "regular8", seed, model, out))
        matched = ("steps", "examples", "forward_blocks", "backward_blocks",
                   "head_calls", "grids_sha256", "labels_sha256")
        if any(meta[k] != original[k] for k in matched):
            raise ValueError("The training stream or compute counts differ from T4.")
        torch.save(dict(weight_origin, state=model.state_dict()), checkpoint)
    else:
        shutil.copyfile(baseline / "checkpoint.pt", checkpoint)
    del model
    meta["checkpoint_sha256"] = file_hash(checkpoint)
    if not new_fit and meta["checkpoint_sha256"] != original["checkpoint_sha256"]:
        raise ValueError(f"Reused checkpoint bytes differ from T4: {baseline}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(saved[key] != value for key, value in weight_origin.items()):
        raise ValueError("Checkpoint contents disagree with its registered identity.")
    model = new_model(task, recipe)
    model.load_state_dict(saved["state"], strict=True)
    model.cuda().eval()
    meta["ref"] = reference(task, model, orders, out)
    evaluate(task, model, orders, out)
    meta["runtime_seconds"] = time.monotonic() - started
    (out / "fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(task, recipe, seed, "complete", meta["runtime_seconds"], "precision", meta["ref"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=w1.SETTINGS)
    parser.add_argument("--seed", required=True, type=int, choices=range(1729, 1737))
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--controls", required=True, type=Path)
    run(**vars(parser.parse_args()))
