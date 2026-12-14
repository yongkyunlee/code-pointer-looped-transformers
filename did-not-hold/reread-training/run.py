"""Train final checkpoints and record clean, perturbed and donor-state trajectories."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn import functional as F

from study import (ARMS, BATCH, END, HERE, NATIVE, SEEDS, TASKS, UPDATES, Model, growth,
                   life, test_panel, training_data)

PROTOCOL = "252b063"
RAW = HERE / "raw"


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def train(task, seed, arm, folder, source):
    torch.manual_seed(seed)
    model = Model(task, arm)
    initial = life.weights_hash(model)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=.01)
    rate = .001 if task == "maze" else .002
    weight = torch.tensor(3.) if task == "maze" else None
    inputs, labels = hashlib.sha256(), hashlib.sha256()
    history = []
    started = time.monotonic()
    for i, (x, y) in enumerate(training_data(task, seed)):
        inputs.update(x.tobytes())
        labels.update(y.tobytes())
        lr = rate * (.1 + .45 * (1 + math.cos(math.pi * i / (UPDATES[task] - 1))))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        logits = model(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(y).float(), pos_weight=weight)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append((loss.item(), norm.item(), lr))
        if i == 19 or (i + 1) % 250 == 0:
            print(task, arm, seed, i + 1, "updates", round(time.monotonic() - started, 1), "s", flush=True)
    assert len(history) == UPDATES[task] and np.isfinite(history).all()
    np.save(folder / "training.npy", np.array(history))
    torch.save(model.state_dict(), folder / "weights.pt")
    dump(folder / "fit.json", dict(task=task, seed=seed, arm=arm, source=source,
         preregistration=git("rev-parse", PROTOCOL), utc=datetime.now(timezone.utc).isoformat(),
         train_seconds=time.monotonic()-started, python=sys.version.split()[0], torch=str(torch.__version__),
         numpy=np.__version__, platform=platform.platform(), device=str(next(model.parameters()).device),
         dtype=str(next(model.parameters()).dtype), threads=torch.get_num_threads(),
         parameters=sum(p.numel() for p in model.parameters()), updates=len(history), batch=BATCH,
         initial_sha256=initial, inputs_sha256=inputs.hexdigest(), targets_sha256=labels.hexdigest(),
         weights_sha256=sha(folder / "weights.pt"), training_sha256=sha(folder / "training.npy")))


def mask(model, state):
    logits = model.read(state)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite readout")
    return (logits >= 0).numpy()


@torch.inference_mode()
def measure(model, x):
    # Even batch boundaries keep donor i XOR 1 in the same batch on every panel.
    chunks = []
    for offset in range(0, len(x), 4):
        batch = torch.from_numpy(x[offset:offset + 4])
        donor = torch.arange(len(batch)) ^ 1
        assert (batch != batch[donor]).flatten(1).any(1).all()
        embedding = model.embed(batch)
        clean = model.step(embedding, embedding, 1)
        flat = clean.reshape(len(batch), -1, clean.shape[-1])
        moved, _, valid, initial_norm, d1 = growth.inject(
            flat, [flat.shape[1]] * len(batch), [51000 + offset + j for j in range(len(batch))])
        moved = moved.reshape_as(clean)
        assert torch.all((d1 / initial_norm - .001).abs() < 1e-6)
        distances, clean_masks, wipe_masks = [], [], []
        for depth in range(1, END[model.task] + 1):
            if depth > 1:
                clean = model.step(clean, embedding, depth)
                moved = model.step(moved, embedding, depth)
            if depth == 8:
                wiped = clean[donor].clone()
            if depth > 8:
                wiped = model.step(wiped, embedding, depth)
            distances.append(growth.norms((moved-clean).reshape_as(flat), valid).numpy())
            clean_masks.append(mask(model, clean))
            if depth >= 8:
                wipe_masks.append(mask(model, wiped))
                if depth == 8 or not model.reread:
                    assert np.array_equal(wipe_masks[-1], clean_masks[-1][donor.numpy()])
        ds = np.stack(distances)
        assert np.isfinite(ds).all() and np.array_equal(ds[0], d1.numpy())
        chunks.append((np.stack(clean_masks), np.stack(wipe_masks), ds, initial_norm.numpy()))
    clean, wipe, distance, state_norm = zip(*chunks)
    return dict(clean=np.concatenate(clean, axis=1), wipe=np.concatenate(wipe, axis=1),
                distance=np.concatenate(distance, axis=1), state_norm=np.concatenate(state_norm))


@torch.no_grad()
def check_native(model, x):
    # Independently verify the matching unmodified traversal in each task.
    t = torch.from_numpy(x[:4])
    manual = model(t)[-1]
    if model.task == "maze" and model.reread:
        assert torch.equal(manual, model.net(t))
    if not model.reread and model.task != "maze":
        direct = model.net(t, NATIVE[model.task])
        direct = direct[-1] if model.task == "rule110" else direct
        assert torch.equal(manual, direct)
    embedding = model.embed(t)
    first = model.step(embedding, embedding, 1)
    second = model.step(first, embedding, 2)
    assert torch.equal(second, model.step(first.clone() + torch.zeros_like(first), embedding, 2))


def run(task, seed, arm, source):
    folder = RAW / f"{task}-{seed}-{arm}"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "fit.json").exists():
        train(task, seed, arm, folder, source)
    receipt = json.loads((folder / "fit.json").read_text())
    assert (receipt["task"], receipt["seed"], receipt["arm"], receipt["source"]) == (task, seed, arm, source)
    assert sha(folder / "weights.pt") == receipt["weights_sha256"]
    assert sha(folder / "training.npy") == receipt["training_sha256"]
    if (folder / "measured.json").exists():
        assert json.loads((folder / "measured.json").read_text())["sha256"] == sha(folder / "evidence.npz")
        return
    started = time.monotonic()
    model = Model(task, arm).eval()
    model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    x, _ = test_panel(task)
    check_native(model, x)
    data = measure(model, x)
    if task == "maze":
        native, _ = test_panel(task, native_maze=True)
        with torch.inference_mode():
            data["native"] = np.concatenate([(model(batch)[-1] >= 0).numpy()
                                             for batch in torch.from_numpy(native).split(4)])
    np.savez_compressed(folder / "evidence.npz", **data)
    dump(folder / "measured.json", dict(sha256=sha(folder / "evidence.npz"),
         test_inputs_sha256=hashlib.sha256(x.tobytes()).hexdigest(), seconds=time.monotonic()-started))
    print("Measured", task, seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert platform.system() == "Darwin" and torch.get_default_dtype() == torch.float32
    assert not git("status", "--porcelain", "--", "study.py", "run.py", "PREREGISTRATION.md")
    source = git("log", "-1", "--format=%H", "--", "study.py", "run.py")
    for seed in ((args.seed,) if args.seed else SEEDS):
        for arm in ((args.arm,) if args.arm else ARMS):
            run(args.task, seed, arm, source)
