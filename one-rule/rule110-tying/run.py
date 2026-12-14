"""Train the preregistered sweep. Run with the loop-mac interpreter on CPU."""
import argparse
import copy
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / "dynamics-classes"
sys.path.insert(0, str(G1))
from dynamics import (BATCH, CELLS, END, NATIVE, SEEDS, TEST_SEED, UPDATES, Simulator,
                      array_hash, loss_for, rings, trajectory)

SYSTEM = "rule110"
GRID = (0., 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.)
ARMS = [(f"{value:g}", value) for value in GRID] + [("looped", None)]
G1_ARCHIVE = G1 / "dynamics-classes-results.zip"
G1_SOURCE = "cc827e85fcbe9cc53525af3c1d4af75a2205276a"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def flat_pairs(model):
    return torch.stack([torch.nn.utils.parameters_to_vector(pair.parameters())
                        for pair in model.pairs])


def penalty(model):
    weights = flat_pairs(model)
    # Center relative to one copy to keep exactly identical FP32 copies at zero.
    offsets = weights - weights[:1]
    return (offsets - offsets.mean(dim=0)).square().sum()


@torch.no_grad()
def average_pair(model):
    result = copy.deepcopy(model.pairs[0])
    for dest, *sources in zip(result.parameters(), *(p.parameters() for p in model.pairs), strict=True):
        dest.copy_(torch.stack(sources).double().mean(dim=0))
    return result


@torch.inference_mode()
def rollouts(model, batch, average=None):
    state = model.initial(batch)
    native = []
    for step in range(NATIVE):
        pair = model.pairs[min(step, len(model.pairs) - 1)]
        state = pair(state)
        native.append(model.head(state).squeeze(-1))
    rules = {"looped": model.pairs[0]} if average is None else {"last": model.pairs[-1], "average": average}
    result = {}
    for name, pair in rules.items():
        hidden = state
        outputs = list(native)
        for _ in range(NATIVE, END):
            hidden = pair(hidden)
            outputs.append(model.head(hidden).squeeze(-1))
        result[name] = torch.stack(outputs)
    return result


def first_errors(wrong_cell):
    missed = wrong_cell.any(axis=2)
    return np.where(missed.any(axis=0), missed.argmax(axis=0) + 1, 0)


def batches(seed):
    rng = np.random.default_rng(10000 + seed)
    for _ in range(UPDATES):
        yield rings(SYSTEM, rng, BATCH)


def initial_hash(model):
    shared = hashlib.sha256()
    for name, param in model.state_dict().items():
        if not name.startswith("pairs.") or name.startswith("pairs.0."):
            shared.update(param.numpy().tobytes())
    return shared.hexdigest()


def g1_record(archive, seed, arm):
    return json.loads(archive.read(f"raw/rule110-{seed}-{arm}/fit.json"))


def preflight(archive, test, truth):
    with np.load(io.BytesIO(archive.read("raw/rule110.npz"))) as g1:
        assert np.array_equal(g1["start"], test) and np.array_equal(g1["truth"], truth)
    error = np.zeros((END, 4, CELLS), dtype=bool)
    error[[0, 7, 71], [0, 1, 2], 63] = True
    assert first_errors(error).tolist() == [1, 8, 72, 0]

    expected = {}
    for seed in SEEDS:
        stream = hashlib.sha256()
        for x in batches(seed):
            stream.update(x.tobytes())
        for arm in ("regular", "looped"):
            torch.manual_seed(seed)
            model = Simulator(SYSTEM, arm)
            receipt = g1_record(archive, seed, arm)
            assert receipt["training_commit"] == G1_SOURCE
            assert initial_hash(model) == receipt["initial_shared_sha256"]
            assert stream.hexdigest() == receipt["training_stream_sha256"]
            assert array_hash(test) == receipt["test_input_sha256"]
        expected[seed] = stream.hexdigest()

    model = Simulator(SYSTEM, "regular")
    assert penalty(model).item() == 0.
    # Shift every parameter of one copy by a known amount before checking autograd.
    with torch.no_grad():
        for param in model.pairs[-1].parameters():
            param.add_(0.125)
    vectors = flat_pairs(model).detach().double()
    differences = vectors - vectors.mean(dim=0)
    value = penalty(model)
    torch.testing.assert_close(value.double(), differences.square().sum(), atol=1e-5, rtol=1e-6)
    value.backward()
    grads = torch.stack([torch.nn.utils.parameters_to_vector(p.grad for p in pair.parameters())
                         for pair in model.pairs])
    torch.testing.assert_close(grads.double(), 2 * differences, atol=2e-6, rtol=1e-6)
    with torch.no_grad():
        batch = torch.from_numpy(test[:2])
        avg = average_pair(model)
        reference = vectors.mean(dim=0).float()
        assert torch.equal(torch.nn.utils.parameters_to_vector(avg.parameters()), reference)
        calls = []
        hooks = [pair.register_forward_hook(lambda *_, index=i: calls.append(index))
                 for i, pair in enumerate([*model.pairs, avg])]
        out = rollouts(model, batch, avg)
        for hook in hooks:
            hook.remove()
        assert calls == list(range(NATIVE)) + [7] * (END-NATIVE) + [8] * (END-NATIVE)
        assert torch.equal(out["last"], model(batch, END))
        assert torch.equal(out["average"][:NATIVE], model(batch, NATIVE))
    return expected


def fit(raw, archive, seed, label, strength, test, stream_expected, revision):
    native_arm = "looped" if strength is None else "regular"
    folder = raw / f"{seed}-{label}"
    folder.mkdir(exist_ok=True)
    receipt_path = folder / "fit.json"
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text())
        assert rec["revision"] == revision and rec["stream"] == stream_expected
        assert all(digest(folder / file) == sha for file, sha in rec["files"].items())
        return

    started = time.monotonic()
    torch.manual_seed(seed)
    model = Simulator(SYSTEM, native_arm)
    initial = initial_hash(model)
    assert initial == g1_record(archive, seed, native_arm)["initial_shared_sha256"]
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    stream = hashlib.sha256()
    history = []
    for i, x in enumerate(batches(seed)):
        stream.update(x.tobytes())
        target = torch.from_numpy(trajectory(SYSTEM, x, NATIVE).astype("float32"))
        lr = .0002 + .0009 * (1 + math.cos(math.pi * i / (UPDATES-1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        bce = loss_for(SYSTEM, model(torch.from_numpy(x), NATIVE), target)
        term = strength * penalty(model) if strength else 0.
        loss = bce + term if strength else bce
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append((bce.item(), float(term.detach()) if strength else 0., grad.item(), lr))
    assert stream.hexdigest() == stream_expected
    np.save(folder / "training.npy", np.asarray(history))
    torch.save(model.state_dict(), folder / "weights.pt")
    model.eval()
    avg = average_pair(model) if native_arm == "regular" else None
    chunks = {}
    for batch in torch.from_numpy(test).split(BATCH):
        for rule, values in rollouts(model, batch, avg).items():
            assert torch.isfinite(values).all()
            chunks.setdefault(rule, []).append(values.numpy())
    logits = {rule: np.concatenate(parts, axis=1) for rule, parts in chunks.items()}
    np.savez_compressed(folder / "predictions.npz",
                        **{r: np.packbits(v >= 0, axis=-1) for r, v in logits.items()})
    endpoint = {}
    if strength in (0., None):
        g1_name = f"raw/rule110-{seed}-{native_arm}/outputs.npz"
        with np.load(io.BytesIO(archive.read(g1_name))) as z:
            g1 = z["outputs"]
        our = logits["looped" if strength is None else "last"]
        endpoint = {"g1_max_abs_logit_difference": float(np.max(np.abs(our - g1))),
                    "g1_different_cell_decisions": int(np.count_nonzero((our >= 0) != (g1 >= 0)))}
    write_json(receipt_path, {"revision": revision, "seed": seed, "arm": label, "lambda": strength,
               "stream": stream.hexdigest(), "initial_shared": initial, "test_input": array_hash(test),
               "parameters": sum(p.numel() for p in model.parameters()), "updates": len(history),
               "seconds": time.monotonic() - started, **endpoint,
               "files": {f: digest(folder / f) for f in ("predictions.npz", "training.npy", "weights.pt")}})
    print(f"Finished seed {seed}, {label} in {time.monotonic()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="output directory, resumable with the same source")
    raw = parser.parse_args().raw
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    raw.mkdir(parents=True, exist_ok=True)
    assert not git("status", "--porcelain", "--", "run.py", "PREREGISTRATION.md", "../dynamics-classes/dynamics.py")
    revision = git("log", "-1", "--format=%H", "--", "run.py")
    env = {"source_commit": revision, "preregistration_commit": git("log", "-1", "--format=%H", "--", "PREREGISTRATION.md"),
           "g1_source_commit": G1_SOURCE, "platform": platform.platform(), "python": sys.version,
           "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
           "interop_threads": torch.get_num_interop_threads(), "torch": str(torch.__version__),
           "numpy": np.__version__, "training_log_columns": ["bce", "weighted_penalty", "gradient_norm", "lr"],
           "sources": {p: digest(HERE / p) for p in ("run.py", "PREREGISTRATION.md", "../dynamics-classes/dynamics.py")}}
    test = rings(SYSTEM, np.random.default_rng(TEST_SEED), 64)
    truth = trajectory(SYSTEM, test, END)
    with ZipFile(G1_ARCHIVE) as archive:
        g1_env = json.loads(archive.read("raw/run.json"))["environment"]
        assert env["sources"]["../dynamics-classes/dynamics.py"] == g1_env["sources"]["dynamics.py"]
        streams = preflight(archive, test, truth)
        write_json(raw / "protocol.json", {**env, "passed_preflight": True, "streams": streams})
        np.savez_compressed(raw / "test.npz", start=test, truth=truth.astype(np.uint8))
        print("Preflight passed, starting 36 fits.", flush=True)
        for seed, (label, strength) in itertools.product(SEEDS, ARMS):
            fit(raw, archive, seed, label, strength, test, streams[seed], revision)


if __name__ == "__main__":
    main()
