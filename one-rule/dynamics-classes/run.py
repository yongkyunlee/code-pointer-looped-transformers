"""Run the parity gate, then all paired fits on one four-thread Mac CPU process."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

from dynamics import (ARMS, BATCH, CELLS, END, NATIVE, SEEDS, SYSTEMS, TEST_SEED,
                      UPDATES, Simulator, advance, array_hash, loss_for, rings, trajectory)

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def write_json(name, data):
    name.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar(system, line):
    result = []
    for i, c in enumerate(line):
        l, r = line[(i - 1) % CELLS], line[(i + 1) % CELLS]
        if system == "diffusion":
            y = c + .12 * (l - 2*c + r)
        elif system == "shift":
            y = l
        elif system == "rule110":
            y = (0, 1, 1, 1, 0, 1, 1, 0)[int(4*l + 2*c + r)]
        else:
            f = lambda v: 3.9 * v * (1 - v)
            y = .9*f(c) + .05*(f(l) + f(r))
        result.append(y)
    return result


def provenance():
    if git("status", "--porcelain", "--", "run.py", "dynamics.py", "PREREGISTRATION.md"):
        raise ValueError("Uncommitted training source")
    revision = git("log", "-1", "--format=%H", "--", "run.py", "dynamics.py")
    return {"training_commit": revision,
            "preregistration_commit": git("log", "-1", "--format=%H", "--", "PREREGISTRATION.md"),
            "sources": {p: digest(HERE/p) for p in ("run.py", "dynamics.py", "PREREGISTRATION.md")},
            "platform": platform.platform(), "machine": platform.machine(),
            "hardware": subprocess.check_output(["sysctl", "hw.model", "machdep.cpu.brand_string",
                                                "hw.memsize", "hw.logicalcpu"], text=True).strip(),
            "python": sys.version, "packages": {k: metadata.version(k) for k in ("torch", "numpy", "matplotlib")},
            "threads": torch.get_num_threads(), "device": "cpu", "dtype": "float32",
            "m0_ready": (Path.home()/".venvs/loop-mac/READY").read_text().splitlines()}


def gate():
    t = time.monotonic()
    result = {"passed": False, "environment": provenance(), "checks": []}
    try:
        for system in SYSTEMS:
            x = rings(system, np.random.default_rng(89311), 4)
            if system == "rule110":
                # Ring aligned repetitions of 00010111 include every binary triple.
                x[0] = np.tile([0, 0, 0, 1, 0, 1, 1, 1], 8)
            ref = x.astype(np.float64)
            slow = ref.tolist()
            delta = 0.
            for _ in range(NATIVE):
                ref = advance(system, ref)
                slow = [scalar(system, row) for row in slow]
                delta = max(delta, float(np.abs(ref - slow).max()))
            record = {"system": system, "scalar_max_abs": delta, "arms": {}}
            result["checks"].append(record)
            assert delta == 0 if system in ("rule110", "shift") else delta < 1e-12
            inp = torch.from_numpy(x)
            ys = torch.from_numpy(trajectory(system, x, NATIVE)).float()
            for arm in ARMS:
                torch.manual_seed(5523)
                model = Simulator(system, arm)
                calls = []
                handles = [layer.register_forward_hook(lambda *_, idx=(i, j): calls.append(idx))
                           for i, pair in enumerate(model.pairs) for j, layer in enumerate(pair)]
                with torch.no_grad():
                    extended = model(inp, END)
                for handle in handles:
                    handle.remove()
                expected = [(min(i, len(model.pairs)-1), j) for i in range(END) for j in range(2)]
                assert calls == expected
                out = model(inp, NATIVE)
                assert torch.equal(out.detach(), extended[:NATIVE])
                if arm == "looped":
                    base = extended
                else:
                    assert torch.equal(base, extended)
                    assert torch.equal(model.native_last(inp), out[-1])
                loss = loss_for(system, out, ys)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                record["arms"][arm] = {"calls_correct": calls == expected, "layer_calls": len(calls),
                                      "loss": loss.item(), "grad_norm": grad.item(),
                                      "prefix_max_abs": float((out.detach()-extended[:NATIVE]).abs().max())}
                assert torch.isfinite(loss) and grad > 0
        result["passed"] = True
    finally:
        result["wall_seconds"] = time.monotonic() - t
        result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(RAW/"gate.json", result)
    print("G1 gate passed", flush=True)


def fit(system, seed, arm, test, revision):
    folder = RAW/f"{system}-{seed}-{arm}"
    folder.mkdir(exist_ok=True)
    if (folder/"fit.json").exists():
        receipt = json.loads((folder/"fit.json").read_text())
        assert receipt["training_commit"] == revision
        assert all(digest(folder/file) == value for file, value in receipt["files"].items())
        return
    started = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 10000)
    model = Simulator(system, arm)
    init_hash = hashlib.sha256()
    for name, p in model.state_dict().items():
        if not name.startswith("pairs.") or name.startswith("pairs.0."):
            init_hash.update(p.numpy().tobytes())
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    stream = hashlib.sha256()
    losses = []
    for i in range(UPDATES):
        x = rings(system, rng, BATCH)
        stream.update(x.tobytes())
        y = trajectory(system, x, NATIVE).astype("float32")
        lr = .0002 + .0009 * (1 + math.cos(math.pi * i / (UPDATES-1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = loss_for(system, model(torch.from_numpy(x), NATIVE), torch.from_numpy(y))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append((loss.item(), grad.item(), lr))
        if i == 49 or (i+1) % 250 == 0:
            print(system, seed, arm, i+1, f"loss={loss.item():.6f}", f"{time.monotonic()-started:.1f}s", flush=True)
    np.save(folder/"training.npy", np.array(losses))
    torch.save(model.state_dict(), folder/"weights.pt")
    model.eval()
    with torch.inference_mode():
        chunks = []
        for batch in torch.from_numpy(test).split(BATCH):
            values = model(batch, END)
            assert torch.isfinite(values).all()
            if arm == "regular":
                assert torch.equal(values[NATIVE-1], model.native_last(batch))
            chunks.append(values.numpy())
    np.savez_compressed(folder/"outputs.npz", outputs=np.concatenate(chunks, axis=1))
    receipt = {"system": system, "seed": seed, "arm": arm, "training_commit": revision,
               "parameters": sum(p.numel() for p in model.parameters()), "updates": UPDATES,
               "training_stream_sha256": stream.hexdigest(), "initial_shared_sha256": init_hash.hexdigest(),
               "test_input_sha256": array_hash(test), "native_last_checked": arm == "regular",
               "files": {f: digest(folder/f) for f in ("weights.pt", "training.npy", "outputs.npz")},
               "wall_seconds": time.monotonic()-started, "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write_json(folder/"fit.json", receipt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["gate", "fit"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    RAW.mkdir(exist_ok=True)
    if args.stage == "gate":
        gate()
        return
    env = provenance()
    passed = json.loads((RAW/"gate.json").read_text())
    assert passed["passed"] and env == passed["environment"]
    wall = time.monotonic()
    start_utc = datetime.now(timezone.utc).isoformat()
    for system in SYSTEMS:
        x = rings(system, np.random.default_rng(TEST_SEED), 64)
        data = {"start": x, "truth": trajectory(system, x, END)}
        if system == "logistic":
            perturbed = x.astype("float64")
            perturbed[:, 30] += 1e-6
            data["perturbed"] = trajectory(system, perturbed, END)
        np.savez_compressed(RAW/f"{system}.npz", **data)
        for seed in SEEDS:
            for arm in ARMS:
                fit(system, seed, arm, x, env["training_commit"])
    write_json(RAW/"run.json", {"started_utc": start_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
                                "wall_seconds": time.monotonic()-wall, "environment": env,
                                "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()

