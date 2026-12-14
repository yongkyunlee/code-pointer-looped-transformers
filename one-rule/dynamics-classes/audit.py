"""Rebuild all curves and horizon contrasts from the experiment directory or results ZIP."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from dynamics import (ARMS, BATCH, CELLS, END, NATIVE, SEEDS, SYSTEMS, TEST_SEED, UPDATES,
                      Simulator, array_hash, rings)
from run import scalar

HERE = Path(__file__).resolve().parent


class Evidence:
    def __init__(self, archive=None):
        self.zip = ZipFile(archive) if archive else None

    def bytes(self, name):
        return self.zip.read(name) if self.zip else (HERE/name).read_bytes()

    def json(self, name):
        return json.loads(self.bytes(name))

    def arrays(self, name):
        return np.load(io.BytesIO(self.bytes(name)), allow_pickle=False)


def settings():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)


def scalar_frames(system, start):
    rows = start.tolist()
    steps = []
    for _ in range(END):
        rows = [scalar(system, row) for row in rows]
        steps.append(rows)
    return np.array(steps, dtype=np.float64)


def measure(pred, truth, binary):
    assert pred.shape == truth.shape == (END, 64, CELLS)
    assert np.isfinite(pred).all()
    errors = pred - truth
    missed = (np.abs(errors) > .25).any(axis=2)
    failed = missed.any(axis=0)
    # First threshold violation, with null retained for censoring.
    restricted = np.where(failed, missed.argmax(axis=0) + 1, END)
    mse = (errors ** 2).mean(axis=(1, 2))
    survival = (~np.logical_or.accumulate(missed, axis=0)).mean(axis=1)
    out = {"mean_horizon": float(restricted.mean()),
           "native_capped_horizon": float(np.minimum(restricted, NATIVE).mean()),
           "failed_rings": int(failed.sum()),
           "first_crossing": [int(t) if hit else None for t, hit in zip(restricted, failed)],
           "error": mse.tolist(), "survival": survival.tolist()}
    if binary:
        assert np.array_equal(mse, (pred != truth).mean(axis=(1, 2)))
        out["accuracy"] = (1 - mse).tolist()
    return out


def average(records):
    keys = ["mean_horizon", "native_capped_horizon", "error", "survival"]
    if "accuracy" in records[0]:
        keys.append("accuracy")
    return {k: np.mean([r[k] for r in records], axis=0).tolist() for k in keys}


@torch.inference_mode()
def verify_checkpoint(data, folder, metadata, x, target):
    system, arm = metadata["system"], metadata["arm"]
    m = Simulator(system, arm)
    m.load_state_dict(torch.load(io.BytesIO(data.bytes(folder+"/weights.pt")), weights_only=True,
                                 map_location="cpu"), strict=True)
    assert sum(p.numel() for p in m.parameters()) == metadata["parameters"]
    m.eval()
    for offset in range(0, len(x), BATCH):
        inputs = torch.from_numpy(x[offset:offset+BATCH])
        full = m(inputs, END)
        assert np.array_equal(full.numpy(), target[:, offset:offset+BATCH])
        if arm == "regular":
            assert torch.equal(m.native_last(inputs), full[NATIVE-1])


def rebuild(data):
    if data.zip:
        hashes = data.json("manifest.json")
        names = data.zip.namelist()
        assert len(names) == len(set(names)) and set(names) == {*hashes, "manifest.json"}
        for name, sha in hashes.items():
            assert hashlib.sha256(data.bytes(name)).hexdigest() == sha, name
    gate = data.json("raw/gate.json")
    run = data.json("raw/run.json")
    assert gate["passed"] and gate["environment"] == run["environment"]
    env = run["environment"]
    for name, sha in env["sources"].items():
        assert hashlib.sha256(data.bytes(name)).hexdigest() == sha
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == sha
    assert env["threads"] == 4 and env["device"] == "cpu"
    assert [rec["system"] for rec in gate["checks"]] == list(SYSTEMS)
    for check in gate["checks"]:
        assert check["scalar_max_abs"] < 1e-12
        assert all(r["layer_calls"] == 2*END and r["calls_correct"] and r["prefix_max_abs"] == 0
                   and r["grad_norm"] > 0 for r in check["arms"].values())
    summary = {"seeds": list(SEEDS), "test_rings": 64, "test_seed": TEST_SEED, "steps": END,
               "threshold": .25, "censor_cap": END, "environment": env,
               "run_seconds": run["wall_seconds"], "gate_seconds": gate["wall_seconds"],
               "peak_rss_bytes": run["peak_process_rss_bytes"], "systems": {}}
    for system in SYSTEMS:
        binary = system == "rule110"
        with data.arrays(f"raw/{system}.npz") as z:
            x, truth = z["start"], z["truth"]
            assert np.array_equal(x, rings(system, np.random.default_rng(TEST_SEED), 64))
            assert np.array_equal(truth, scalar_frames(system, x))
            rec = {"test_input_sha256": array_hash(x), "metric": "wrong_cell_fraction" if binary else "mse",
                   "persistence": measure(np.broadcast_to(x, truth.shape), truth, binary), "fits": {}}
            if system == "logistic":
                perturbed = x.astype("float64")
                perturbed[:, 30] += 1e-6
                assert np.array_equal(z["perturbed"], scalar_frames(system, perturbed))
                rec["perturbed_exact"] = measure(z["perturbed"], truth, False)
        differences = []
        for seed in SEEDS:
            train_rng = np.random.default_rng(seed+10000)
            stream = hashlib.sha256()
            for _ in range(UPDATES):
                stream.update(rings(system, train_rng, BATCH).tobytes())
            pair = {}
            for arm in ARMS:
                folder = f"raw/{system}-{seed}-{arm}"
                metadata = data.json(folder+"/fit.json")
                for name, sha in metadata["files"].items():
                    assert hashlib.sha256(data.bytes(f"{folder}/{name}")).hexdigest() == sha
                assert (metadata["system"], metadata["seed"], metadata["arm"]) == (system, seed, arm)
                assert metadata["training_commit"] == env["training_commit"]
                assert metadata["test_input_sha256"] == rec["test_input_sha256"]
                assert metadata["training_stream_sha256"] == stream.hexdigest()
                assert metadata["native_last_checked"] == (arm == "regular")
                assert metadata["updates"] == UPDATES
                if arm == "looped":
                    shared_hash = metadata["initial_shared_sha256"]
                else:
                    assert metadata["initial_shared_sha256"] == shared_hash
                train = data.arrays(folder+"/training.npy")
                assert train.shape == (UPDATES, 3) and np.isfinite(train).all()
                with data.arrays(folder+"/outputs.npz") as z:
                    outputs = z["outputs"]
                verify_checkpoint(data, folder, metadata, x, outputs)
                pred = (outputs >= 0).astype(np.float64) if binary else outputs
                pair[arm] = measure(pred, truth, binary)
                pair[arm]["parameters"] = metadata["parameters"]
                pair[arm]["checkpoint_sha256"] = metadata["files"]["weights.pt"]
            differences.append(pair["looped"]["mean_horizon"] - pair["regular"]["mean_horizon"])
            rec["fits"][str(seed)] = pair
        rec["means"] = {a: average([pair[a] for pair in rec["fits"].values()]) for a in ARMS}
        mean = float(np.mean(differences))
        half = float(3.182446305284263 * np.std(differences, ddof=1) / np.sqrt(len(SEEDS)))
        rec["paired_horizon"] = {"differences": differences, "mean": mean, "ci95": [mean-half, mean+half]}
        summary["systems"][system] = rec
    horizons = {s: summary["systems"][s]["means"]["looped"]["mean_horizon"] for s in SYSTEMS}
    summary["looped_ranking"] = [{"rank": 1+sum(v > horizons[s] for v in horizons.values()), "system": s,
                                  "mean_horizon": horizons[s]} for s in sorted(SYSTEMS, key=horizons.get, reverse=True)]
    return summary


def write_curves(path, summary):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("system", "arm", "seed", "step", "error_metric", "error", "cell_accuracy",
                         "fraction_without_threshold_crossing"))
        for s, group in summary["systems"].items():
            rows = [(arm, "mean", values) for arm, values in group["means"].items()]
            rows.extend((arm, seed, value) for seed, pair in group["fits"].items() for arm, value in pair.items())
            rows.append(("persistence", "control", group["persistence"]))
            if "perturbed_exact" in group:
                rows.append(("perturbed_exact", "control", group["perturbed_exact"]))
            for arm, seed, m in rows:
                for t in range(END):
                    acc = m["accuracy"][t] if "accuracy" in m else ""
                    writer.writerow((s, arm, seed, t+1, group["metric"], m["error"][t], acc, m["survival"][t]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    settings()
    evidence = Evidence(args.zip)
    summary = rebuild(evidence)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    write_curves(args.out/"per-step.csv", summary)
    print("Verified 32 checkpoints, 2,048 ring forecasts and all 72 exits.")
