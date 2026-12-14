"""Replay all 36 checkpoints and reconstruct the tables from a raw directory or ZIP."""
import argparse
import copy
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from run import (ARMS, BATCH, CELLS, END, G1_ARCHIVE, GRID, HERE, NATIVE, SEEDS, SYSTEM,
                 TEST_SEED, UPDATES, Simulator, array_hash, batches, digest, first_errors,
                 g1_record, rings, trajectory, write_json)

T95 = 3.182446305284263


def paired_interval(differences):
    differences = np.asarray(differences, dtype=np.float64)
    mean = differences.mean()
    radius = T95 * differences.std(ddof=1) / np.sqrt(len(differences))
    return {"by_seed": differences.tolist(), "mean": mean, "ci95": [mean - radius, mean + radius]}


def classify(means, looped):
    means = np.array(means)
    gap = looped - means[0]
    jumps = np.diff(means)
    result = {"gap_at_zero": gap, "adjacent_changes": jumps.tolist(), "shape": "unresolved"}
    if gap <= 0:
        return result
    for i, jump in enumerate(jumps):
        if jump >= .7 * gap and np.all(means[i+1:] - means[0] >= .9 * gap):
            return {**result, "shape": "threshold-like", "interval": list(GRID[i:i+2])}
    if means[-1] - means[0] >= .5 * gap and jumps.max() < .7 * gap and jumps.min() >= -.1 * gap:
        result["shape"] = "gradual"
    return result


@torch.inference_mode()
def replay(model, x):
    # G1's own forward selects the last pair (or reuses the one physical pair).
    rules = {"looped" if len(model.pairs) == 1 else "last": model}
    if len(model.pairs) > 1:
        # Append a ninth pair. G1 uses it at exit 9 and repeats it at the remaining exits.
        extended = copy.deepcopy(model)
        avg = copy.deepcopy(model.pairs[0])
        states = [p.state_dict() for p in model.pairs]
        avg.load_state_dict({name: sum(s[name].double() for s in states).div(len(states)).float()
                             for name in states[0]})
        extended.pairs.append(avg)
        rules["average"] = extended
    logits = {}
    for rule, simulator in rules.items():
        full = [simulator(batch, END).numpy() for batch in torch.from_numpy(x).split(BATCH)]
        logits[rule] = np.concatenate(full, axis=1)
        assert np.isfinite(logits[rule]).all()
    if "average" in logits:
        assert np.array_equal(logits["last"][:NATIVE], logits["average"][:NATIVE])
    return logits


def distances(model):
    if len(model.pairs) == 1:
        return 0., 0.
    weights = np.stack([np.concatenate([p.detach().numpy().flatten() for p in pair.parameters()])
                        for pair in model.pairs]).astype(np.float64)
    mean_pairwise_squared = np.mean([np.mean((a-b)**2) for a, b in itertools.combinations(weights, 2)])
    centroid_squared = np.mean((weights - weights.mean(axis=0))**2)
    np.testing.assert_allclose(mean_pairwise_squared, 2*NATIVE/(NATIVE-1)*centroid_squared, rtol=1e-12)
    return float(np.sqrt(mean_pairwise_squared)), float(np.sqrt(centroid_squared))


def verify_and_score(read, g1, x, truth, env, seed, label, strength):
    folder = f"{seed}-{label}/"
    receipt = json.loads(read(folder + "fit.json"))
    assert receipt["seed"] == seed and receipt["arm"] == label and receipt["lambda"] == strength
    assert receipt["revision"] == env["source_commit"] and receipt["updates"] == UPDATES
    arm = "looped" if strength is None else "regular"
    original = g1_record(g1, seed, arm)
    assert receipt["initial_shared"] == original["initial_shared_sha256"]
    assert receipt["stream"] == env["streams"][str(seed)] == original["training_stream_sha256"]
    assert receipt["test_input"] == array_hash(x) == original["test_input_sha256"]
    for file, sha in receipt["files"].items():
        assert hashlib.sha256(read(folder + file)).hexdigest() == sha
    history = np.load(io.BytesIO(read(folder + "training.npy")))
    assert history.shape == (UPDATES, 4) and np.isfinite(history).all()
    model = Simulator(SYSTEM, arm).eval()
    model.load_state_dict(torch.load(io.BytesIO(read(folder + "weights.pt")), map_location="cpu", weights_only=True))
    assert sum(p.numel() for p in model.parameters()) == receipt["parameters"]
    logits = replay(model, x)
    pairwise, centroid = distances(model)
    rows, rings_out = [], []
    with np.load(io.BytesIO(read(folder + "predictions.npz"))) as stored:
        assert set(logits) == set(stored.files)
        for rule, values in logits.items():
            bits = np.unpackbits(stored[rule], axis=-1)
            assert bits.shape == (END, 64, CELLS)
            assert np.array_equal(bits, values >= 0)
            wrong = bits != truth
            hits = first_errors(wrong)
            # Separate ring-wise search checks the first-error calculation and censoring.
            events = [np.flatnonzero(ring.any(axis=1)) + 1 for ring in wrong.transpose(1, 0, 2)]
            assert hits.tolist() == [int(e[0]) if len(e) else 0 for e in events]
            capped = np.where(hits, hits, END)
            rows.append({"arm": label, "seed": seed, "rule": rule, "horizon": float(capped.mean()),
                         "survived_8": int(((hits == 0) | (hits > NATIVE)).sum()),
                         "survived_72": int((hits == 0).sum()), "rings": len(hits),
                         "pairwise_rms": pairwise, "centroid_rms": centroid})
            for i, (hit, horizon) in enumerate(zip(hits, capped)):
                rings_out.append({"arm": label, "seed": seed, "rule": rule, "ring": i,
                                  "event": int(hit > 0), "first_error": int(hit) if hit else "",
                                  "capped_horizon": int(horizon)})
    if strength in (0., None):
        with np.load(io.BytesIO(g1.read(f"raw/rule110-{seed}-{arm}/outputs.npz"))) as z:
            ours = logits["looped" if strength is None else "last"]
            diff = int(np.count_nonzero((ours >= 0) != (z["outputs"] >= 0)))
            max_abs = float(np.abs(ours - z["outputs"]).max())
        assert diff == receipt["g1_different_cell_decisions"]
        assert max_abs == receipt["g1_max_abs_logit_difference"]
        endpoint = {"seed": seed, "arm": label, "g1_different_cells": diff, "g1_max_abs_logit_difference": max_abs}
    else:
        endpoint = None
    return rows, rings_out, endpoint, receipt["seconds"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    values = {}
    for label, strength in ARMS:
        data = {}
        for rule in (["looped"] if strength is None else ["last", "average"]):
            points = [r for r in rows if r["arm"] == label and r["rule"] == rule]
            assert [r["seed"] for r in points] == list(SEEDS)
            values[label, rule] = np.array([r["horizon"] for r in points])
            data[rule] = {"mean_horizon": float(values[label, rule].mean()),
                          "horizons_by_seed": values[label, rule].tolist(),
                          "survived_8": sum(r["survived_8"] for r in points),
                          "survived_72": sum(r["survived_72"] for r in points)}
        groups[label] = {"rules": data, **{k: float(np.mean([r[k] for r in points]))
                                           for k in ("pairwise_rms", "centroid_rms")}}
    looped = values["looped", "looped"]
    comparisons = {}
    for rule in ("last", "average"):
        means = [values[label, rule].mean() for label, _ in ARMS[:-1]]
        comparisons[rule] = {**classify(means, looped.mean()),
                             "one_minus_zero": paired_interval(values["1", rule]-values["0", rule]),
                             "looped_minus_one": paired_interval(looped-values["1", rule])}
    return groups, comparisons


def audit(read, out):
    env = json.loads(read("protocol.json"))
    assert env["passed_preflight"] and env["device"] == "cpu" and env["threads"] == 4
    for path, sha in env["sources"].items():
        assert digest(HERE / path) == sha
    with np.load(io.BytesIO(read("test.npz"))) as test:
        x, truth = test["start"], test["truth"]
    assert np.array_equal(x, rings(SYSTEM, np.random.default_rng(TEST_SEED), 64))
    assert np.array_equal(truth, trajectory(SYSTEM, x, END))
    rows, ring_rows, endpoints = [], [], []
    seconds = 0.
    with ZipFile(G1_ARCHIVE) as g1:
        for seed in SEEDS:
            stream = hashlib.sha256()
            for batch in batches(seed):
                stream.update(batch.tobytes())
            assert stream.hexdigest() == env["streams"][str(seed)]
            for label, strength in ARMS:
                points, events, endpoint, duration = verify_and_score(read, g1, x, truth, env, seed, label, strength)
                rows.extend(points)
                ring_rows.extend(events)
                if endpoint:
                    endpoints.append(endpoint)
                seconds += duration
    out.mkdir(exist_ok=True, parents=True)
    groups, contrasts = summarize(rows)
    write_json(out / "summary.json", {"protocol": env, "fits": len(SEEDS)*len(ARMS),
               "fit_seconds": seconds, "seeds": list(SEEDS), "test_rings": 64,
               "arms": groups, "comparisons": contrasts, "g1_endpoint_checks": endpoints})
    write_csv(out / "per-seed.csv", rows)
    write_csv(out / "per-ring.csv", ring_rows)
    print(f"Verified 36 checkpoints, {len(rows)} seed/rule evaluations and {len(ring_rows)} ring horizons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="raw directory or results archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="also archive this raw directory with a hash manifest")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.evidence.is_dir():
        if args.bundle:
            files = sorted(p for p in args.evidence.rglob("*") if p.is_file())
            with ZipFile(args.bundle, "w", compression=ZIP_DEFLATED) as z:
                manifest = {}
                for p in files:
                    name = p.relative_to(args.evidence).as_posix()
                    z.write(p, name)
                    manifest[name] = digest(p)
                z.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        audit(lambda name: (args.evidence / name).read_bytes(), args.out)
    else:
        with ZipFile(args.evidence) as z:
            manifest = json.loads(z.read("manifest.json"))
            assert sorted(z.namelist()) == sorted([*manifest, "manifest.json"])
            for name, sha in manifest.items():
                assert hashlib.sha256(z.read(name)).hexdigest() == sha
            audit(z.read, args.out)


if __name__ == "__main__":
    main()
