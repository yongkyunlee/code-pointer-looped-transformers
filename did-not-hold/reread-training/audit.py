"""Package completed runs, audit seed pairing and compute the registered estimates."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from run import RAW, check_native, dump, git, measure
from study import (ARMS, BATCH, END, HERE, NATIVE, SEEDS, TASKS, UPDATES, Model, life,
                   test_panel, training_data)

ARCHIVE = HERE / "reread-training-results.zip"
T975 = 3.182446305
FILES = ("weights.pt", "training.npy", "fit.json", "evidence.npz", "measured.json")
SCORES = {"rule110": "mean_first_wrong_capped_at_72", "life": "exact_board_fraction_at_32",
          "maze": "mean_path_f1_at_16"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack():
    tmp = ARCHIVE.with_suffix(".tmp")
    hashes = {}
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        def add(name, data):
            hashes[name] = sha(data)
            archive.writestr(name, data)
        for task in TASKS:
            x, y = test_panel(task)
            panel = dict(x=x, truth=y)
            if task == "maze":
                panel["native_x"], panel["native_truth"] = test_panel(task, native_maze=True)
            stream = io.BytesIO()
            np.savez_compressed(stream, **panel)
            add(f"test/{task}.npz", stream.getvalue())
            for seed in SEEDS:
                for arm in ARMS:
                    folder = f"{task}-{seed}-{arm}"
                    for file in FILES:
                        add(f"{folder}/{file}", (RAW / folder / file).read_bytes())
        archive.writestr("manifest.json", json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    tmp.replace(ARCHIVE)


def outcomes(pred, truth):
    """Return exact match and positive-cell F1 for each depth and item."""
    assert pred.shape == truth.shape
    areas = tuple(range(2, pred.ndim))
    exact = np.all(pred == truth, axis=areas)
    overlap = (pred & truth).sum(axis=areas)
    mass = pred.sum(axis=areas) + truth.sum(axis=areas)
    f1 = np.divide(2 * overlap, mass, out=np.ones_like(mass, dtype=float), where=mass != 0)
    return exact, f1


def scores(task, data, panel, arm):
    x, truth = panel["x"], panel["truth"].astype(bool)
    n = len(x)
    donor = np.arange(n) ^ 1
    assert np.all(np.any((x != x[donor]).reshape(n, -1), axis=1))
    clean, wipe, ds = data["clean"], data["wipe"], data["distance"].astype(float)
    assert clean.dtype == wipe.dtype == bool and ds.shape == (END[task], n)
    assert np.isfinite(ds).all() and np.all(ds >= 0) and np.all(ds[0] > 0)
    assert np.max(np.abs(ds[0] / data["state_norm"] - .001)) < .000001
    assert np.array_equal(wipe[0], clean[7, donor])
    if arm == "carry-only":
        assert np.array_equal(wipe, clean[7:, donor])
    exact, f1 = outcomes(clean, truth)
    recovered, _ = outcomes(wipe, truth[7:])
    factors = ds / ds[0]
    # One exact zero makes the product, hence the geometric mean, exactly zero.
    with np.errstate(divide="ignore"):
        gm = np.exp(np.log(factors).mean(axis=1))
    assert gm[0] == 1
    last_correct = int(exact[-1].sum())
    rec = dict(clean_exact_count=exact.sum(axis=1).tolist(),
               clean_positive_f1=f1.mean(axis=1).tolist(), growth_curve=gm.tolist(),
               zero_growth_items=(ds == 0).sum(axis=1).tolist(),
               wiped_exact_count_from_8=recovered.sum(axis=1).tolist(),
               wiped_exact_fraction=float(recovered[-1].mean()),
               ever_exact_after_8_count=int(recovered[1:].any(axis=0).sum()),
               regained_after_incorrect_wipe_count=int((~recovered[0] & recovered[1:].any(axis=0)).sum()),
               recovered_and_clean_exact_count=int((exact[-1] & recovered[-1]).sum()),
               clean_endpoint_correct_denominator=last_correct,
               growth_factor=float(gm[-1]))
    rec["recovery_given_clean_correct"] = (rec["recovered_and_clean_exact_count"] / last_correct
                                           if last_correct else None)
    if task == "rule110":
        failed = (~exact).any(axis=0)
        first = (~exact).argmax(axis=0) + 1
        rec.update(first_wrong=[int(t) if hit else None for hit, t in zip(failed, first, strict=True)],
                   censored=int((~failed).sum()), extrapolation=float(np.where(failed, first, END[task]).mean()))
    elif task == "life":
        rec["extrapolation"] = float(exact[-1].mean())
    else:
        ex, nf1 = outcomes(data["native"][None], panel["native_truth"][-1:].astype(bool))
        rec.update(native_9x9_at_4=dict(exact=int(ex.sum()), path_f1=float(nf1.mean())),
                   extrapolation=float(f1[-1].mean()))
    return rec


def paired(records, key):
    vals = {a: np.array([records[str(s)][a][key] for s in SEEDS]) for a in ARMS}
    diffs = vals["re-read"] - vals["carry-only"]
    mean = diffs.mean()
    error = T975 * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return dict(arm_means={a: float(v.mean()) for a, v in vals.items()},
                differences=diffs.tolist(), mean=float(mean), ci95=[float(mean-error), float(mean+error)])


def verify_fit(archive, prefix, task, arm, seed, panel, stream, replay):
    def read(name):
        return archive.read(prefix + "/" + name)
    fit = json.loads(read("fit.json"))
    measured = json.loads(read("measured.json"))
    assert (fit["task"], fit["arm"], fit["seed"]) == (task, arm, seed)
    assert (fit["updates"], fit["batch"], fit["device"], fit["dtype"]) == (UPDATES[task], BATCH, "cpu", "torch.float32")
    assert fit["source"] == git("log", "-1", "--format=%H", "--", "run.py", "study.py")
    assert fit["preregistration"] == git("log", "-1", "--format=%H", "--", "PREREGISTRATION.md")
    assert (fit["inputs_sha256"], fit["targets_sha256"]) == stream
    assert measured["test_inputs_sha256"] == sha(panel["x"].tobytes())
    weights, training, evidence = read("weights.pt"), read("training.npy"), read("evidence.npz")
    assert [sha(weights), sha(training), sha(evidence)] == [
        fit["weights_sha256"], fit["training_sha256"], measured["sha256"]]
    log = np.load(io.BytesIO(training), allow_pickle=False)
    assert log.shape == (UPDATES[task], 3) and np.isfinite(log).all()
    peak = .001 if task == "maze" else .002
    assert np.allclose(log[:, 2], peak * (.1 + .45 * (1 + np.cos(np.linspace(0, np.pi, len(log))))),
                       atol=1e-15, rtol=0)
    torch.manual_seed(seed)
    model = Model(task, arm)
    assert life.weights_hash(model) == fit["initial_sha256"]
    assert sum(p.numel() for p in model.parameters()) == fit["parameters"]
    model.load_state_dict(torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu"))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with np.load(io.BytesIO(evidence), allow_pickle=False) as data:
        result = scores(task, data, panel, arm)
        if replay:
            model.eval()
            check_native(model, panel["x"])
            for name, actual in measure(model, panel["x"]).items():
                assert np.array_equal(data[name], actual), (prefix, name)
            if task == "maze":
                with torch.inference_mode():
                    native = np.concatenate([(model(batch)[-1] >= 0).numpy()
                                             for batch in torch.from_numpy(panel["native_x"]).split(4)])
                assert np.array_equal(native, data["native"])
    result.update(fit=fit, measurement=measured, final_training_loss=float(log[-1, 0]))
    return result


def audit(archive, replay):
    hashes = json.loads(archive.read("manifest.json"))
    assert set(archive.namelist()) == set(hashes) | {"manifest.json"}
    assert len(archive.namelist()) == len(hashes) + 1 == len(TASKS) * (len(SEEDS) * len(ARMS) * len(FILES) + 1) + 1
    for name, expected in hashes.items():
        assert sha(archive.read(name)) == expected, name
    base = "cc74dca7a1050cc198e6249662940867c6cbb35d"
    original = ("dynamics-classes/dynamics.py", "life-regular-budget/train.py", "life-regular-budget/design.py",
                "life-loop/measure.py", "maze/data.py", "maze/train.py", "growth-and-break/measure.py")
    sources = {}
    for relative in original:
        path = HERE.parent / relative
        tracked = git("rev-parse", f"{base}:experiments/loop-transformer/{relative}")
        assert git("hash-object", str(path)) == tracked
        sources[relative] = sha(path.read_bytes())
    report = dict(base_revision=base, source_sha256=sources, seeds=list(SEEDS), interval="paired Student t, df=3, conditional on fixed test items",
                  difference="re-read minus carry-only", archive_sha256=sha(ARCHIVE.read_bytes()), tasks={})
    for task in TASKS:
        records = {}
        with np.load(io.BytesIO(archive.read(f"test/{task}.npz")), allow_pickle=False) as store:
            panel = {k: store[k] for k in store.files}
        x, truth = test_panel(task)
        assert np.array_equal(panel["x"], x) and np.array_equal(panel["truth"], truth)
        if task == "maze":
            x9, truth9 = test_panel(task, native_maze=True)
            assert np.array_equal(panel["native_x"], x9) and np.array_equal(panel["native_truth"], truth9)
        for seed in SEEDS:
            input_hash, target_hash = hashlib.sha256(), hashlib.sha256()
            for inp, y in training_data(task, seed):
                input_hash.update(inp.tobytes())
                target_hash.update(y.tobytes())
            stream = input_hash.hexdigest(), target_hash.hexdigest()
            pair = {a: verify_fit(archive, f"{task}-{seed}-{a}", task, a, seed, panel, stream, replay)
                    for a in ARMS}
            for key in ("initial_sha256", "parameters", "inputs_sha256", "targets_sha256", "updates"):
                assert pair["carry-only"]["fit"][key] == pair["re-read"]["fit"][key]
            records[str(seed)] = pair
            print("Verified", task, seed, flush=True)
        report["tasks"][task] = dict(items=len(x), final_step=END[task], training_depth=NATIVE[task],
                                      extrapolation_measure=SCORES[task], fits=records,
                                      paired={k: paired(records, k) for k in
                                              ("growth_factor", "wiped_exact_fraction", "extrapolation")})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true", help="Package the completed local raw directory first")
    p.add_argument("--replay", action="store_true", help="Re-evaluate every archived checkpoint")
    p.add_argument("--output", type=Path, default=HERE / "summary.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.pack:
        pack()
    with ZipFile(ARCHIVE) as archive:
        dump(args.output, audit(archive, args.replay))
