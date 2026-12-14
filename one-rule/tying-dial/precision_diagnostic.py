"""Post hoc precision check on the frozen maze checkpoint, seed 1733, lambda=1e-4."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


STUDY = "904c5b9ffefbc53ef61d0dcb50d1b427acb20c4c"
CHECKPOINT = "3565b189b918d8121b0b070a4635b4c393381efe47088900e7d8eaaf916004cc"
SOURCE_INDEX = "11a02b74ebb8b71f4bdb58e9b23741535615dde85560452587c71213e1501cc6"
FIT = "fits/maze/1733/l3"
PANELS = {"native": (8, 9), "transfer": (128, 17)}
HERE = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def run(diagnostic_commit):
    import torch

    base = Path("/kaggle/temp/tying-dial") / STUDY
    src = base / "src"
    fit = base / "evidence" / FIT
    require(re.fullmatch("[a-f0-9]{40}", diagnostic_commit), "Pass the full diagnostic source commit.")
    require(Path("/kaggle/working").is_dir() and torch.cuda.is_available() and
            "T4" in torch.cuda.get_device_name(), "Run inference on Kaggle T4.")
    index = (src / "source-index.json").read_bytes()
    require(sha(index) == SOURCE_INDEX, "Source index differs from the registered run")
    for name, item in json.loads(index)["sources"].items():
        require(sha((src / name).read_bytes()) == item["sha256"], f"Source hash differs for {name}")
    sys.path.insert(0, str(src))
    import worker
    checkpoint = fit / "checkpoint.pt"
    require(sha(checkpoint.read_bytes()) == CHECKPOINT, "Checkpoint differs from original")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    require((saved["task"], saved["seed"], saved["recipe"], saved["source_commit"]) ==
            ("maze", 1733, "l3", STUDY), "Unexpected saved fit")
    model = worker.new_model("maze", "l3")
    model.load_state_dict(saved["state"], strict=True)
    model = model.cuda().eval()
    arrays = {}
    with torch.inference_mode():
        for tier, (count, size) in PANELS.items():
            grids, truth = worker.w1.examples("maze", 0, worker.w1.TEST_SPLIT, 0, count, size, 0)
            arrays[tier + "_truth"] = truth
            arrays[tier + "_hashes"] = np.asarray([sha(grid.tobytes()) for grid in grids])
            for dtype in ("fp16", "fp32"):
                batches = {4: [], 16: []}
                # W1 uses 8-board chunks for transfer. The native reference had 8.
                for first in range(0, count, 8):
                    grid = torch.as_tensor(grids[first:first + 8], device="cuda", dtype=torch.long)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dtype == "fp16"):
                        for loops, logits in worker.predictions(model, grid):
                            batches[loops].append(logits.float().cpu().numpy())
                for loops, chunks in batches.items():
                    arrays[f"{tier}_{dtype}_{2 * loops}"] = np.concatenate(chunks)
    raw = io.BytesIO()
    np.savez_compressed(raw, **arrays)
    script = Path(__file__).read_bytes()
    meta = dict(diagnostic_commit=diagnostic_commit, source_commit=STUDY, checkpoint_sha256=CHECKPOINT,
                source_index_sha256=sha(index), fit_sha256=sha((fit / "fit.json").read_bytes()),
                original_reference_sha256=sha((fit / "ref.npz").read_bytes()),
                script_sha256=sha(script), logits_sha256=sha(raw.getvalue()),
                device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    target = Path("/kaggle/working/tying-dial-precision.zip")
    with ZipFile(target.with_suffix(".partial"), "w", compression=ZIP_DEFLATED) as z:
        z.writestr("precision_diagnostic.py", script)
        z.writestr("metadata.json", json.dumps(meta, indent=2) + "\n")
        z.writestr("logits.npz", raw.getvalue())
    target.with_suffix(".partial").replace(target)
    print(target, sha(target.read_bytes()), flush=True)


def transfer_rows(original, seed, arm, tier="transfer"):
    payload = original.read(f"fits/maze/{seed}/{arm}/predictions.jsonl.gz")
    rows = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    return {calls: sorted((r for r in rows if r["tier"] == tier and 2 * r["loops"] == calls),
                          key=lambda r: r["item"]) for calls in (8, 32)}


def mask(row, field):
    return np.unpackbits(np.frombuffer(bytes.fromhex(row[field]), dtype=np.uint8))[:row["n"]].astype(bool)


def f1(pred, truth):
    pred = pred.reshape(len(pred), -1)
    truth = truth.reshape(len(truth), -1)
    return 2 * (pred & truth).sum(axis=1) / (pred.sum(axis=1) + truth.sum(axis=1))


def compare(a, b, truth):
    delta = np.abs(a - b)
    different = (a >= 0) != (b >= 0)
    fa, fb = f1(a >= 0, truth), f1(b >= 0, truth)
    return dict(max_abs_error=float(delta.max()), tolerance=.05 + .02 * float(np.abs(b).max()),
                sign_changes=int(different.sum()), cells=int(different.size),
                boards_with_sign_changes=int(different.reshape(len(a), -1).any(axis=1).sum()),
                boards_with_f1_changes=int(np.count_nonzero(fa != fb)),
                first_f1=float(fa.mean()), second_f1=float(fb.mean()), f1_change=float((fb - fa).mean()))


def audit(diagnostic, original):
    import audit as registered

    meta = json.loads(diagnostic.read("metadata.json"))
    raw = diagnostic.read("logits.npz")
    script = diagnostic.read("precision_diagnostic.py")
    expected = dict(source_commit=STUDY, checkpoint_sha256=CHECKPOINT, source_index_sha256=SOURCE_INDEX,
                    fit_sha256=sha(original.read(FIT + "/fit.json")),
                    original_reference_sha256=sha(original.read(FIT + "/ref.npz")),
                    script_sha256=sha(script), logits_sha256=sha(raw))
    require(all(meta[k] == v for k, v in expected.items()), "Diagnostic provenance differs")
    require(re.fullmatch("[0-9a-f]{40}", meta["diagnostic_commit"]), "Invalid diagnostic revision")
    require(script == registered.git_blob(HERE, meta["diagnostic_commit"],
            registered.BASE + "/tying-dial/precision_diagnostic.py"), "Script differs from diagnostic commit")
    index = original.read("source/source-index.json")
    require(sha(index) == SOURCE_INDEX, "Unexpected original source index")
    for name, info in json.loads(index)["sources"].items():
        archived = original.read("source/" + name)
        require(sha(archived) == info["sha256"] and
                archived == registered.git_blob(HERE, info["commit"], info["path"]), f"Source mismatch: {name}")
    require(sha(original.read(FIT + "/checkpoint.pt")) == CHECKPOINT, "Unexpected original checkpoint")
    panels = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays, np.load(
            io.BytesIO(original.read(FIT + "/ref.npz")), allow_pickle=False) as prior:
        for tier, (count, size) in PANELS.items():
            truth = arrays[tier + "_truth"]
            hashes = arrays[tier + "_hashes"]
            require(truth.shape == (count, size, size) and truth.dtype == bool, "Truth shape or dtype")
            rows = transfer_rows(original, 1733, "l3", tier)
            panels[tier] = {}
            for calls in (8, 32):
                chosen = rows[calls][:count]
                require([r["item"] for r in chosen] == list(range(count)), "Unexpected test item order")
                require(list(hashes) == [r["grid_sha256"] for r in chosen], "Test board hash differs")
                require(all(np.array_equal(y.flatten(), mask(r, "truth")) for y, r in zip(truth, chosen)),
                        "Test-board truth differs")
                a, b = [arrays[f"{tier}_{dt}_{calls}"] for dt in ("fp16", "fp32")]
                require(all(x.shape == truth.shape and x.dtype == np.float32 and np.isfinite(x).all()
                            for x in (a, b)), "Invalid diagnostic logits")
                result = compare(a, b, truth)
                original_pred = np.stack([mask(r, "pred").reshape(size, size) for r in chosen])
                result["archived_fp16_f1"] = float(f1(original_pred, truth).mean())
                result["archived_vs_rerun_fp16_sign_changes"] = int(np.count_nonzero(original_pred != (a >= 0)))
                if tier == "native":
                    old_a, old_b = [(prior["manual"], prior["fp32"]),
                                    (prior["manual32"], prior["fp32_32"])][calls == 32]
                    result["original_precision"] = compare(old_a, old_b, truth)
                    for dt, old, new in (("fp16", old_a, a), ("fp32", old_b, b)):
                        result[f"original_vs_rerun_{dt}_max_abs"] = float(np.abs(old - new).max())
                        result[f"original_vs_rerun_{dt}_sign_changes"] = int(((old >= 0) != (new >= 0)).sum())
                panels[tier][str(calls)] = result
    # Recreate the original ratio series from the registered item rows. Substitute
    # only this seed's transfer FP32 scores, retaining the published FP16 series.
    ratios = {}
    for arm in registered.ARMS:
        points = []
        for seed in registered.SEEDS:
            means = []
            for rows in transfer_rows(original, seed, arm).values():
                truth = np.stack([mask(r, "truth") for r in rows])
                pred = np.stack([mask(r, "pred") for r in rows])
                means.append(float(f1(pred, truth).mean()))
            points.append(dict(seed=seed, mean=means[1] / means[0] if means[0] else None))
        ratios[arm] = {"retention": {"per_seed": points}}
    def sensitivity():
        values = [v["mean"] for v in ratios["l3"]["retention"]["per_seed"]]
        return dict(arm_retention=registered.estimate(values), shape=registered.shape(ratios))
    original_result = sensitivity()
    scores = panels["transfer"]
    new_ratio = scores["32"]["second_f1"] / scores["8"]["second_f1"]
    ratios["l3"]["retention"]["per_seed"][registered.SEEDS.index(1733)]["mean"] = new_ratio
    return dict(source_commit=STUDY, diagnostic_commit=meta["diagnostic_commit"],
                checkpoint_sha256=CHECKPOINT, panels=panels, original=original_result,
                replacement_seed_ratio=new_ratio, fp32_for_one_seed=sensitivity())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("run").add_argument("--diagnostic-commit", required=True)
    audit_parser = modes.add_parser("audit")
    audit_parser.add_argument("diagnostic", type=Path)
    audit_parser.add_argument("original", type=Path)
    audit_parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.diagnostic_commit)
    else:
        with ZipFile(args.diagnostic) as diag, ZipFile(args.original) as original:
            result = json.dumps(audit(diag, original), indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(result)
        else:
            print(result, end="")
