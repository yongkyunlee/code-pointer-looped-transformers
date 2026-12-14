"""Verify repeat-control on the CPU and rebuild the estimates from individual predictions."""

import argparse
import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from control_data import T4_RESULTS, T4_SOURCE, verify_controls


HERE = Path(__file__).resolve().parent
BASE = "experiments/loop-transformer"
W1_RESULTS = "43d105b212009378c15bda583c2eee5cd2f2e99c"
W1_SOURCE = "752bdcd26d75106b7a825517a8145837b3520f91"
MAZE_SOURCE = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
RECIPE_SOURCE = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"
SEEDS = tuple(range(1729, 1737))
TASKS = ("maze", "carry")
ARMS = ("trained_middle", "tied", "regular_middle", "regular_last")
CONTROL = {"tied": "tied", "regular_middle": "regular", "regular_last": "regular"}
COMMON_FILES = {"checkpoint.pt", "fit.json", "predictions.jsonl.gz", "ref.npz"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git_blob(repo, rev, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{path}"])


def load_module(path):
    spec = importlib.util.spec_from_file_location("repeat_control_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source_specs(revision):
    sources = {}
    for commit, study, names in (
        (revision, "repeat-control", ("run.py", "worker.py", "control_data.py", "PREREGISTRATION.md")),
        (T4_SOURCE, "tying-dial", ("worker.py",)),
        (W1_SOURCE, "recipe-robustness", ("run.py", "worker.py", "carry.py", "carry_model.py")),
        (MAZE_SOURCE, "maze", ("data.py", "train.py")),
        (RECIPE_SOURCE, "maze-recipes", ("fit_recipe.py",)),
    ):
        for name in names:
            alias = name
            if study == "tying-dial":
                alias = "t4_" + name
            if study == "recipe-robustness" and name in ("run.py", "worker.py"):
                alias = "w1_" + name
            sources[alias] = (commit, f"{BASE}/{study}/{name}")
    return sources


def audit_sources(z, repository, folder, revision, w1):
    index = json.loads(z.read("source/source-index.json"))
    specs = source_specs(revision)
    require(index["source_commit"] == revision and index["sources"].keys() == specs.keys(),
            "The declared programs or source revision differ")
    for alias, (rev, path) in specs.items():
        payload = z.read(f"source/{alias}")
        require(index["sources"][alias] == dict(commit=rev, path=path, sha256=w1.sha(payload))
                and git_blob(repository, rev, path) == payload, f"Git source mismatch: {alias}")
        if alias in ("data.py", "carry.py"):
            (folder / alias).write_bytes(payload)
    return load_module(folder / "data.py").batch, load_module(folder / "carry.py").generate


def order(arm, calls):
    extra = (calls - 8) // 2
    if arm == "trained_middle":
        return [1, 2] + [3, 4] * (2 + extra) + [5, 6]
    if arm == "regular_middle":
        return [1, 2] + [3, 4] * (1 + extra) + [5, 6, 7, 8]
    if arm == "regular_last":
        return [1, 2, 3, 4, 5, 6] + [7, 8] * (1 + extra)
    return [1, 2] * (calls // 2)


def verify_fit(z, manifest, t4, task, seed, arm, original):
    prefix = f"fits/{task}/{seed}/{arm}/"
    names = COMMON_FILES | ({"steps.csv.gz"} if arm == "trained_middle" else set())
    hashes = {name: manifest["sha256"][prefix + name] for name in names}
    meta, seal = (json.loads(z.read(prefix + name)) for name in ("fit.json", "completed.json"))
    identity = dict(task=task, seed=seed, recipe=arm, source_commit=manifest["source_commit"])
    require(all(meta[k] == seal[k] == v for k, v in identity.items()), f"Wrong fit identity: {prefix}")
    require(seal["sha256"] == hashes and meta["checkpoint_sha256"] == hashes["checkpoint.pt"],
            f"Wrong fit receipt or checkpoint digest: {prefix}")
    blocks = 6 if arm == "trained_middle" else 2 if arm == "tied" else 8
    width = t4.w1.SETTINGS[task][1]
    params = 7 * width + 1 + blocks * (8 * width ** 2 + 11 * width + (136 if task == "maze" else 8))
    kind = {"tied": "tied", "trained_middle": "trained_middle"}.get(arm, "untied")
    require(meta["width"] == width and meta["kind"] == kind and meta["native_blocks"] == 8
            and meta["params"] == params and meta["block_order"] == {str(c): order(arm, c) for c in (8, 32)},
            f"Incorrect architecture or repetition rule: {prefix}")
    require("T4" in meta["device"] and "fp16" in meta["training_dtype"] and meta["eval_dtype"] == "fp16 autocast",
            f"Unexpected precision or GPU: {prefix}")
    require(len(meta["initial"]) == 4 and all(t4.w1.DIGEST.fullmatch(x) for x in meta["initial"]),
            f"Bad initialization hashes: {prefix}")

    ckpt = z.read(prefix + "checkpoint.pt")
    origin = meta["checkpoint_source_commit"]
    recipe = meta["checkpoint_recipe"]
    if arm == "trained_middle":
        require(recipe == arm and origin == identity["source_commit"], "New checkpoint provenance differs")
        with ZipFile(io.BytesIO(ckpt)) as checkpoint:
            [member] = [name for name in checkpoint.namelist() if name.endswith("/data.pkl")]
            saved = t4.CheckpointReader(checkpoint, member[:-len("data.pkl")]).load()
        expected = dict(identity, kind=kind, width=width, depth=8)
        require(all(saved[k] == v for k, v in expected.items()), f"Embedded checkpoint differs: {prefix}")
        state = saved["state"]
        block_ids = {k.split(".")[1] for k in state if k.startswith("blocks.")}
        require(block_ids == set(map(str, range(blocks))) and sum(v.size for v in state.values()) == params,
                f"Wrong saved block count or weight count: {prefix}")
    else:
        require(recipe == CONTROL[arm] and origin == T4_SOURCE, f"Wrong reused checkpoint origin: {prefix}")
        t4_prefix = f"fits/{task}/{seed}/{recipe}/"
        prior = json.loads(original.read(t4_prefix + "fit.json"))
        require(ckpt == original.read(t4_prefix + "checkpoint.pt")
                and prior["checkpoint_sha256"] == hashes["checkpoint.pt"] and prior["initial"] == meta["initial"],
                f"Reused model differs from T4: {prefix}")
    proof = t4.precision(z.read(prefix + "ref.npz"), task, meta["ref"])
    return meta, proof


def masks(payload, loops):
    with gzip.open(io.BytesIO(payload), "rt", encoding="utf-8") as stream:
        return {(r["tier"], r["loops"], r["item"]): r["pred"]
                for r in map(json.loads, stream) if r["loops"] in loops}


def compare_masks(current, historical, task, seed, arm, tiers):
    exits = (4,) if arm == "regular_middle" else (4, 16)
    a, b = masks(current, exits), masks(historical, exits)
    require(a.keys() == b.keys(), "Unmatched current and original test items")
    comparisons = []
    for tier in tiers:
        for loops in exits:
            keys = [(tier, loops, i) for i in range(128)]
            changed = [key[2] for key in keys if a[key] != b[key]]
            comparisons.append(dict(task=task, seed=seed, recipe=arm, tier=tier, calls=2 * loops,
                                    items=len(keys), differing_items=changed))
    return comparisons


def summarize_panel(raw, task, tier, t4):
    arms = {}
    changes = {}
    for arm in ARMS:
        def items(loops, metric):
            return np.stack([raw[task, seed, arm][tier, loops][metric] for seed in SEEDS])

        a, b = items(4, "quality"), items(16, "quality")
        estimates = {}
        for name, values in (("score8", a), ("score32", b), ("change", b - a)):
            estimates[name] = t4.statistics(values, task)
        changes[arm] = estimates["change"]
        estimates["retention"] = tuple(t4.ratio(n, d) for n, d in zip(estimates["score32"], estimates["score8"]))
        if tier == "large":
            e8, e32 = items(4, "exact"), items(16, "exact")
            measures = {"exact8": e8, "exact32": e32, "newly_exact": (1 - e8) * e32,
                        "lost_exact": e8 * (1 - e32)}
            if task == "carry":
                measures.update(far_pair8=items(4, "far_pair"), far_pair32=items(16, "far_pair"))
            estimates.update({name: t4.statistics(values, task) for name, values in measures.items()})
        arms[arm] = {key: t4.interval(*v) for key, v in estimates.items()}
    contrasts = {control: t4.interval(*(x - y for x, y in zip(changes["trained_middle"], changes[control])))
                 for control in CONTROL}
    return dict(arms=arms, repeat_minus=contrasts)


def decision(interval):
    if interval["lo"] >= -.05 and interval["hi"] <= .10:
        return "training to repeat closes the gap"
    if interval["hi"] < -.05:
        return "gap remains"
    return "unresolved"


def audit(archive, original_path, repo, expect, replay):
    controls = verify_controls(original_path, repo=repo)
    with TemporaryDirectory(prefix="repeat-control-audit-") as tmp, ZipFile(archive) as z, ZipFile(original_path) as orig:
        folder = Path(tmp)
        # These historical scorers verify data generators, checkpoint structures, and
        # produce the same board/carry-pair bootstrap draws used in T4.
        for name, rev, study in (("t4", T4_RESULTS, "tying-dial"), ("w1", W1_RESULTS, "recipe-robustness")):
            (folder / f"{name}.py").write_bytes(git_blob(repo, rev, f"{BASE}/{study}/audit.py"))
        t4, w1 = load_module(folder / "t4.py"), load_module(folder / "w1.py")
        t4.w1, w1.EXITS = w1, (4, 16)
        manifest, slim = t4.verify_archive(z)
        rev = manifest["source_commit"]
        require(slim is None and re.fullmatch(r"[0-9a-f]{40}", rev) and expect in (None, rev),
                "Expected a full archive at the requested source commit")
        require(json.loads(z.read("controls.json")) == controls, "Kaggle and local T4 control receipts differ")
        rt = json.loads(z.read("runtime.json"))
        require(rt["source_commit"] == rev and rt["tasks"] == list(TASKS) and rt["seeds"] == list(SEEDS)
                and set(rt["recipes"]) == set(ARMS) and len(rt["gpus"]) == 2 and all("T4" in n for n in rt["gpus"])
                and rt["internet_probe"].startswith("https://") and rt["finished_utc"], "Unexpected runtime")
        paths = set()
        for task in TASKS:
            for seed in SEEDS:
                for arm in ARMS:
                    names = COMMON_FILES | {"completed.json"}
                    if arm == "trained_middle":
                        names.add("steps.csv.gz")
                    paths.update(f"fits/{task}/{seed}/{arm}/{k}" for k in names)
        require(paths == {p for p in manifest["sha256"] if p.startswith("fits/")}, "Incorrect set of fit members")
        generators = audit_sources(z, repo, folder, rev, w1)
        fixtures, long_ids = w1.fixtures(generators)
        raw, fits, comparisons, failures = {}, [], [], []
        historical, historical_receipt = t4.w1_receipts(repo)
        with historical:
            prior_manifest = json.loads(historical.read("manifest.json"))
            for task in TASKS:
                for seed in SEEDS:
                    trained_fit = None
                    historical_preds = {}
                    for arm in ARMS:
                        meta, proof = verify_fit(z, manifest, t4, task, seed, arm, orig)
                        prefix = f"fits/{task}/{seed}/{arm}/"
                        current = z.read(prefix + "predictions.jsonl.gz")
                        raw[task, seed, arm] = w1.prediction_metrics(current, task, arm, fixtures, long_ids)
                        fit = {k: meta[k] for k in ("task", "seed", "recipe", "params", "kind", "initial",
                                                     "checkpoint_recipe", "checkpoint_sha256", "checkpoint_source_commit")}
                        fit["ref"] = proof
                        if arm == "trained_middle":
                            steps, counts = w1.update_rows(z.read(prefix + "steps.csv.gz"), task, "fixed4", seed)
                            require(all(meta[k] == v for k, v in counts.items()), "Wrong training budget")
                            w1.verify_stream(task, seed, steps, meta, generators, replay)
                            historical_receipt["receipts"] += t4.check_w1_pairing(
                                historical, prior_manifest, task, seed, meta, steps)
                            fit.update(counts, grids_sha256=meta["grids_sha256"], labels_sha256=meta["labels_sha256"])
                            trained_fit = fit
                        else:
                            source_prefix = f"fits/{task}/{seed}/{CONTROL[arm]}/"
                            source = json.loads(orig.read(source_prefix + "fit.json"))
                            require(all(source[k] == trained_fit[k] for k in ("initial", "grids_sha256", "labels_sha256")),
                                    "New training stream or initialization differs from T4")
                            prior_steps, _ = w1.update_rows(orig.read(source_prefix + "steps.csv.gz"),
                                                            task, "fixed4", seed)
                            require(steps == prior_steps, "Training batch order differs from T4")
                            if CONTROL[arm] not in historical_preds:
                                historical_preds[CONTROL[arm]] = orig.read(source_prefix + "predictions.jsonl.gz")
                            comparisons += compare_masks(current, historical_preds[CONTROL[arm]], task, seed, arm, w1.TIERS)
                        failures.extend(dict(task=task, seed=seed, recipe=arm, calls=int(c))
                                        for c, row in proof.items() if not row["passed"])
                        fits.append(fit)
                    print("Verified", task, seed, flush=True)
        require(len({f["checkpoint_sha256"] for f in fits}) == 3 * len(SEEDS) * len(TASKS),
                "Unexpected number of distinct final checkpoints")
        panels = {task: {tier: summarize_panel(raw, task, tier, t4) for tier in w1.TIERS} for task in TASKS}
        interval = panels["maze"]["transfer"]["repeat_minus"]["tied"]
        mismatches = [row for row in comparisons if row["differing_items"]]
        return dict(source_commit=rev, archive_sha256=w1.file_sha(archive), runtime=rt, seeds=SEEDS, test_items=w1.N,
                    bootstrap_resamples=w1.REP, t4_controls=controls, w1_pairing=historical_receipt,
                    training_data_replay="all" if replay else "first and last batch of each training seed and task",
                    precision_failures=failures, t4_prediction_differences=mismatches, t4_mask_checks=comparisons,
                    comparison_complete=not (failures or mismatches), decision=decision(interval),
                    panels=panels, fits=fits)


def export_seeds(result, path):
    fields = ["task", "tier", "recipe", "estimand", "metric", "seed", "value", "ci95_low", "ci95_high",
              "undefined_bootstrap_draws"]
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for task, panels in result["panels"].items():
            for tier, panel in panels.items():
                estimates = [(arm, "arm", key, est) for arm, measures in panel["arms"].items()
                             for key, est in measures.items()]
                estimates.extend((control, "trained_middle_minus_control", "change", est)
                                 for control, est in panel["repeat_minus"].items())
                for arm, estimand, metric, estimate in estimates:
                    for s in estimate["per_seed"]:
                        writer.writerow((task, tier, arm, estimand, metric, s["seed"], s["mean"], s["lo"], s["hi"],
                                         s.get("undefined_draws", 0)))
    temporary.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--t4", type=Path, default=HERE.parent / "tying-dial/tying-dial-results.zip")
    p.add_argument("--repo", type=Path, default=HERE)
    p.add_argument("--expect-commit")
    p.add_argument("--replay-training-data", action="store_true", help="Replay every training batch.")
    p.add_argument("--out", type=Path, default=Path("summary.json"))
    a = p.parse_args()
    if a.out.name == "per-seed.csv":
        p.error("Choose a JSON path distinct from per-seed.csv.")
    result = audit(a.archive, a.t4, a.repo, a.expect_commit, a.replay_training_data)
    temporary = a.out.with_suffix(a.out.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(a.out)
    export_seeds(result, a.out.with_name("per-seed.csv"))
    print(result["decision"], "verified" if result["comparison_complete"] else "unverified", flush=True)
