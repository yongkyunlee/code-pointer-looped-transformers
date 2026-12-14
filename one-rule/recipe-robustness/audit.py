"""Recompute the registered W1 study from the original or checkpoint-slim ZIP.

Requires NumPy and a local Git repository containing the recorded commits.
No PyTorch, model execution or network connection is used. Pass --replay-training-data
to also regenerate every training input. By default the first and last batches of
each seed are regenerated, and every minibatch's hashes are compared across arms.
"""
import argparse
import base64
import csv
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import pickletools
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = "experiments/loop-transformer"
MAZE_COMMIT = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
RECIPE_COMMIT = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"
SEEDS = tuple(range(1729, 1741))
ARMS = ("fixed4", "fixed5", "random_all", "regular8", "regular32")
TASKS = ("maze", "carry")
TIERS = ("native", "transfer", "large")
SETTINGS = {"maze": (3600, 48), "carry": (1400, 32)}
SIZES = {"maze": (9, 17, 25), "carry": (8, 24, 24)}
REFERENCE = {"fixed4": 4, "fixed5": 5, "random_all": 4, "regular8": 4, "regular32": 16}
KINDS = {"regular8": "untied", "regular32": "deep"}
EXITS = (4, 5, 8, 16)
PAIRS = ((4, 5), (4, 8), (8, 16), (4, 16))
N = 128
BATCH = 32
SPLIT = "recipe-robustness-test"
T975_DF11 = 2.200985160082949
REP = 2000
FIT_FILES = ("checkpoint.pt", "ref.npz", "steps.csv.gz", "fit.json", "predictions.jsonl.gz")
DIGEST = re.compile("[0-9a-f]{64}")
TRAIN_HASHES = {
    1729: "2c241e85b1e033e2b3b08faa2de5f5b34bbc38828d2dc727058dd23224fad88e",
    1730: "c9a344f7f0452af24100c08db0b657251208401e615de81f2e0a41a913051368",
    1731: "b0c4962bfbcbd8a121499664ab4057771f04c4ca4b23fccb7c3facd224445c87",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for piece in iter(lambda: source.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def read_json(archive, path):
    return json.loads(archive.read(path))


def output_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_manifest(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), "Duplicate ZIP members")
    manifest = read_json(archive, "manifest.json")
    hashes = manifest["sha256"]
    slim = read_json(archive, "slim.json") if "slim.json" in names else None
    expected = set(hashes) | {"manifest.json"}
    if slim is not None:
        omitted = {p: h for p, h in hashes.items() if p.endswith("/checkpoint.pt")}
        require(slim["omitted"] == omitted and len(omitted) == 120, "Incorrect slim omissions")
        require(DIGEST.fullmatch(slim["original_zip_sha256"]), "Invalid original ZIP SHA")
        expected = (expected - set(omitted)) | {"slim.json"}
    require(set(names) == expected, "Archive differs from full manifest or slim omission list")
    for name, digest in hashes.items():
        require(DIGEST.fullmatch(digest), f"Invalid digest for {name}")
        if name in expected:
            require(sha(archive.read(name)) == digest, f"Content checksum differs: {name}")
    return manifest, slim


def verify_source(archive, revision, repository, destination):
    index = read_json(archive, "source/source-index.json")
    require(index["source_commit"] == revision, "Source index pin differs")
    specs = {name: (revision, "recipe-robustness") for name in
             ("worker.py", "PREREGISTRATION.md", "carry.py", "carry_model.py", "run.py")}
    specs.update({"data.py": (MAZE_COMMIT, "maze"), "train.py": (MAZE_COMMIT, "maze"),
                  "fit_recipe.py": (RECIPE_COMMIT, "maze-recipes")})
    require(set(index["sources"]) == set(specs), "Missing or extra executed sources")
    for name, (rev, directory) in specs.items():
        path = f"{BASE}/{directory}/{name}"
        payload = archive.read("source/" + name)
        require(index["sources"][name] == dict(commit=rev, path=path, sha256=sha(payload)),
                f"Source metadata differs for {name}")
        git_blob = subprocess.check_output(["git", "-C", str(repository), "show", f"{rev}:{path}"])
        require(git_blob == payload, f"Archive source differs from Git for {name}")
        if name in ("carry.py", "data.py"):
            (destination / name).write_bytes(payload)

    def module(name):
        spec = importlib.util.spec_from_file_location(f"w1_audit_{name}", destination / f"{name}.py")
        result = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = result
        spec.loader.exec_module(result)
        return result

    return module("data").batch, module("carry").generate


def generate(task, generators, seed, split, start, count, size, chain):
    maze, carry = generators
    if task == "maze":
        return maze(size, split, start, count, seed)
    return carry(seed, split, start, count, size, chain)


def fixtures(generators):
    result = {}
    for task in TASKS:
        for i, tier in enumerate(TIERS):
            size = SIZES[task][i]
            chain = (4, 4, 12)[i] if task == "carry" else 0
            x, y = generate(task, generators, 0, SPLIT, 0, N, size, chain)
            result[task, tier] = dict(input_hash=[sha(g.tobytes()) for g in x], truth=y.reshape(N, -1))
            if task == "carry":
                forced = np.flatnonzero(np.all(x[:, :2] == 3, axis=1))
                require(np.all(y[forced, 0] == 0) and np.all(y[forced, 1] == 1),
                        "Invalid sum labels for repeated low-order 11 columns")
                result[task, tier]["prefix_11_11"] = set(forced.tolist())
                far = []
                for k in range(0, N, 2):
                    src = np.flatnonzero(x[k] != x[k + 1])
                    changed = np.flatnonzero(y[k] != y[k + 1])
                    require(len(src) == 1 and {int(x[k, src[0]]), int(x[k + 1, src[0]])} == {0, 3}
                            and len(changed) and changed[-1] == src[0] + chain, "Invalid carry pair witness")
                    far.extend([int(changed[-1])] * 2)
                result[task, tier]["far"] = far
    lengths = result["maze", "large"]["truth"].sum(axis=1)
    long_ids = sorted(range(N), key=lambda i: (-int(lengths[i]), i))[:N // 2]
    return result, long_ids


def checkpoint_fields(payload):
    # torch.save puts plain scalar identifiers before the tensor state. Read that
    # prefix without executing pickle bytecode or materializing tensor weights.
    with ZipFile(io.BytesIO(payload)) as archive:
        [path] = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        values = []
        for op, arg, _ in pickletools.genops(archive.read(path)):
            if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BININT", "BININT1", "BININT2"):
                if arg == "state":
                    break
                values.append(arg)
        require(len(values) % 2 == 0, "Inconsistent checkpoint metadata")
        return dict(zip(values[::2], values[1::2]))


def expected_depths(task, recipe, seed):
    steps, _ = SETTINGS[task]
    if recipe != "random_all":
        return [REFERENCE[recipe]] * steps
    depths = list(range(2, 9)) * (steps // 7)
    if task == "maze":
        rng = random.Random(f"maze-recipes/v1/{seed}/8")
        lower = rng.randint(2, 4)
        depths.extend((lower, 10 - lower))
    else:
        rng = random.Random(f"recipe-robustness/carry/{seed}")
    rng.shuffle(depths)
    require(len(depths) == steps and sum(depths) == 5 * steps, "Registration schedule differs")
    return depths


def update_rows(payload, task, recipe, seed):
    depths = expected_depths(task, recipe, seed)
    hashes = []
    totals = dict(steps=0, examples=0, forward_blocks=0, backward_blocks=0, head_calls=0, skipped=0)
    source = io.StringIO(gzip.decompress(payload).decode("utf-8"))
    for step, row in enumerate(csv.DictReader(source), 1):
        require(step <= len(depths), "Extra update")
        loops = depths[step - 1]
        heads = loops if recipe == "random_all" else 1
        expected = dict(step=step, loops=loops, examples=BATCH, forward_blocks=2 * loops,
                        backward_blocks=2 * loops, head_calls=heads)
        require(all(int(row[k]) == v for k, v in expected.items()), f"Incorrect update {step}")
        skipped = int(row["skipped"])
        require(skipped in (0, 1), "Invalid AMP skip")
        h = (row["grids_sha256"], row["labels_sha256"])
        require(all(DIGEST.fullmatch(s) for s in h), "Invalid update stream digests")
        hashes.append(h)
        totals["steps"] += 1
        for key in ("examples", "forward_blocks", "backward_blocks", "head_calls"):
            totals[key] += expected[key]
        totals["skipped"] += skipped
    require(totals["steps"] == len(depths) and totals["skipped"] < len(depths), "Incomplete optimizer schedule")
    return hashes, totals


def verify_stream(task, seed, streams, meta, generators, replay):
    inputs, labels = hashlib.sha256(), hashlib.sha256()
    steps = len(streams)
    size = 9 if task == "maze" else 8
    for i in (range(steps) if replay else (0, steps - 1)):
        x, y = generate(task, generators, seed, "train", i * BATCH, BATCH, size, 0)
        b, t = x.tobytes(), y.tobytes()
        require((sha(b), sha(t)) == streams[i], f"Training content mismatch: {task} {seed} update {i+1}")
        inputs.update(b)
        labels.update(t)
    if replay:
        require((inputs.hexdigest(), labels.hexdigest()) == (meta["grids_sha256"], meta["labels_sha256"]),
                "Replayed concatenated training hashes differ")
    if task == "maze" and seed in TRAIN_HASHES:
        require(meta["grids_sha256"] == TRAIN_HASHES[seed], "Wave 1 maze stream differs")


def reference(payload, task, recipe, meta):
    with np.load(io.BytesIO(payload), allow_pickle=False) as values:
        require(set(values.files) == {"amp", "manual", "fp32"}, "Missing reference logits")
        a, m, f = (values[name] for name in ("amp", "manual", "fp32"))
    shape = (8, 9, 9) if task == "maze" else (8, 9)
    require(all(x.shape == shape and np.isfinite(x).all() for x in (a, m, f)), "Invalid reference logits")
    require(np.array_equal(a, m), "Native and explicit FP16 paths differ")
    error = float(np.max(np.abs(m - f)))
    bound = 0.05 + 0.02 * float(np.max(np.abs(f)))
    agreement = float(np.mean((m >= 0) == (f >= 0)))
    require(error <= bound and agreement >= 0.98, "Precision threshold failed")
    computed = dict(loops=REFERENCE[recipe], examples=8, max_abs_error=error,
                    tolerance=bound, decision_agreement=agreement)
    require(computed == meta["ref"], "Precision aggregates differ")
    return computed


def unpack(value, size):
    packed = bytes.fromhex(value)
    require(len(packed) == (size + 7) // 8, "Packed mask length differs")
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="big")
    require(not np.any(bits[size:]), "Nonzero padding in packed mask")
    return bits[:size].astype(bool)


def boundary_diagnostic(tests):
    tiers = {}
    for tier in TIERS:
        forced = sorted(tests["carry", tier]["prefix_11_11"])
        tiers[tier] = dict(items=N, forced_count=len(forced), forced_ids=forced,
                           forced_item_exits=0, equal_first_two_predictions=0, mismatches=[])
    return dict(by_tier=tiers, native_reference=[], reference_fits=0, exact_missed_set_matches=0)


def prediction_metrics(payload, task, recipe, tests, long_ids, seed=None, boundary=None):
    exits = (16,) if recipe == "regular32" else EXITS
    observed = set()
    metrics = {}
    for tier in TIERS:
        for loops in exits:
            fields = ("quality", "exact", "far_bit", "far_pair") if task == "carry" else ("quality", "exact")
            metrics[tier, loops] = {field: np.zeros(N) for field in fields}
    with gzip.open(io.BytesIO(payload), mode="rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            tier, loops, item = r["tier"], r["loops"], r["item"]
            require((tier, loops) in metrics and type(item) == int and 0 <= item < N
                    and (tier, loops, item) not in observed, "Unexpected or duplicate prediction")
            observed.add((tier, loops, item))
            fixture = tests[task, tier]
            truth = fixture["truth"][item]
            require(r["n"] == len(truth) and r["grid_sha256"] == fixture["input_hash"][item]
                    and np.array_equal(unpack(r["truth"], len(truth)), truth), "Fixture or truth differs")
            pred = unpack(r["pred"], len(truth))
            m = metrics[tier, loops]
            m["exact"][item] = np.array_equal(truth, pred)
            if task == "maze":
                m["quality"][item] = 2 * np.sum(truth & pred) / (np.sum(truth) + np.sum(pred))
            else:
                m["quality"][item] = m["exact"][item]
                if boundary is not None and item in fixture["prefix_11_11"]:
                    b = boundary["by_tier"][tier]
                    b["forced_item_exits"] += 1
                    if pred[0] == pred[1]:
                        b["equal_first_two_predictions"] += 1
                    else:
                        b["mismatches"].append(dict(seed=seed, recipe=recipe, loops=loops, item=item))
                at = fixture["far"][item]
                m["far_bit"][item] = pred[at] == truth[at]
    require(len(observed) == len(TIERS) * len(exits) * N, "Incomplete prediction table")
    for loops in exits:
        if task == "carry":
            for tier in TIERS:
                result = metrics[tier, loops]
                correct = result["far_bit"].reshape(-1, 2)
                result["far_pair"] = np.repeat(correct.min(axis=1), 2)
                if tier == "large" and 2 * loops < 12:
                    require(np.all(correct.sum(axis=1) == 1), "Sub-receptive-field counterfactual differs")
        else:
            metrics["long_route", loops] = {field: vector[long_ids] for field, vector
                                            in metrics["large", loops].items()}
    if task == "carry" and boundary is not None:
        loops = REFERENCE[recipe]
        missed = set(np.flatnonzero(metrics["native", loops]["exact"] == 0).tolist())
        forced = tests[task, "native"]["prefix_11_11"]
        boundary["reference_fits"] += 1
        boundary["exact_missed_set_matches"] += int(missed == forced)
        boundary["native_reference"].append(dict(seed=seed, recipe=recipe, loops=loops, items=N,
            exact=N - len(missed), missed=len(missed), missed_outside_forced=sorted(missed - forced),
            correct_inside_forced=sorted(forced - missed)))
    return metrics


@lru_cache(maxsize=4)
def bootstrap_weights(units):
    rng = np.random.default_rng(20261122 + units)
    ids = rng.integers(units, size=(REP, units))
    counts = np.zeros((REP, units), dtype=np.float64)
    np.add.at(counts, (np.arange(REP)[:, None], ids), 1.0 / units)
    return counts


def summarize(values, task):
    if task == "carry":
        # Preserve each complete matched stop/source pair across all conditions.
        values = values.reshape(len(SEEDS), -1, 2).mean(axis=2)
    points = values.mean(axis=1)
    mean = float(points.mean())
    margin = float(T975_DF11 * points.std(ddof=1) / math.sqrt(len(SEEDS)))
    draws = values @ bootstrap_weights(values.shape[1]).T
    bounds = np.quantile(draws, [0.025, 0.975], axis=1)
    per_seed = [dict(seed=seed, mean=float(points[i]), lo=float(bounds[0, i]), hi=float(bounds[1, i]))
                for i, seed in enumerate(SEEDS)]
    return dict(mean=mean, lo=mean - margin, hi=mean + margin, per_seed=per_seed)


def summarize_results(raw):
    scores, changes, contrasts, paired_scores = [], [], [], []
    for task in TASKS:
        tiers = (*TIERS, "long_route") if task == "maze" else TIERS
        for tier in tiers:
            metrics = ("quality", "exact") if task == "maze" else ("quality", "exact", "far_bit", "far_pair")
            for metric in metrics:
                arrays = {}
                for recipe in ARMS:
                    exits = (16,) if recipe == "regular32" else EXITS
                    label = dict(task=task, tier=tier, metric=metric, recipe=recipe)
                    for loops in exits:
                        values = np.stack([raw[task, seed, recipe][tier, loops][metric] for seed in SEEDS])
                        arrays[recipe, loops] = values
                        scores.append(dict(label, loops=loops, **summarize(values, task)))
                    if recipe == "regular32":
                        continue
                    for start, end in PAIRS:
                        a, b = arrays[recipe, start], arrays[recipe, end]
                        change_label = dict(label, start=start, end=end)
                        changes.append(dict(change_label, **summarize(b - a, task)))
                        if metric == "exact":
                            for name, v in (("newly_solved", b * (1 - a)), ("formerly_solved", a * (1 - b))):
                                changes.append(dict(change_label, metric=name, **summarize(v, task)))
                for recipe, control in (("random_all", "fixed5"), ("random_all", "fixed4"), ("fixed4", "regular8")):
                    for start, end in PAIRS:
                        d = (arrays[recipe, end] - arrays[recipe, start]) - (arrays[control, end] - arrays[control, start])
                        summary = summarize(d, task)
                        seed_means = np.array([v["mean"] for v in summary["per_seed"]])
                        loo = (seed_means.sum() - seed_means) / (len(SEEDS) - 1)
                        contrasts.append(dict(task=task, tier=tier, metric=metric, recipe=recipe, control=control,
                                              start=start, end=end, loo_range=[float(loo.min()), float(loo.max())],
                                              **summary))
                for recipe, loops, control, c_loops in (("regular32", 16, "regular8", 16),
                                                       ("regular32", 16, "regular8", 4),
                                                       ("random_all", 16, "regular32", 16),
                                                       ("fixed4", 4, "regular8", 4)):
                    paired_scores.append(dict(task=task, tier=tier, metric=metric, recipe=recipe, loops=loops,
                                              control=control, control_loops=c_loops,
                                              **summarize(arrays[recipe, loops] - arrays[control, c_loops], task)))
    return dict(scores=scores, changes=changes, contrasts=contrasts, paired_scores=paired_scores)


def verify_fit(archive, manifest, slim, task, seed, recipe, revision):
    prefix = f"fits/{task}/{seed}/{recipe}/"
    m = read_json(archive, prefix + "fit.json")
    seal = read_json(archive, prefix + "completed.json")
    fields = dict(task=task, seed=seed, recipe=recipe, source_commit=revision)
    require(all(m[k] == val and seal[k] == val for k, val in fields.items()), "Fit identity differs")
    require(set(seal["sha256"]) == set(FIT_FILES), "Unexpected fit contents")
    for name in FIT_FILES:
        require(seal["sha256"][name] == manifest[prefix + name], "Completed-fit manifest differs")
    require(m["checkpoint_sha256"] == seal["sha256"]["checkpoint.pt"], "Checkpoint digest differs")
    _, width = SETTINGS[task]
    kind = KINDS.get(recipe, "tied")
    depth = 2 * REFERENCE[recipe]
    require(m["width"] == width and m["kind"] == kind and m["native_blocks"] == depth, "Architecture differs")
    blocks = 2 if kind == "tied" else depth
    spatial = 136 if task == "maze" else 8
    params = 7 * width + 1 + blocks * (8 * width ** 2 + 11 * width + spatial)
    require(m["params"] == params, "Parameter count differs from the registered architecture")
    if slim is None:
        embedded = checkpoint_fields(archive.read(prefix + "checkpoint.pt"))
        require(embedded == dict(fields, width=width, kind=kind, depth=depth), "Embedded checkpoint pin differs")
    require(len(m["initial"]) == 4 and all(DIGEST.fullmatch(h) for h in m["initial"]), "Initial weights missing")
    require("T4" in m["device"] and m["eval_dtype"] == "fp16 autocast", "Fit device or precision differs")
    require(all(DIGEST.fullmatch(m[k]) for k in ("grids_sha256", "labels_sha256")), "Invalid training stream hashes")
    update_hashes, counters = update_rows(archive.read(prefix + "steps.csv.gz"), task, recipe, seed)
    require(all(m[k] == v for k, v in counters.items()), "Reported training counters differ from update rows")
    proof = reference(archive.read(prefix + "ref.npz"), task, recipe, m)
    return prefix, m, update_hashes, dict(fields, **counters, params=params, initial=m["initial"],
        grids_sha256=m["grids_sha256"], labels_sha256=m["labels_sha256"],
        checkpoint_sha256=m["checkpoint_sha256"], ref=proof)


def audit(archive, repo, expected_commit, replay):
    manifest, slim = verify_manifest(archive)
    revision = manifest["source_commit"]
    require(re.fullmatch("[a-f0-9]{40}", revision) and expected_commit in (None, revision), "Study pin differs")
    hashes = manifest["sha256"]
    runtime = read_json(archive, "runtime.json")
    require(runtime["source_commit"] == revision and runtime["seeds"] == list(SEEDS)
            and runtime["recipes"] == list(ARMS) and runtime["tasks"] == list(TASKS)
            and len(runtime["gpus"]) == 2 and all("T4" in g for g in runtime["gpus"])
            and runtime["internet_probe"].startswith("https://") and runtime["finished_utc"],
            "Runtime does not match the registered experiment")
    fits, results = [], {}
    expected = {f"fits/{task}/{seed}/{arm}/{name}" for task in TASKS for seed in SEEDS for arm in ARMS
                for name in (*FIT_FILES, "completed.json")}
    require(expected == {p for p in hashes if p.startswith("fits/")}, "Full manifest fit coverage differs")
    with TemporaryDirectory(prefix="recipe-robustness-audit-") as tmp:
        generators = verify_source(archive, revision, repo, Path(tmp))
        tests, long_ids = fixtures(generators)
        boundary = boundary_diagnostic(tests)
        for task in TASKS:
            for seed in SEEDS:
                reference_hashes, paired_fields = None, None
                for recipe in ARMS:
                    prefix, m, update_hashes, record = verify_fit(archive, hashes, slim, task, seed, recipe, revision)
                    pairing = [m[k] for k in ("grids_sha256", "labels_sha256", "initial")]
                    if reference_hashes is None:
                        verify_stream(task, seed, update_hashes, m, generators, replay)
                        reference_hashes, paired_fields = update_hashes, pairing
                    require(reference_hashes == update_hashes and pairing == paired_fields,
                            f"Within-seed stream or initialization differs: {task} {seed} {recipe}")
                    results[task, seed, recipe] = prediction_metrics(
                        archive.read(prefix + "predictions.jsonl.gz"), task, recipe, tests, long_ids, seed, boundary)
                    fits.append(record)
                print("Verified", task, seed, flush=True)
    require(len({m["checkpoint_sha256"] for m in fits}) == len(fits), "Duplicate checkpoint IDs")
    stats = summarize_results(results)
    primaries = [r for r in stats["contrasts"] if r["tier"] == "transfer" and r["recipe"] == "random_all"
                 and r["control"] == "fixed5" and r["start"] == 4 and r["end"] == 16 and r["metric"] == "quality"]
    classifications = []
    for row in stats["changes"]:
        if row["tier"] != "transfer" or row["metric"] != "quality" or (row["start"], row["end"]) != (4, 16):
            continue
        lo, hi = row["lo"], row["hi"]
        decision = ("gain" if lo > 0.02 else "loss" if hi < -0.02 else "practically unchanged"
                    if lo >= -0.02 and hi <= 0.02 else "uncertain")
        classifications.append(dict(task=row["task"], recipe=row["recipe"], classification=decision,
                                    retention_within_two_points=lo > -0.02))
    reach = [dict(task=r["task"], start=r["start"], end=r["end"], positive_lower_bound=r["lo"] > 0)
             for r in stats["changes"] if r["tier"] == "large" and r["metric"] == "exact"
             and r["recipe"] == "random_all" and (r["start"], r["end"]) in ((4, 8), (8, 16), (4, 16))]
    lengths = tests["maze", "large"]["truth"].sum(axis=1)
    return dict(source_commit=revision, runtime=runtime, archive_type="slim" if slim else "full",
                training_data_replay="all" if replay else "first and last batch of each seed",
                n_seeds=len(SEEDS), n_test=N, bootstrap_replicates=REP, fits=fits,
                long_route=dict(ids=long_ids, min_cells=int(lengths[long_ids].min()),
                                max_cells=int(lengths[long_ids].max())),
                cross_task_direction_supported=all(r["lo"] > 0 for r in primaries),
                carry_boundary_posthoc=boundary, classifications=classifications, reach=reach, **stats)


def wave1(repo):
    """Recompute the historical final-checkpoint effects from raw 17×17 masks."""
    worktree = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                              capture_output=True, text=True, check=False)

    def archive_for(relative):
        path = f"{BASE}/{relative}"
        if worktree.returncode == 0:
            return ZipFile(Path(worktree.stdout.strip()) / path)
        # Bare Git repositories contain the same versioned archives.
        return ZipFile(io.BytesIO(subprocess.check_output(["git", "-C", str(repo), "show", f"HEAD:{path}"])))

    def historical_summary(data):
        return dict(mean=float(np.mean(list(data.values()))),
                    per_seed=[dict(seed=seed, change=float(change)) for seed, change in data.items()],
                    positive_seeds=sum(float(change) > 0 for change in data.values()))

    recipes = {}
    with archive_for("maze-recipes/maze-recipes-results.zip") as z:
        for recipe in ("fixed4", "fixed5", "random_all"):
            changes = {}
            for seed in (1729, 1730, 1731):
                seen = {8: {}, 32: {}}
                with z.open(f"test/{seed}-{recipe}/paths.jsonl") as stream:
                    for line in stream:
                        row = json.loads(line)
                        blocks, index = row["blocks"], row["index"]
                        if row["size"] != 17 or blocks not in seen:
                            continue
                        require(row["split"] == "test" and row["seed"] == seed and row["recipe"] == recipe
                                and index not in seen[blocks], "Historical recipe row identity differs")
                        truth, pred = (int.from_bytes(base64.b64decode(row[k], validate=True), "little")
                                       for k in ("truth_mask", "pred_mask"))
                        require(max(truth, pred).bit_length() <= 17**2 and truth > 0, "Invalid historical maze mask")
                        seen[blocks][index] = 2 * (truth & pred).bit_count() / (truth.bit_count() + pred.bit_count())
                require(all(set(v) == set(range(N)) for v in seen.values()), "Incomplete historical recipe rows")
                changes[seed] = np.mean([seen[32][i] - seen[8][i] for i in range(N)])
            recipes[recipe] = changes
    five, sixteen = {}, {}
    with archive_for("maze-film/evidence/maze-film-results-slim.zip") as z:
        with np.load(io.BytesIO(z.read("fixtures/test17.npz")), allow_pickle=False) as fixture:
            truth = fixture["path"].reshape(N, 17**2).astype(bool)
        for seed in range(1729, 1745):
            scores = {}
            with np.load(io.BytesIO(z.read(f"fits/{seed}/tied/3600-test17.npz")), allow_pickle=False) as masks:
                for loops in (4, 5, 16):
                    pred = np.unpackbits(masks[f"tied_{loops:02d}"], axis=1, bitorder="little")
                    require(pred.shape == (N, 296) and not pred[:, 289:].any(), "Invalid historical film mask")
                    pred = pred[:, :289]
                    scores[loops] = 2 * (truth & pred).sum(axis=1) / (truth.sum(axis=1) + pred.sum(axis=1))
            five[seed] = np.mean(scores[5] - scores[4])
            sixteen[seed] = np.mean(scores[16] - scores[4])
    matched = {s: recipes["random_all"][s] - recipes["fixed5"][s] for s in recipes["fixed5"]}
    return dict(boards_per_fit=N, recipe_study={r: historical_summary(changes) for r, changes in recipes.items()},
                random_all_minus_fixed5_4_to_16=historical_summary(matched),
                film_fixed4_4_to_16=historical_summary(sixteen), film_fixed4_4_to_5=historical_summary(five))


def slim_copy(source, original, destination):
    require(source.resolve() != destination.resolve(), "Slim and full paths coincide")
    require("slim.json" not in original.namelist(), "Input is already slim")
    hashes = read_json(original, "manifest.json")["sha256"]
    omitted = {p: h for p, h in hashes.items() if p.endswith("/checkpoint.pt")}
    metadata = dict(original_zip_sha256=file_sha(source), original_zip_bytes=source.stat().st_size,
                    original_filename=source.name, omitted=omitted)
    partial = destination.with_suffix(".partial")
    with ZipFile(partial, "w") as output:
        for entry in original.infolist():
            if entry.filename not in omitted:
                output.writestr(entry, original.read(entry))
        output.writestr("slim.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n", compress_type=ZIP_DEFLATED)
    with ZipFile(partial) as check:
        verify_manifest(check)
    partial.replace(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("summary.json"))
    p.add_argument("--slim", type=Path, help="After a successful full audit, write a checkpoint-slim ZIP.")
    p.add_argument("--repo", type=Path, default=HERE,
                   help="Git working tree or bare repository with the registered source commits.")
    p.add_argument("--expect-commit", help="Require this study source SHA.")
    p.add_argument("--replay-training-data", action="store_true")
    p.add_argument("--wave1", action="store_true", help="Also recompute the historical maze comparisons from raw masks.")
    a = p.parse_args()
    with ZipFile(a.archive) as z:
        summary = audit(z, a.repo, a.expect_commit, a.replay_training_data)
        if a.slim:
            slim_copy(a.archive, z, a.slim)
    if a.wave1:
        summary["wave1"] = wave1(a.repo)
    output_json(a.out, summary)
    print("Recomputed", len(summary["fits"]), "fits at", summary["source_commit"], flush=True)


if __name__ == "__main__":
    main()
