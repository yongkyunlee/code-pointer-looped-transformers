"""Reconstruct T1 measurements and validate the downloaded experiment evidence."""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import statistics as stats
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
SEEDS = (1729, 1730, 1731)
TIED = ("fixed4", "fixed5", "fixed9", "fixed16", "random_last", "random_all", "random_trunc")
REGULAR = ("regular8", "regular32")
RECIPES = (*TIED, *REGULAR)
TIED_EXITS = (2, 4, 8, 16, 32, 64)  # Executed blocks, two per loop.
COUNTS = {9: 128, 17: 128, 33: 32, 65: 8}
sys.path.insert(0, str(HERE.parent / "maze"))
from data import make_maze


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Evidence:
    """Read a zip in place, or an extracted directory."""
    def __init__(self, path):
        self.path = Path(path)
        self.zip = None if self.path.is_dir() else zipfile.ZipFile(self.path)
        if self.zip:
            files = [m.filename for m in self.zip.infolist() if not m.is_dir()]
            require(len(set(files)) == len(files), "duplicate archive members")
        else:
            files = [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]
        self.files = set(files)

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def json(self, name):
        return json.loads(self.read(name))


def interval(by_seed):
    """Two-sided t interval over training seeds, conditional on the common boards."""
    values = [by_seed[s] for s in SEEDS]
    mean = stats.mean(values)
    radius = 4.302652729696142 * stats.stdev(values) / math.sqrt(3)
    return {"by_seed": values, "mean": mean, "ci95": [mean - radius, mean + radius]}


def difference(left, right):
    return {s: left[s] - right[s] for s in SEEDS}


def checked_manifest(ev):
    manifest = ev.json("manifest.json")
    files = manifest["sha256"]
    require(set(files) == ev.files - {"manifest.json"}, "manifest inventory differs from evidence")
    for name, digest in files.items():
        require(sha(ev.read(name)) == digest, f"manifest hash mismatch {name}")
    commit = manifest["source_commit"]
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "missing full source commit SHA")
    return manifest


def check_source(ev, name, revision, folder):
    ref = f"{revision}:experiments/loop-transformer/{folder}/{name}"
    pinned = subprocess.check_output(["git", "-C", str(HERE), "show", ref])
    require(ev.read("source/" + name) == pinned, f"archived source differs from git {ref}")


def check_manifest(ev):
    commit = checked_manifest(ev)["source_commit"]
    for name in ("fit_recipe.py", "measure.py", "run.py", "PREREGISTRATION.md",
                 "train.py", "data.py", "evaluate.py", "build_demo.py"):
        original = name in {"train.py", "data.py", "evaluate.py", "build_demo.py"}
        folder, revision = ("maze", BASE) if original else ("maze-recipes", commit)
        check_source(ev, name, revision, folder)
    return commit


def check_fits(ev, old, revision):
    fits = {}
    previous_by_seed = {}
    for seed in SEEDS:
        references = None
        schedules = {}
        baseline_initial = None
        original = old.json(f"fits/{seed}-tied.json")
        for recipe in RECIPES:
            tag = f"fits/{seed}-{recipe}"
            meta = ev.json(tag + ".json")
            row_file = ev.read(tag + ".csv")
            rows = list(csv.DictReader(io.StringIO(row_file.decode())))
            kind = {"regular8":"untied", "regular32":"deep"}.get(recipe, "tied")
            params = {"untied":153105, "deep":611409, "tied":38529}[kind]
            require((meta["source_commit"], meta["seed"], meta["recipe"], meta["kind"], meta["width"],
                     meta["steps"], meta["batch_size"], meta["params"]) ==
                    (revision, seed, recipe, kind, 48, 3600, 32, params), f"fit protocol or source mismatch {tag}")
            require(sha(ev.read(tag + ".pt")) == meta["checkpoint_sha256"], f"checkpoint mismatch {tag}")
            require(meta["stream_hash"] == original["stream_hash"], f"training images differ from A {tag}")
            require(len(rows) == 3600, f"incomplete fit {tag}")
            require(meta["experiment_a_commit"] == BASE and
                    meta["fit_source_sha256"] == sha(ev.read("source/fit_recipe.py")) and
                    meta["step_rows_sha256"] == sha(row_file), f"fit provenance {tag}")
            initial = meta["initial_state_hashes"]
            if baseline_initial is None:
                baseline_initial = initial
                require(len(initial["blocks"]) == 2, "fixed4 must initialize two tied blocks")
            expected_blocks = baseline_initial["blocks"] * (int(recipe[7:]) // 2 if recipe in REGULAR else 1)
            require(initial["blocks"] == expected_blocks and initial["embed"] == baseline_initial["embed"] and
                    initial["head"] == baseline_initial["head"], f"unpaired initial weights {tag}")
            hashes = [(r["grid_sha256"], r["label_sha256"]) for r in rows]
            if references is None:
                references = hashes
            require(hashes == references, f"training batches differ {tag}")
            require(all(re.fullmatch(r"[0-9a-f]{64}", h) for pair in hashes for h in pair), f"bad hash {tag}")
            signature = (meta["stream_hash"], meta["label_stream_hash"])
            require(signature == previous_by_seed.setdefault(seed, signature), f"stream mismatch {tag}")
            schedule = []
            forward = backward = supervised = optimizer_steps = 0
            for step, r in enumerate(rows, start=1):
                fields = ("loops", "forward_blocks", "backward_blocks", "supervised_exits")
                loops, fwd, bwd, exits = (int(r[k]) for k in fields)
                stepped = int(r["optimizer_step"])
                require(int(r["step"]) == step and stepped in (0, 1), f"invalid update {tag}/{step}")
                if recipe.startswith("random"):
                    require(2 <= loops <= (16 if recipe == "random_trunc" else 8), f"depth range {tag}/{step}")
                else:
                    fixed = int(recipe[7:]) // 2 if recipe in REGULAR else int(recipe[5:])
                    require(loops == fixed, f"fixed depth {tag}/{step}")
                backward_loops = min(loops, 4) if recipe == "random_trunc" else loops
                expected = (2 * loops, 2 * backward_loops, loops if recipe == "random_all" else 1)
                require((fwd, bwd, exits) == expected, f"update cost {tag}/{step}")
                schedule.append(loops)
                forward += fwd
                backward += bwd
                supervised += exits
                optimizer_steps += stepped
            schedules[recipe] = schedule
            if recipe.startswith("random"):
                high = 16 if recipe == "random_trunc" else 8
                histogram = Counter(schedule)
                require(set(histogram) == set(range(2, high + 1)) and
                        max(histogram.values()) - min(histogram.values()) <= 1, f"unbalanced depth counts {tag}")
            mean_depth = {"random_last":5, "random_all":5, "random_trunc":9}.get(recipe, schedule[0])
            require(sum(schedule) == 3600 * mean_depth, f"total depth mismatch {tag}")
            fits[seed, recipe] = dict(checkpoint_sha256=meta["checkpoint_sha256"], params=params,
                                     stream_hash=signature[0], label_stream_hash=signature[1],
                                     forward_example_blocks=32 * forward, backward_example_blocks=32 * backward,
                                     supervised_example_exits=32 * supervised, optimizer_steps=optimizer_steps)
        require(schedules["random_last"] == schedules["random_all"], "unpaired random schedules")
    require(len(set(previous_by_seed.values())) == 3, "different seeds share a stream")
    return fits


def exits(recipe):
    return (int(recipe[7:]),) if recipe in REGULAR else TIED_EXITS


def bits(encoded, size):
    raw = base64.b64decode(encoded, validate=True)
    mask = int.from_bytes(raw, "little")
    require(len(raw) == (size * size + 7) // 8 and mask.bit_length() <= size * size, "invalid bit mask")
    return mask


@lru_cache(maxsize=None)
def board_truth(split, size, index):
    m = make_maze(size, split, index)
    raw = np.packbits(m.path.ravel(), bitorder="little").tobytes()
    return sha(m.grid.tobytes()), int(m.distance[m.goal]), int.from_bytes(raw, "little")


def load_paths(ev, folder, recipes, sizes, fits):
    split = "pilot" if folder == "pilot" else "test"
    metrics = defaultdict(dict)
    for seed, recipe in product(SEEDS, recipes):
        name = f"{folder}/{seed}-{recipe}/paths.jsonl"
        rows = {}
        for line in ev.read(name).splitlines():
            r = json.loads(line)
            size, index, blocks = (r[k] for k in ("size", "index", "blocks"))
            require((r["seed"], r["recipe"], r["split"], r["checkpoint_sha256"]) ==
                    (seed, recipe, split, fits[seed, recipe]["checkpoint_sha256"]), f"path origin {name}")
            key = size, index, blocks
            require(key not in rows and size in sizes and blocks in exits(recipe), f"unexpected path {key} {name}")
            require(0 <= index < (64 if split == "pilot" else COUNTS[size]), f"board index {key}")
            grid_sha, dist, gold = board_truth(split, size, index)
            pred = bits(r["pred_mask"], size)
            require((r["grid_sha256"], r["distance"], bits(r["truth_mask"], size)) == (grid_sha, dist, gold),
                    f"board truth {key} {name}")
            tp, fp, fn = ((pred & gold).bit_count(), (pred & ~gold).bit_count(), (gold & ~pred).bit_count())
            require(tuple(r[k] for k in ("tp", "fp", "fn", "tn")) == (tp, fp, fn, size * size - tp - fp - fn),
                    f"path confusion {key} {name}")
            rows[key] = r, pred, gold
        for size, depth in product(sizes, exits(recipe)):
            count = 64 if split == "pilot" else COUNTS[size]
            sums = Counter()
            board_f1 = []
            for idx in range(count):
                r, pred, gold = rows[size, idx, depth]
                tp, fp, fn = (r[k] for k in ("tp", "fp", "fn"))
                board_f1.append(2 * tp / (2 * tp + fn + fp))
                sums.update(dict(exact=int(fn + fp == 0), missed=fn, extra=fp))
                if recipe in TIED and depth >= 8:
                    ref = rows[size, idx, 8][1]
                    removed, added = ref & ~pred, pred & ~ref
                    for field, value in (("erased_true", removed & gold), ("erased_false", removed & ~gold),
                                        ("added_true", added & gold), ("added_false", added & ~gold)):
                        require(r[field] == value.bit_count(), f"path transition {field} {name}")
                        sums[field] += value.bit_count()
                    sums["gained_exact"] += int(ref != gold and pred == gold)
                    sums["lost_exact"] += int(ref == gold and pred != gold)
            metrics[size, recipe, depth, "f1"][seed] = stats.mean(board_f1)
            for field, total in sums.items():
                metrics[size, recipe, depth, field][seed] = total / count
    return metrics


def choose(pilot):
    eligible = []
    for recipe in TIED:
        four = pilot[17, recipe, 8, "f1"]
        if (stats.mean(four.values()) >= .75 and
            all(pilot[17, recipe, d, "f1"][s] >= four[s] - .02 for s in SEEDS for d in (16, 32, 64))):
            eligible.append(recipe)
    def rank(r):
        return -stats.mean(pilot[17, r, 64, "f1"].values()), -stats.mean(pilot[17, r, 32, "f1"].values()), r
    winner = min(eligible or TIED, key=rank)
    large = sorted(set(eligible) | {"fixed4", *REGULAR}) if eligible else []
    return {"eligible":sorted(eligible), "winner":winner, "large":large}


def probe_truth():
    histograms = {}
    for index in range(24):
        maze = make_maze(17, "probe-test", index)
        histograms[index] = sha(maze.grid.tobytes()), Counter(map(int, maze.distance[maze.grid == 1]))
    return histograms


def balanced(counts):
    """Positive and negative class counts of [total, called positive]."""
    (neg, fp), (pos, tp) = counts
    return (tp / pos + 1 - fp / neg) / 2 if neg and pos else None


def read_probes(ev, fits):
    truth = probe_truth()
    by_depth = defaultdict(dict)
    changes = {}
    for seed, recipe in product(SEEDS, RECIPES):
        name = f"test/{seed}-{recipe}/probe.jsonl"
        depths = (2, 4, 6, 8, 16, 32, 64) if recipe in TIED else (*range(1, 9),)
        if recipe == "regular32":
            depths += (16, 32)
        expected = {(i, d, k) for i, (_, hist) in truth.items() for d in depths for k in hist}
        rates = defaultdict(Counter)
        refit_presence = defaultdict(set)
        for line in ev.read(name).splitlines():
            r = json.loads(line)
            i, d, k = r["index"], r["blocks"], r["distance"]
            require((i, d, k) in expected, f"unpaired probe shell {name}")
            expected.remove((i, d, k))
            grid_sha, hist = truth[i]
            require((r["seed"], r["recipe"], r["split"], r["grid_sha256"], r["n"], r["checkpoint_sha256"])
                    == (seed, recipe, "probe-test", grid_sha, hist[k], fits[seed, recipe]["checkpoint_sha256"]),
                    f"probe board/provenance {name}")
            c = rates[d]
            n = r["n"]
            band = "near" if k <= 8 else "middle" if k <= 32 else "far"
            c[band, "n"] += n
            c[band, "positive"] += r["frozen_positive"]
            refit_presence[d].add(r["refit_positive"] is not None)
            for prefix, field, limit in (("frozen", "frozen_positive", 8), ("fixed4", "fixed4_positive", 4),
                                       ("refit", "refit_positive", d)):
                value = r[field]
                if value is None and prefix == "refit":
                    continue
                require(isinstance(value, int) and 0 <= value <= n, f"invalid probe count {field} {name}")
                c[prefix, k <= limit, "n"] += n
                c[prefix, k <= limit, "p"] += value
            if d == 8:
                require(r["frozen_positive"] == r["refit_positive"], f"the frozen and refit block-8 readers differ {name}")
        require(not expected, f"missing probe shell {name}")
        for d, c in rates.items():
            require(len(refit_presence[d]) == 1, f"partial probe refit {name}")
            for band in ("near", "middle", "far"):
                by_depth[recipe, d, band][seed] = c[band, "positive"] / c[band, "n"]
            for prefix in ("frozen", "fixed4", "refit"):
                value = balanced([(c[prefix, label, "n"], c[prefix, label, "p"]) for label in (False, True)])
                if value is not None:
                    by_depth[recipe, d, prefix + "_balanced_accuracy"][seed] = value
    for recipe in (*TIED, "regular32"):
        deltas = {band: difference(by_depth[recipe, 32, band], by_depth[recipe, 8, band])
                  for band in ("near", "middle", "far")}
        net = interval(difference(deltas["middle"], deltas["far"]))
        test = (net["ci95"][0] > 0 and stats.mean(deltas["near"].values()) >= -.05 and
                stats.mean(by_depth[recipe, 8, "frozen_balanced_accuracy"].values()) >= .60)
        changes[recipe] = {"near_delta":interval(deltas["near"]), "shell_delta":interval(deltas["middle"]),
                           "far_delta":interval(deltas["far"]), "shell_minus_far_delta":net,
                           "meets_advance_criterion":test}
    return by_depth, changes


def original_reference(old, held_out):
    results = {}
    for recipe, kind in (("fixed4", "tied"), ("regular8", "untied"), ("regular32", "deep")):
        seeds = SEEDS[:1] if kind == "deep" else SEEDS
        for seed in seeds:
            name = f"test/{seed}-{kind}/rows.json"
            groups = defaultdict(list)
            for r in old.json(name):
                if r["arm"] == kind and r["size"] == 17:
                    groups[r["blocks"]].append(r)
            for d, rows in groups.items():
                require({r["index"] for r in rows} == set(range(128)) and len(rows) == 128,
                        f"Experiment A reference is incomplete {name}")
                for field in ("exact", "f1", "missed", "extra"):
                    value = stats.mean(r[field] for r in rows)
                    label = f"{recipe}/{d}/{field}"
                    results.setdefault(label, {})[seed] = value
    return {label:dict(original_by_seed=by_seed,
                       rerun_minus_original={s:held_out[17, recipe, int(d), field][s] - v for s, v in by_seed.items()})
            for label, by_seed in results.items() for recipe, d, field in [label.split("/")]}


def report_rows(data, dimensions):
    return [dict(zip(dimensions, k), **interval(v)) for k, v in sorted(data.items())]


def paired_tests(data):
    results = []
    def compare(size, recipe, d, ref, refd):
        for field in ("f1", "exact", "missed", "extra"):
            left = data[size, recipe, d, field]
            right = data[size, ref, refd, field]
            results.append(dict(size=size, recipe=recipe, blocks=d, reference=ref, reference_blocks=refd,
                                metric=field, **interval(difference(left, right))))
    for size in sorted({size for size, *_ in data}):
        tested = {r for z, r, _, _ in data if z == size}
        for recipe in sorted(tested):
            if recipe in TIED:
                for d in (16, 32, 64):
                    for refd in (8, 16):
                        if refd < d:
                            compare(size, recipe, d, recipe, refd)
            controls = {"random_last":("fixed4", "fixed5"), "random_all":("fixed4", "fixed5", "random_last"),
                        "random_trunc":("fixed4", "fixed9")}
            for ref in controls.get(recipe, ()):
                if ref in tested:
                    for d in (8, 16, 32, 64):
                        compare(size, recipe, d, ref, d)
            if recipe == "regular32" and "fixed16" in tested:
                compare(size, recipe, 32, "fixed16", 32)
            if recipe == "regular8" and "fixed4" in tested:
                compare(size, recipe, 8, "fixed4", 8)
    return results



def recipe_effects(data):
    """Pair within-seed changes before contrasting recipes with their controls."""
    effects = []
    for recipe, control in (("random_last", "fixed4"), ("random_last", "fixed5"), ("random_all", "fixed4"),
                           ("random_all", "fixed5"), ("random_trunc", "fixed4"), ("random_trunc", "fixed9"),
                           ("random_all", "random_last")):
        for depth, field in product((16, 32, 64), ("f1", "exact", "missed", "extra")):
            contrast = {s: (data[17, recipe, depth, field][s] - data[17, recipe, 8, field][s]) -
                           (data[17, control, depth, field][s] - data[17, control, 8, field][s]) for s in SEEDS}
            effects.append(dict(recipe=recipe, control=control, from_blocks=8, to_blocks=depth, metric=field,
                                **interval(contrast)))
    return effects


def check_explorer(ev, fits, winner):
    """Compare the exported FP32 arrays with each PyTorch storage in state-dict order."""
    payload = ev.json("demo-input.json")["payload"]
    require(payload["seed"] == 1729 and set(payload["models"]) == {"tied", "untied"}, "explorer seed/models")
    for size in (9, 17):
        fixture = np.array(payload["fixtures"][str(size)]["grid"], dtype="<i8")
        require(sha(fixture.tobytes()) == board_truth("test", size, 0)[0], "wrong explorer board")
    for kind, recipe in (("tied", winner), ("untied", "regular8")):
        model = payload["models"][kind]
        require(model["sha256"] == fits[1729, recipe]["checkpoint_sha256"], "explorer checkpoint mismatch")
        with zipfile.ZipFile(io.BytesIO(ev.read(f"fits/1729-{recipe}.pt"))) as archive:
            storage = sorted((p for p in archive.namelist() if "/data/" in p),
                             key=lambda p:int(p.rsplit("/", 1)[1]))
            weights = model["weights"]
            require(len(storage) == len(weights), "explorer tensor count")
            for path, (name, weight) in zip(storage, weights.items()):
                raw = base64.b64decode(weight["values"], validate=True)
                require(raw == archive.read(path) and len(raw) == 4 * math.prod(weight["dims"]),
                        f"explorer weight values/dimensions {kind}/{name}")


def audit(path, original):
    ev, old = Evidence(path), Evidence(original)
    commit = check_manifest(ev)
    runtime = ev.json("runtime.json")
    require(runtime["source_commit"] == commit and runtime["seed_order"] == list(SEEDS) and
            len(runtime["gpus"]) == 2 and all("T4" in name for name in runtime["gpus"]),
            "runtime source, hardware or seed order differs from preregistration")
    fits = check_fits(ev, old, commit)
    pilot = load_paths(ev, "pilot", TIED, (17,), fits)
    decision = choose(pilot)
    recorded = ev.json("decision.json")
    require(all(recorded[k] == v for k, v in decision.items()), "pilot gate/ranking disagrees with runner")
    held_out = load_paths(ev, "test", RECIPES, (9, 17), fits)
    large = decision["large"]
    expected_paths = {f"large/{s}-{r}/paths.jsonl" for s, r in product(SEEDS, large)}
    actual_paths = {name for name in ev.files if name.startswith("large/") and name.endswith("/paths.jsonl")}
    require(expected_paths == actual_paths, "large-size measurements disagree with the gate")
    if large:
        held_out.update(load_paths(ev, "large", large, (33, 65), fits))
    probes, advance = read_probes(ev, fits)
    dims = ("size", "recipe", "blocks", "metric")
    check_explorer(ev, fits, decision["winner"])
    reference = original_reference(old, held_out)
    replication_diff = {depth:stats.mean(reference[f"fixed4/{depth}/f1"]["rerun_minus_original"].values())
                        for depth in (8, 32)}
    reproduced = (all(abs(v) <= .03 for v in replication_diff.values()) and
                  stats.mean(held_out[17, "fixed4", 32, "f1"].values()) < stats.mean(held_out[17, "fixed4", 8, "f1"].values()))
    return {"source_commit":commit, "runtime":runtime, "experiment_a_commit":BASE, "seeds":SEEDS, "decision":decision,
            "fits":[dict(seed=s, recipe=r, **v) for (s, r), v in sorted(fits.items())],
            "pilot":report_rows(pilot, dims), "test":report_rows(held_out, dims),
            "paired_test":paired_tests(held_out), "recipe_effects":recipe_effects(held_out), "experiment_a":reference,
            "fixed4_replication":{"pass":reproduced, "rerun_minus_original_f1_mean":replication_diff},
            "probe":report_rows(probes, ("recipe", "blocks", "metric")), "frontier_change":advance}


def exploratory_large(primary_zip, extra_zip, primary):
    """Audit the separate follow-up without changing the primary pilot or held-out results."""
    require(primary_zip.is_file(), "Checking follow-up provenance requires the downloaded primary zip")
    ev = Evidence(extra_zip)
    manifest = checked_manifest(ev)
    revision = manifest["source_commit"]
    for name in ("large_followup.py", "LARGE_FOLLOWUP.md"):
        check_source(ev, name, revision, "maze-recipes")
    require(sha(primary_zip.read_bytes()) == manifest["primary_zip_sha256"] and
            manifest["primary_source_commit"] == primary["source_commit"], "follow-up parent archive mismatch")
    require(ev.json("primary-decision.json") == primary["decision"], "follow-up changed the primary pilot result")
    recipes = ("random_all", "fixed4", "fixed5", "fixed16", "regular8", "regular32")
    fits = {(r["seed"], r["recipe"]): r for r in primary["fits"] if r["recipe"] in recipes}
    expected_hashes = {f"fits/{s}-{r}.pt": f["checkpoint_sha256"] for (s, r), f in fits.items()}
    require(expected_hashes == manifest["checkpoint_sha256"], "follow-up checkpoint hashes differ from primary fits")
    expected_files = {f"large/{s}-{r}/paths.jsonl" for s, r in product(SEEDS, recipes)}
    require({p for p in ev.files if p.endswith("paths.jsonl")} == expected_files, "incomplete follow-up")
    metrics = load_paths(ev, "large", recipes, (33, 65), fits)
    effects = []
    for size, control, depth, field in product((33, 65), ("fixed4", "fixed5"), (16, 32, 64), ("f1", "exact")):
        random_delta = difference(metrics[size, "random_all", depth, field], metrics[size, "random_all", 8, field])
        fixed_delta = difference(metrics[size, control, depth, field], metrics[size, control, 8, field])
        effects.append(dict(size=size, recipe="random_all", control=control, metric=field, from_blocks=8,
                            to_blocks=depth, **interval(difference(random_delta, fixed_delta))))
    return {"source_commit": revision, "primary_zip_sha256": manifest["primary_zip_sha256"],
            "recipes": recipes, "board_counts": {size: COUNTS[size] for size in (33, 65)},
            "runtime": ev.json("runtime.json"), "test": report_rows(metrics, ("size", "recipe", "blocks", "metric")),
            "paired_test": paired_tests(metrics), "recipe_effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="downloaded zip or extracted directory")
    parser.add_argument("--large-evidence", type=Path, help="optional follow-up zip for 33×33 and 65×65 boards")
    parser.add_argument("--original", type=Path, default=HERE.parent / "maze" / "evidence" / "maze-results.zip")
    parser.add_argument("--out", type=Path, default=Path("summary.json"))
    args = parser.parse_args()
    summary = audit(args.evidence, args.original)
    if args.large_evidence:
        summary["exploratory_large"] = exploratory_large(args.evidence, args.large_evidence, summary)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["decision"], indent=2))
