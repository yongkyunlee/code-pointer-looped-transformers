"""Rebuild T4 estimates from a full or checkpoint-slim Kaggle archive, without running a model."""
import argparse
from collections import OrderedDict
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import pickle
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
W1 = "752bdcd26d75106b7a825517a8145837b3520f91"
W1_RESULTS = "43d105b212009378c15bda583c2eee5cd2f2e99c"
SEEDS = tuple(range(1729, 1737))
ARMS = ("regular", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "tied")
LAMBDAS = dict(zip(ARMS, (0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, None)))
TASKS = ("maze", "carry")
FILES = ("fit.json", "checkpoint.pt", "ref.npz", "steps.csv.gz", "predictions.jsonl.gz", "distances.csv")
T95 = 2.3646242515927858  # df=7, quantile 0.975
T_FAMILY = 3.752698242678016  # df=7, quantile 1 - .025/7
BASE = "experiments/loop-transformer"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git_blob(repo, revision, filename):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{filename}"])


def load_module(path):
    spec = importlib.util.spec_from_file_location("tying_dial_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def archive_sources(z, revision, repo, dest):
    entry = json.loads(z.read("source/source-index.json"))
    require(entry["source_commit"] == revision, "Incorrect source index revision")
    required = {n: (revision, "tying-dial", n) for n in ("PREREGISTRATION.md", "run.py", "worker.py")}
    required.update({alias: (W1, "recipe-robustness", filename) for alias, filename in
                     (("w1_worker.py", "worker.py"), ("w1_run.py", "run.py"),
                      ("carry.py", "carry.py"), ("carry_model.py", "carry_model.py"))})
    for n in ("data.py", "train.py"):
        required[n] = ("7decdbc685f366453c4ad3665472a4d3ae08d4b9", "maze", n)
    required["fit_recipe.py"] = ("d6d99ab1be99b94b541f49009f2f61d6e88266fb", "maze-recipes", "fit_recipe.py")
    require(required.keys() <= entry["sources"].keys(), "Missing required source")
    for name, item in entry["sources"].items():
        require(Path(name).name == name, "Invalid source alias")
        rev, directory, original = required.get(name, (revision, "tying-dial", name))
        expected_path = f"{BASE}/{directory}/{original}"
        payload = z.read(f"source/{name}")
        require(item == dict(commit=rev, path=expected_path, sha256=w1.sha(payload))
                and git_blob(repo, rev, expected_path) == payload, f"Source differs from Git: {name}")
        if name in ("data.py", "carry.py"):
            (dest / name).write_bytes(payload)
    return load_module(dest / "data.py").batch, load_module(dest / "carry.py").generate


def verify_archive(z):
    manifest = json.loads(z.read("manifest.json"))
    hashes = manifest["sha256"]
    names = z.namelist()
    expected = set(hashes) | {"manifest.json"}
    require(len(names) == len(set(names)), "Duplicate ZIP entries")
    slim = None
    if "slim.json" in names:
        slim = json.loads(z.read("slim.json"))
        omitted = {p: h for p, h in hashes.items() if p.endswith("/checkpoint.pt")}
        require(omitted == slim["omitted"] and w1.DIGEST.fullmatch(slim["original_zip_sha256"]),
                "Incorrect original checkpoint or archive digests")
        expected = (expected - set(omitted)) | {"slim.json"}
    require(set(names) == expected, "Archive and hash manifest differ")
    for name, digest in hashes.items():
        require(w1.DIGEST.fullmatch(digest), f"Malformed digest for {name}")
        if name in expected:
            require(w1.sha(z.read(name)) == digest, f"File digest differs for {name}")
    return manifest, slim


def tensor_array(storage, offset, shape, stride, *_):
    require(offset == 0 and math.prod(shape) == len(storage), "Unexpected shared/noncontiguous tensor storage")
    a = storage.reshape(shape)
    require(tuple(s // a.itemsize for s in a.strides) == tuple(stride), "Unexpected tensor strides")
    return a


class CheckpointReader(pickle.Unpickler):
    """Read the scalar and contiguous float tensors in this study's torch.save format."""
    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(prefix + "data.pkl")))
        self.z = archive
        self.prefix = prefix
        self.dtype = {"little": "<f4", "big": ">f4"}[archive.read(prefix + "byteorder").decode()]

    def find_class(self, module, name):
        allowed = {("collections", "OrderedDict"): OrderedDict, ("torch", "FloatStorage"): "fp32",
                   ("torch._utils", "_rebuild_tensor_v2"): tensor_array}
        require((module, name) in allowed, f"Unexpected checkpoint type {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, key):
        tag, dtype, number, location, count = key
        require(tag == "storage" and dtype == "fp32" and str(number).isdecimal(), "Unexpected tensor storage")
        a = np.frombuffer(self.z.read(f"{self.prefix}data/{number}"), dtype=self.dtype)
        require(len(a) == count and np.isfinite(a).all(), "Invalid stored parameters")
        return a


def get_checkpoint(payload, meta):
    with ZipFile(io.BytesIO(payload)) as z:
        [member] = [n for n in z.namelist() if n.endswith("/data.pkl")]
        checkpoint = CheckpointReader(z, member[:-len("data.pkl")]).load()
    for key in ("task", "seed", "recipe", "source_commit", "width", "kind", "penalty_lambda"):
        require(checkpoint[key] == meta[key], f"Wrong checkpoint {key}")
    require(checkpoint["depth"] == 8, "Wrong checkpoint depth")
    state = checkpoint["state"]
    require(sum(v.size for v in state.values()) == meta["params"], "Checkpoint parameter count differs")
    return state


def distances(payload, state, m):
    rows = {}
    for row in csv.DictReader(io.StringIO(payload.decode())):
        key = int(row["block"]), row["parameter"]
        n, d, w = int(row["count"]), float(row["deviation_ss"]), float(row["weight_ss"])
        require(key not in rows and 1 <= key[0] <= 8 and n > 0 and np.isfinite([d, w]).all()
                and d >= 0 and w >= 0, "Invalid per-parameter distance row")
        rows[key] = (n, d, w)
    keys = {name for block, name in rows if block == 1}
    require(keys and {(b, k) for b in range(1, 9) for k in keys} == set(rows), "Incomplete distance rows")
    spatial = 136 if m["task"] == "maze" else 8
    width = m["width"]
    expected = width * width * 8 + 11 * width + spatial
    for b in range(1, 9):
        require(sum(rows[b, k][0] for k in keys) == expected, "Invalid number of elements in block")
    tied = m["recipe"] == "tied"
    if state is not None:
        named = {k.split(".", 2)[2] for k in state if k.startswith("blocks.")}
        require(named == keys, "Distance tensors differ from checkpoint")
        for parity in range(2):
            ids = list(range(parity, 8, 2))
            for k in keys:
                values = np.stack([state[f"blocks.{b % 2 if tied else b}.{k}"] for b in ids]).astype(np.float64)
                residual = values - values.mean(axis=0)
                for j, b in enumerate(ids):
                    n, d, w = rows[b + 1, k]
                    require(n == values[j].size and np.isclose(d, np.square(residual[j]).sum(), rtol=2e-5, atol=1e-12)
                            and np.isclose(w, np.square(values[j]).sum(), rtol=2e-5, atol=1e-12),
                            f"Weight moments do not match checkpoint, block {b + 1} {k}")
    count, dev, norm = map(sum, zip(*rows.values()))
    require(norm > 0 and (not tied or dev == 0), "Invalid distance endpoint")
    return math.sqrt(dev / count), math.sqrt(dev / norm)


def precision(payload, task, recorded):
    shape = (8, 9, 9) if task == "maze" else (8, 9)
    out = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        require(set(z.files) == {"amp", "manual", "fp32", "manual32", "fp32_32"}, "Reference exits differ")
        require(all(z[k].shape == shape for k in z.files), "Invalid reference logit shape")
        for n, a, f in ((8, z["manual"], z["fp32"]), (32, z["manual32"], z["fp32_32"])):
            finite = np.isfinite(a).all() and np.isfinite(f).all()
            error = float(np.max(np.abs(a - f))) if finite else None
            bound = .05 + .02 * float(np.max(np.abs(f))) if finite else None
            agreement = float(np.mean((a >= 0) == (f >= 0))) if finite else None
            ok = finite and error <= bound and agreement >= .98 and (n != 8 or np.array_equal(z["amp"], a))
            val = dict(loops=n // 2, examples=8, max_abs_error=error, tolerance=bound,
                       decision_agreement=agreement, passed=bool(ok))
            require(all(recorded[str(n)][k] == v for k, v in val.items()), "FP16 validation record differs")
            out[str(n)] = val
    return out


def estimate(points, critical=T95):
    a = np.asarray(points, dtype=float)
    missing = [s for s, x in zip(SEEDS, a) if not np.isfinite(x)]
    if missing:
        return dict(mean=None, lo=None, hi=None, undefined_seeds=missing)
    margin = float(critical * a.std(ddof=1) / math.sqrt(len(a)))
    m = float(a.mean())
    return dict(mean=m, lo=m - margin, hi=m + margin)


def interval(points, draws=None):
    result = estimate(points)
    per_seed = []
    for i, seed in enumerate(SEEDS):
        v = points[i]
        rec = dict(seed=seed, mean=float(v) if np.isfinite(v) else None)
        if draws is not None:
            d = draws[i]
            bad = np.count_nonzero(~np.isfinite(d))
            if bad:
                rec.update(lo=None, hi=None, undefined_draws=int(bad))
            else:
                lo, hi = np.quantile(d, [.025, .975])
                rec.update(lo=float(lo), hi=float(hi))
        per_seed.append(rec)
    return dict(result, per_seed=per_seed)


def statistics(x, task):
    values = x.reshape(len(SEEDS), -1, 2).mean(axis=2) if task == "carry" else x
    return values.mean(axis=1), values @ w1.bootstrap_weights(values.shape[1]).T


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def shape(arms):
    r = {name: np.asarray([v["mean"] for v in a["retention"]["per_seed"]], dtype=float)
         for name, a in arms.items()}
    span = r["l7"] - r["regular"]
    total = estimate(span)
    jumps = []
    for a, b in zip(ARMS[:7], ARMS[1:8]):
        jump = r[b] - r[a]
        jumps.append(dict(start=a, end=b, jump=estimate(jump, T_FAMILY),
                          excess_over_70_percent=estimate(jump - .70 * span, T_FAMILY)))
    decision = "unresolved"
    which = []
    if all(np.isfinite(r[k]).all() for k in ARMS[:-1]):
        drops = [j for j in jumps if j["jump"]["hi"] < -.05]
        concentrated = [j for j in jumps if j["excess_over_70_percent"]["lo"] > 0]
        if drops:
            decision, which = "nonmonotone", drops
        elif total["lo"] > .05:
            if concentrated:
                decision, which = "concentrated", concentrated
            elif all(j["excess_over_70_percent"]["hi"] < 0 for j in jumps):
                decision = "distributed"
    return dict(classification=decision, intervals=[[j["start"], j["end"]] for j in which],
                total_change=total, adjacent_jumps=jumps)


def summarize(raw, task, fits):
    def items(arm, tier, loops, metric):
        return np.stack([raw[task, seed, arm][tier, loops][metric] for seed in SEEDS])

    arms, stats = {}, {}
    for arm in ARMS:
        a = arms[arm] = {}
        estimates = {}
        for tier in ("transfer", "native", "large"):
            for loops in (4, 16):
                prefix = "" if tier == "transfer" else tier + "_"
                metrics = ["quality", "exact"]
                if task == "carry":
                    metrics.append("far_pair")
                for metric in metrics:
                    vals = items(arm, tier, loops, metric)
                    name = f"{prefix}{'score' if metric == 'quality' else metric}{loops * 2}"
                    estimates[name] = statistics(vals, task)
            exact8 = items(arm, tier, 4, "exact")
            exact32 = items(arm, tier, 16, "exact")
            for label, v in (("newly_exact", (1 - exact8) * exact32),
                             ("lost_exact", exact8 * (1 - exact32)),
                             ("exact_change", exact32 - exact8)):
                estimates[prefix + label] = statistics(v, task)
        a8, a32 = estimates["score8"], estimates["score32"]
        estimates["retention"] = tuple(ratio(n, d) for n, d in zip(a32, a8))
        estimates["delta"] = tuple(n - d for n, d in zip(a32, a8))
        stats[arm] = estimates
        for key, values in estimates.items():
            a[key] = interval(*values)
        for key in ("rms", "relative_distance"):
            a[key] = interval(np.array([fits[task, s, arm][key] for s in SEEDS]))
    def contrast(arm, base, metric):
        return interval(*(a - b for a, b in zip(stats[arm][metric], stats[base][metric])))
    for arm in ARMS:
        arms[arm]["native_change_vs_regular"] = contrast(arm, "regular", "score8")
        arms[arm]["retention_gain"] = contrast(arm, "regular", "retention")
    endpoint = {base: {metric: contrast("tied", base, metric) for metric in ("score8", "score32", "retention", "delta")}
                for base in ("regular", "l7")}
    return dict(arms=arms, tied_minus=endpoint, shape=shape(arms))


def verify_fit(z, manifest, slim, task, seed, arm):
    prefix = f"fits/{task}/{seed}/{arm}/"
    read = lambda name: z.read(prefix + name)
    m, seal = (json.loads(read(k)) for k in ("fit.json", "completed.json"))
    fields = dict(task=task, seed=seed, recipe=arm, source_commit=manifest["source_commit"])
    require(all(m[k] == seal[k] == val for k, val in fields.items()), "Fit identity differs")
    require(seal["sha256"] == {k: manifest["sha256"][prefix + k] for k in FILES}, "Fit seal differs")
    require(m["checkpoint_sha256"] == seal["sha256"]["checkpoint.pt"], "Wrong checkpoint digest")
    width = w1.SETTINGS[task][1]
    tied = arm == "tied"
    spatial = 136 if task == "maze" else 8
    params = 7 * width + 1 + (2 if tied else 8) * (8 * width**2 + 11 * width + spatial)
    require(m["width"] == width and m["params"] == params and m["kind"] == ("tied" if tied else "untied")
            and m["native_blocks"] == 8 and m["penalty_lambda"] == LAMBDAS[arm], "Wrong architecture or penalty")
    require("T4" in m["device"] and "fp16" in m["training_dtype"] and "fp16" in m["eval_dtype"],
            "Unexpected device or precision")
    require(len(m["initial"]) == 4 and all(w1.DIGEST.fullmatch(x) for x in m["initial"]), "Invalid initialization")
    state = None if slim else get_checkpoint(read("checkpoint.pt"), m)
    rms, relative = distances(read("distances.csv"), state, m)
    proof = precision(read("ref.npz"), task, m["ref"])
    updates, counts = w1.update_rows(read("steps.csv.gz"), task, "fixed4", seed)
    require(all(m[k] == v for k, v in counts.items()), "Training budget differs from step rows")
    return (dict(fields, **counts, rms=rms, relative_distance=relative, ref=proof, params=params,
                 checkpoint_sha256=m["checkpoint_sha256"]), m, updates, read("predictions.jsonl.gz"))



def w1_receipts(repo):
    """Use the published W1 evidence ZIP exactly as stored in Git."""
    path = BASE + "/recipe-robustness/recipe-robustness-results.zip"
    blob = git_blob(repo, W1_RESULTS, path)
    digest = w1.sha(blob)
    expected = git_blob(repo, W1_RESULTS, path + ".sha256").decode().split()[0]
    require(digest == expected, "W1 evidence ZIP differs from its frozen SHA-256")
    record = dict(results_commit=W1_RESULTS, source_commit=W1, archive=path,
                  archive_sha256=digest, receipts=[])
    return ZipFile(io.BytesIO(blob)), record


def check_w1_pairing(archive, manifest, task, seed, current, steps):
    """Match T4 to the actual tied and untied W1 streams, one update at a time."""
    matched = []
    for arm in ("regular8", "fixed4"):
        prefix = f"fits/{task}/{seed}/{arm}/"
        data = {}
        for name in ("fit.json", "completed.json", "steps.csv.gz"):
            data[name] = archive.read(prefix + name)
            require(w1.sha(data[name]) == manifest["sha256"][prefix + name], "Invalid W1 receipt hash")
        prior, seal = (json.loads(data[name]) for name in ("fit.json", "completed.json"))
        fields = dict(task=task, seed=seed, recipe=arm, source_commit=W1)
        require(all(prior[k] == seal[k] == v for k, v in fields.items()), "Unexpected W1 fit identity")
        require(all(seal["sha256"][name] == manifest["sha256"][prefix + name]
                    for name in ("fit.json", "steps.csv.gz", "checkpoint.pt")), "W1 fit seal differs")
        require(prior["checkpoint_sha256"] == seal["sha256"]["checkpoint.pt"], "Wrong W1 checkpoint")
        prior_steps, counts = w1.update_rows(data["steps.csv.gz"], task, arm, seed)
        require(all(prior[k] == value for k, value in counts.items()), "Invalid W1 update counters")
        require(all(prior[k] == current[k] for k in ("initial", "grids_sha256", "labels_sha256"))
                and prior_steps == steps, f"Initialization or ordered stream differs from W1 {prefix}")
        matched.append(dict(task=task, seed=seed, w1_arm=arm, receipt=prefix + "completed.json",
                            receipt_sha256=manifest["sha256"][prefix + "completed.json"],
                            updates_matched=len(steps)))
    return matched


def audit(z, repo, expected, replay):
    manifest, slim = verify_archive(z)
    revision = manifest["source_commit"]
    require(re.fullmatch("[0-9a-f]{40}", revision) and expected in (None, revision), "Unexpected source commit")
    rt = json.loads(z.read("runtime.json"))
    require(rt["source_commit"] == revision and rt["recipes"] == list(ARMS) and rt["tasks"] == list(TASKS)
            and rt["seeds"] == list(SEEDS) and len(rt["gpus"]) == 2 and all("T4" in s for s in rt["gpus"])
            and rt["internet_probe"].startswith("https://") and rt["finished_utc"], "Runtime differs from protocol")
    expected_paths = {f"fits/{t}/{s}/{a}/{k}" for t in TASKS for s in SEEDS for a in ARMS for k in (*FILES, "completed.json")}
    require({p for p in manifest["sha256"] if p.startswith("fits/")} == expected_paths, "Missing or extra fits")
    fits, raw = {}, {}
    historical, w1_verification = w1_receipts(repo)
    with historical, TemporaryDirectory(prefix="tying-dial-audit-") as temp:
        prior_manifest = json.loads(historical.read("manifest.json"))
        require(prior_manifest["source_commit"] == W1, "Unexpected historical source commit")
        generators = archive_sources(z, revision, repo, Path(temp))
        tests, long_ids = w1.fixtures(generators)
        for task in TASKS:
            for seed in SEEDS:
                pairing = None
                for arm in ARMS:
                    fit, m, steps, predictions = verify_fit(z, manifest, slim, task, seed, arm)
                    identity = (m["initial"], m["grids_sha256"], m["labels_sha256"], steps)
                    if pairing is None:
                        w1.verify_stream(task, seed, steps, m, generators, replay)
                        w1_verification["receipts"].extend(
                            check_w1_pairing(historical, prior_manifest, task, seed, m, steps))
                        pairing = identity
                    require(identity == pairing, "Initialization or training stream differs across arms")
                    key = (task, seed, arm)
                    fits[key] = fit
                    raw[key] = w1.prediction_metrics(predictions, task, arm, tests, long_ids)
                print("Verified", task, seed, flush=True)
    require(len({f["checkpoint_sha256"] for f in fits.values()}) == len(fits), "Duplicate checkpoints")
    failed = [dict(task=t, seed=s, recipe=a, calls=int(d)) for (t, s, a), f in fits.items()
              for d, check in f["ref"].items() if not check["passed"]]
    return dict(source_commit=revision, runtime=rt, precision_failures=failed, comparison_complete=not failed,
                archive_type="slim" if slim else "full", w1_pairing=w1_verification, lambda_by_arm=LAMBDAS, seeds=SEEDS,
                test_count=w1.N, bootstrap_replicates=w1.REP,
                replay="all" if replay else "first and last batch plus paired hashes of every batch",
                fits=list(fits.values()), per_task={t: summarize(raw, t, fits) for t in TASKS})


def export_per_seed(summary, path):
    """Transfer-panel results. Score/ratio columns use fractions, including changes."""
    scores = ("score8", "score32", "retention", "native_change_vs_regular", "delta")
    distances = ("rms", "relative_distance")
    fields = ["task", "score_metric", "arm", "lambda", "seed"]
    for name in scores:
        fields.extend((name, name + "_ci95_low", name + "_ci95_high"))
    fields.extend((*distances, "retention_undefined_bootstrap_draws", "fp16_pass8", "fp16_pass32"))
    fits = {(fit["task"], fit["recipe"], fit["seed"]): fit for fit in summary["fits"]}
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for task in TASKS:
            metric = "17x17_maze_path_F1" if task == "maze" else "24bit_exact_sum_carry4"
            for arm in ARMS:
                estimates = summary["per_task"][task]["arms"][arm]
                rows = {k: {r["seed"]: r for r in estimates[k]["per_seed"]} for k in (*scores, *distances)}
                for seed in SEEDS:
                    ref = fits[task, arm, seed]["ref"]
                    row = dict(task=task, arm=arm, seed=seed, score_metric=metric,
                               fp16_pass8=ref["8"]["passed"], fp16_pass32=ref["32"]["passed"])
                    row["lambda"] = summary["lambda_by_arm"][arm]
                    for name in scores:
                        est = rows[name][seed]
                        row[name] = est["mean"]
                        row[name + "_ci95_low"] = est["lo"]
                        row[name + "_ci95_high"] = est["hi"]
                    for name in distances:
                        row[name] = rows[name][seed]["mean"]
                    row["retention_undefined_bootstrap_draws"] = rows["retention"][seed].get("undefined_draws", 0)
                    writer.writerow(row)
    temporary.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("summary.json"))
    p.add_argument("--repo", type=Path, default=HERE)
    p.add_argument("--expect-commit")
    p.add_argument("--replay-training-data", action="store_true")
    args = p.parse_args()
    seed_csv = args.out.with_name("per-seed.csv")
    if args.out.resolve() == seed_csv.resolve():
        p.error("--out names the JSON summary. The audit also writes per-seed.csv beside it.")
    # Reuse W1's fixture generator, mask scorer, minibatch verifier and paired bootstrap.
    with TemporaryDirectory(prefix="w1-audit-helpers-") as tmp:
        path = Path(tmp) / "audit.py"
        path.write_bytes(git_blob(args.repo, W1_RESULTS, BASE + "/recipe-robustness/audit.py"))
        w1 = load_module(path)
        w1.EXITS = (4, 16)
        with ZipFile(args.archive) as archive:
            result = audit(archive, args.repo, args.expect_commit, args.replay_training_data)
        w1.output_json(args.out, result)
        export_per_seed(result, seed_csv)
        print(f"{len(result['fits'])} fits audited. Failed precision checks: {len(result['precision_failures'])}")
