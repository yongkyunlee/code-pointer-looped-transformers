"""Replay the registered stopping policies from Kaggle's raw trace archive."""
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (113, 227, 349, 461)
TASKS = ("addition", "lookup")
CONFIDENCE = (.2, .3, .4, .5, .6, .7, .8, .9, .95, .99)
GATE = (.01, .025, .05, .075, .10, .15, .20, .25, .30, .40, .50, .70, .80, .90, .95)
DEPTHS = {"dense": (4, 8, 12, 16), "ouro": (1, 2, 3, 4),
          "retro4": (1, 2, 3, 4), "retro8": tuple(range(1, 9)),
          "huginn": (1, 2, 4, 8, 16, 24, 32)}


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse_lines(data):
    return [json.loads(line) for line in data.splitlines()]


def base_columns(rows, meta):
    exits = [row["exits"] for row in rows]
    logits = np.asarray([[x["digit_logits"] for x in seq] for seq in exits], dtype=float)
    require(logits.shape == (len(rows), len(meta["depths"]), 10) and np.isfinite(logits).all(),
            "Invalid ten-digit logits")
    numerators = np.exp(logits - logits.max(axis=-1, keepdims=True))
    confidence = 1 / numerators.sum(axis=-1)
    prediction = logits.argmax(axis=-1)
    gold = np.asarray([int(row["answer"]) for row in rows])
    raw_top = np.asarray([[x["raw_top"] for x in seq] for seq in exits])
    digit_ids = np.asarray([row["digit_ids"] for row in rows])
    correct = prediction == gold[:, None]
    raw_correct = raw_top == digit_ids[np.arange(len(rows)), gold][:, None]
    changes = np.asarray([[x["state_change"] for x in seq] for seq in exits], dtype=float)
    require(np.isnan(changes[:, 0]).all() and np.isfinite(changes[:, 1:]).all()
            and (changes[:, 1:] >= 0).all(), "Invalid relative state changes")
    gate = np.asarray([[x["gate"] for x in seq] for seq in exits], dtype=float)
    if meta["name"] == "ouro":
        require(np.isfinite(gate).all() and (gate >= 0).all() and (gate <= 1).all()
                and (np.diff(gate, axis=1) >= 0).all() and (gate[:, -1] == 1).all(),
                "Invalid Ouro cumulative gate probabilities")
    else:
        require(np.isnan(gate).all(), "Gate on model without a gate")
    return Trace(meta, correct, raw_correct, prediction, confidence, changes, gate)


@dataclass
class Trace:
    meta: dict
    correct: np.ndarray
    raw_correct: np.ndarray
    prediction: np.ndarray
    confidence: np.ndarray
    changes: np.ndarray
    gate: np.ndarray

    def run(self, rule, parameter=None):
        n, k = self.correct.shape
        depths = np.asarray(self.meta["depths"])
        if rule in ("reference", "constant"):
            index = k - 1 if rule == "reference" else list(depths).index(parameter)
            selected = np.full(n, index)
            fired = np.zeros(n, dtype=bool)
        else:
            matches = np.zeros((n, k), dtype=bool)
            if rule == "oracle":
                matches = self.correct
            elif rule == "agreement":
                matches[:, 1:] = self.prediction[:, 1:] == self.prediction[:, :-1]
            elif rule == "state":
                small = self.changes <= .05
                matches[:, 2:] = small[:, 1:-1] & small[:, 2:]
            elif rule == "confidence":
                matches = self.confidence >= parameter
            elif rule == "gate":
                matches = self.gate >= parameter
            else:
                raise ValueError(rule)
            fired = matches.any(axis=1)
            fallback = 0 if rule == "oracle" else k - 1
            selected = np.where(fired, matches.argmax(axis=1), fallback)
        at = (np.arange(n), selected)
        depth = depths[selected]
        readouts = selected + 1 if rule in ("confidence", "agreement") else np.ones(n, dtype=int)
        blocks = self.meta["prelude"] + depth * self.meta["per_depth"] + readouts * self.meta["coda"]
        outcome = dict(accuracy=self.correct[at], blocks=blocks, depth=depth, earlier=selected < k-1,
                       unrestricted_accuracy=self.raw_correct[at], readouts=readouts)
        if rule in ("state", "agreement", "confidence", "gate"):
            outcome["fired"] = fired
        return outcome


def calibrate(trace):
    """Select on calibration rows only. Use integer sums for exact utility ties."""
    model = trace.meta
    reference = model["prelude"] + model["depths"][-1] * model["per_depth"] + model["coda"]
    grids = {"constant": model["depths"], "confidence": CONFIDENCE}
    if model["name"] == "ouro":
        grids["gate"] = GATE
    trials = {}
    selected = {}
    for rule, grid in grids.items():
        records = []
        scores = []
        for value in grid:
            observation = trace.run(rule, value)
            correct = int(sum(observation["accuracy"]))
            blocks = int(sum(observation["blocks"]))
            acc, cost = observation["accuracy"].mean(), observation["blocks"].mean()
            records.append(dict(parameter=value, accuracy=float(acc), blocks=float(cost),
                                utility=float(acc - .1 * cost / reference)))
            scores.append((10 * reference * correct - blocks, -blocks))
        winner = max(range(len(scores)), key=scores.__getitem__)
        selected[rule] = grid[winner]
        trials[rule] = records
    return selected, trials


class StratifiedIntervals:
    """Reuse each paired resample for every rule and checkpoint."""
    def __init__(self, rows):
        rng = np.random.default_rng(3721)
        draws = 2000
        n = len(rows)
        weights = np.zeros((draws, n))
        for seed in SEEDS:
            for task in TASKS:
                idx = [i for i, row in enumerate(rows) if row["seed"] == seed and row["task"] == task]
                size = len(idx)
                sampled = rng.integers(size, size=(draws, size))
                offset = np.arange(draws)[:, None] * size
                counts = np.bincount((offset + sampled).ravel(), minlength=draws * size)
                weights[:, idx] = counts.reshape(draws, size)
        groups = {"overall": np.arange(n)}
        groups.update({("by_seed", str(seed)): [i for i, r in enumerate(rows) if r["seed"] == seed]
                       for seed in SEEDS})
        groups.update({("by_task", task): [i for i, r in enumerate(rows) if r["task"] == task]
                       for task in TASKS})
        self.groups = [(name, indices, weights[:, indices])
                       for name, indices in groups.items()]

    def describe(self, fields):
        names = list(fields)
        values = np.column_stack([fields[name] for name in names]).astype(float)
        result = {"by_seed": {}, "by_task": {}}
        for group, indices, weights in self.groups:
            sample = values[indices]
            reps = np.einsum("ij,jk->ik", weights, sample, optimize=False) / len(indices)
            lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
            stats = {key: dict(mean=float(avg), lo=float(low), hi=float(high))
                     for key, avg, low, high in zip(names, sample.mean(axis=0), lo, hi)}
            if group == "overall":
                result[group] = stats
            else:
                result[group[0]][group[1]] = stats
        return result


def with_differences(outcome, baselines):
    result = dict(outcome)
    for name, base in baselines.items():
        for key in ("accuracy", "blocks"):
            result[f"{key}_minus_{name}"] = outcome[key].astype(float) - base[key]
    return result


def analyze_model(calibration, test, meta, intervals):
    params, trials = calibrate(base_columns(calibration, meta))
    trace = base_columns(test, meta)
    adaptive = ["confidence", "agreement", "state"]
    if meta["name"] == "ouro":
        adaptive.append("gate")
    rule_order = ["reference", "oracle", "constant", *adaptive]
    results = {rule: trace.run(rule, params.get(rule)) for rule in rule_order}
    baselines = {r: results[r] for r in ("reference", "constant", "oracle")}
    for result in results.values():
        require(np.all(result["accuracy"] <= baselines["oracle"]["accuracy"]), "Oracle bound violated")
    rules = {r: intervals.describe(with_differences(outcome, baselines)) for r, outcome in results.items()}
    for rule, outcomes in results.items():
        histograms = {}
        for task in TASKS:
            counts = Counter(int(depth) for depth, case in zip(outcomes["depth"], test)
                             if case["task"] == task)
            histograms[task] = {str(d): counts[d] for d in meta["depths"]}
        rules[rule]["exit_counts_by_task"] = histograms
    fixed = {str(d): intervals.describe(with_differences(trace.run("constant", d), baselines))
             for d in meta["depths"]}
    digit_counts = {str(d): np.bincount(trace.prediction[:, i], minlength=10).tolist()
                    for i, d in enumerate(meta["depths"])}
    # In each registered seed/task stratum all digits occur equally often.
    # A random permutation gives any row a particular digit with probability 1/10.
    distinct = np.array([len(set(row)) for row in trace.prediction])
    shuffled = distinct / 10
    observed = results["oracle"]["accuracy"]
    oracle_control = intervals.describe(dict(observed=observed, shuffled_expectation=shuffled,
                                             observed_minus_shuffled=observed - shuffled))
    final_tokens = Counter(row["exits"][-1]["raw_top"] for row in test)
    unconstrained_digits = {str(d): sum(row["exits"][i]["raw_top"] in row["digit_ids"] for row in test)
                            for i, d in enumerate(meta["depths"])}
    winner = max(adaptive, key=lambda r: (int(sum(results[r]["accuracy"])), -int(sum(results[r]["blocks"]))))
    return (dict(rules=rules, fixed_depths=fixed, parameters=params, calibration_grid=trials,
                 closest_practical_on_test=winner, test_digit_counts_by_depth=digit_counts,
                 oracle_label_permutation_control=oracle_control,
                 unrestricted_final_token_counts={str(k): v for k, v in sorted(final_tokens.items())},
                 unrestricted_top_is_digit_by_depth=unconstrained_digits), results)


CHECKPOINTS = {
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3", (0, 1, 0)),
    "retro4": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e", (4, 6, 4)),
    "retro8": ("smcleish/Recurrent-Llama-3.2-train-recurrence-8", "45f95e3b88202225e9f948db4441a188b38e7d15", (4, 6, 4)),
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", (0, 24, 0)),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c", (2, 4, 2)),
}
CORPUS_HASH = "d41f6a7106700ca2c215dcadb6035be1203cc7b596d8950ebba4bedaddcbb1bf"


def verify_corpus(data):
    import re

    require(digest(data) == CORPUS_HASH, "Unexpected corpus hash")
    rows = parse_lines(data)
    require(len(set(row["prompt"] for row in rows)) == len(rows), "Duplicate prompt")
    require(len(set(row["id"] for row in rows)) == len(rows), "Duplicate ID")
    counts = Counter()
    for row in rows:
        prompt = row["prompt"]
        if row["task"] == "addition":
            match = re.fullmatch(r"What is the last digit of (\d+) \+ (\d+)\?\nAnswer:", prompt)
            require(match, prompt)
            answer = sum(map(int, match.groups())) % 10
        else:
            pairs, ask = prompt.split(". What digit is assigned to ")
            match = re.fullmatch(r"(\w+)\?\nAnswer:", ask)
            entries = dict(pair.split("=") for pair in pairs.split(", "))
            require(match and len(entries) == 5, prompt)
            answer = int(entries[match[1]])
        require(str(answer) == row["answer"], f'Incorrect answer key for {row["id"]}')
        counts[row["seed"], row["task"], row["split"], answer] += 1
    expected = {(s, t, split, a): n for s in SEEDS for t in TASKS for a in range(10)
                for split, n in (("calibration", 1), ("test", 3))}
    require(counts == expected, "Missing, extra, or unbalanced corpus strata")
    return rows


def verify_archive(archive):
    names = archive.namelist()
    require(len(set(names)) == len(names), "Duplicate archive member")
    run = json.loads(archive.read("run.json"))
    require(run["exit_codes"] == dict.fromkeys(CHECKPOINTS, 0), "Incomplete notebook run")
    require(len(run["cards"]) == 2 and all("T4" in card for card in run["cards"]), "Expected two T4s")
    require(run["seconds"] > 0, "Invalid run duration")
    for name in ("worker.py", "build_corpus.py", "PREREGISTRATION.md", "corpus.jsonl", "build.py"):
        data = archive.read("source/" + name)
        require(data == (HERE / name).read_bytes(), "Source mismatch: " + name)
        require(run["sources"][name] == digest(data), "Invalid source hash: " + name)
    return run, verify_corpus(archive.read("source/corpus.jsonl"))


def verify_model(archive, name, corpus, worker_hash):
    meta = json.loads(archive.read(f"{name}.meta.json"))
    repo, revision, layout = CHECKPOINTS[name]
    require(meta["name"] == name and meta["repo"] == repo, "Unexpected checkpoint ID")
    require(all(meta[k] == revision for k in ("revision", "code_revision", "tokenizer_revision")),
            "Unexpected revision: " + name)
    depths = list(DEPTHS[name])
    require(meta["depths"] == depths, "Wrong exit grid: " + name)
    require(tuple(meta[k] for k in ("prelude", "per_depth", "coda")) == layout,
            "Decoder block counts disagree with pinned layout")
    require("T4" in meta["gpu"] and meta["dtype"] == "float16", "Unexpected runtime hardware or dtype")
    require(meta["source_sha256"] == worker_hash and meta["corpus_sha256"] == CORPUS_HASH,
            "Wrong executed input or source")
    validation = meta["validation"]
    require([v["depth"] for v in validation] == [depths[0], depths[-1]], "Missing reference checks")
    require(all(v["passed"] is True and v["top1_matches"] is True and
                np.isfinite(v["max_abs_error"]) and v["max_abs_error"] >= 0 for v in validation),
            "FP16 reference checks failed")
    validation_data = archive.read(name + ".validation.npz")
    require(digest(validation_data) == meta["validation_sha256"], "Invalid reference-vector checksum")
    require(meta["transformers"] == "4.55.0", "Unexpected Transformers version")
    with np.load(io.BytesIO(validation_data), allow_pickle=False) as vectors:
        for check in validation:
            depth = check["depth"]
            require(check["native_blocks"] == layout[0] + layout[1]*depth + layout[2],
                    "Hooked native block count disagrees with model layout")
            native = vectors[f"native_{depth}"]
            readout = vectors[f"readout_{depth}"]
            require(native.ndim == 1 and native.shape == readout.shape and
                    np.isfinite(native).all() and np.isfinite(readout).all(),
                    "Invalid native reference vector")
            require(np.allclose(readout, native, rtol=.001, atol=.002) and
                    np.argmax(readout) == np.argmax(native), "Independent logit parity failed")
            maximum_error = float(np.abs(readout-native).max())
            require(maximum_error == check["max_abs_error"], "Incorrect error receipt")
    require(meta["validation_prompt"] not in {r["prompt"] for r in corpus}, "Validation is in corpus")
    raw = archive.read(name + ".jsonl.gz")
    require(digest(raw) == meta["rows_sha256"], "Rows hash mismatch: " + name)
    rows = parse_lines(gzip.decompress(raw))
    require(len(rows) == len(corpus) == meta["records"], "Wrong prompt count: " + name)
    keyed = {r["id"]: r for r in rows}
    require(len(rows) == len(keyed), "Duplicate trace")
    ordered = []
    for case in corpus:
        row = keyed[case["id"]]
        require(all(row[k] == v for k, v in case.items()), "Corpus and trace disagree: " + case["id"])
        tokens = row["prompt_ids"] + row["digit_ids"]
        require(all(type(t) is int and t >= 0 for t in tokens) and len(row["prompt_ids"]) > 0
                and len(row["digit_ids"]) == len(set(row["digit_ids"])) == 10, "Invalid token IDs")
        require([x["depth"] for x in row["exits"]] == depths, "Missing or duplicated exit")
        require(all(type(x["raw_top"]) is int and x["raw_top"] >= 0 for x in row["exits"]),
                "Invalid unrestricted top token")
        ordered.append(row)
    return meta, ordered


def audit(path):
    with zipfile.ZipFile(path) as archive:
        run, corpus = verify_archive(archive)
        test = [r for r in corpus if r["split"] == "test"]
        intervals = StratifiedIntervals(test)
        sibling_inputs = None
        models, outcomes = {}, {}
        for name in CHECKPOINTS:
            meta, rows = verify_model(archive, name, corpus, run["sources"]["worker.py"])
            if name in ("retro4", "retro8", "dense"):
                tokens = [(r["prompt_ids"], r["digit_ids"]) for r in rows]
                if sibling_inputs is None:
                    sibling_inputs = tokens
                require(tokens == sibling_inputs, "Llama siblings received different token sequences")
            split_rows = {s: [r for r in rows if r["split"] == s] for s in ("calibration", "test")}
            models[name], outcomes[name] = analyze_model(split_rows["calibration"], split_rows["test"],
                                                        meta, intervals)
            if name == "huginn":
                # Byte-level BPE vocabulary entries for a single ASCII space plus
                # digit 0..9, from tokenizer.json at the registered Huginn revision.
                # File SHA-256: 9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308
                spaced_digits = (349, 345, 402, 532, 643, 742, 893, 1048, 1056, 1160)
                counts = {}
                for i, depth in enumerate(meta["depths"]):
                    tops = [r["exits"][i]["raw_top"] for r in split_rows["test"]]
                    counts[str(depth)] = dict(
                        predicted=sum(token in spaced_digits for token in tops),
                        correct=sum(token == spaced_digits[int(r["answer"])]
                                    for token, r in zip(tops, split_rows["test"])))
                models[name]["unrestricted_space_prefixed_digit_by_depth"] = counts
            models[name]["receipt"] = meta
        for name, arms in outcomes.items():
            if name == "dense":
                continue
            comparisons = {}
            for rule, result in arms.items():
                if rule not in outcomes["dense"]:
                    continue
                base = {"regular_reference": outcomes["dense"]["reference"],
                        "regular_same_rule": outcomes["dense"][rule]}
                delta = {k: v for k, v in with_differences(result, base).items() if "_minus_" in k}
                comparisons[rule] = intervals.describe(delta)
            models[name]["versus_regular"] = comparisons
    return dict(archive_sha256=digest(path.read_bytes()), run=run, corpus_sha256=CORPUS_HASH,
                calibration_prompts=len(corpus)-len(test), test_prompts=len(test),
                seed_panels=list(SEEDS), tasks=list(TASKS), bootstrap_draws=2000,
                bootstrap_seed=3721, models=models)


def print_example(archive, prompt_id):
    """Disclose the full sequence on an illustrative prompt selected for the write-up."""
    with zipfile.ZipFile(archive) as evidence:
        for name in CHECKPOINTS:
            rows = parse_lines(gzip.decompress(evidence.read(name + ".jsonl.gz")))
            row = next((r for r in rows if r["id"] == prompt_id), None)
            require(row is not None, f"Unknown prompt: {prompt_id}")
            predictions = [int(np.argmax(x["digit_logits"])) for x in row["exits"]]
            print(json.dumps(dict(model=name, id=prompt_id, prompt=row["prompt"], answer=row["answer"],
                                  depths=DEPTHS[name], predictions=predictions)))


def write_seed_csv(summary, path):
    columns = ["model", "rule", "seed", "test_prompts", "correct", "accuracy", "accuracy_lo95",
               "accuracy_hi95", "mean_blocks", "blocks_lo95", "blocks_hi95"]
    n = summary["test_prompts"] // len(summary["seed_panels"])
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for name, model in summary["models"].items():
            for rule, policy in model["rules"].items():
                for seed, metrics in policy["by_seed"].items():
                    accuracy = metrics["accuracy"]
                    values = [record[k] for record in (accuracy, metrics["blocks"])
                              for k in ("mean", "lo", "hi")]
                    writer.writerow([name, rule, seed, n, round(n * accuracy["mean"]),
                                     *(f"{number:.6f}" for number in values)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "summary.json")
    parser.add_argument("--per-seed", type=Path, help="Write rule-by-seed results and intervals as CSV")
    parser.add_argument("--example", metavar="PROMPT_ID", help="Print all digit predictions for this prompt")
    args = parser.parse_args()
    summary = audit(args.archive)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.per_seed is not None:
        write_seed_csv(summary, args.per_seed)
    if args.example:
        print_example(args.archive, args.example)
    print(f"Verified {len(summary['models'])} checkpoints on {summary['test_prompts']} test prompts.")
