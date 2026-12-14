"""Re-score the archived generations and recompute paired statistics from raw states."""
import argparse
import csv
import hashlib
import random
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from prompts import MAX_NEW_TOKENS, PROMPTS, TRACE_DEPTH, classify


SEEDS = (17, 29, 43)
IDS = tuple(PROMPTS)
GRID = {
    "ouro": (1, 2, 3, 4, 6, 8, 16, 32),
    "huginn": (1, 4, 8, 16, 32, 64, 128),
    "qwen": (1, 2, 4, 8),
}
REFERENCE = {"ouro": 4, "huginn": 32, "qwen": 1}
WIDTH = {"ouro": 2048, "huginn": 5280, "qwen": 1536}
SHA = {
    "ouro": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "huginn": "bb6621b65e90b6a4b9b29ef88dc83866d450470c",
    "qwen": "8faed761d45a263340a0528343f099c05c9a4323",
}
LABELS = ("correct", "wrong", "repetitive", "broken")
BOOT_SEED = 20261121
BOOT_DRAWS = 10000
EXAMPLE_IDS = ("F01", "A01", "A06", "F06")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def member(z, basename):
    names = [s for s in z.namelist() if Path(s).name == basename]
    require(len(names) == 1, f"Expected one {basename}, found {names}")
    return z.read(names[0])


def arms(model):
    return ("plain", "damped") if model == "qwen" else ("plain",)


def load(path):
    data = {}
    with zipfile.ZipFile(path) as archive:
        run = json.loads(member(archive, "run.json"))
        require(run["exit_codes"] == {m: 0 for m in GRID} and len(run["cards"]) == 2 and
                all("T4" in name for name in run["cards"]), "Unfinished run or unexpected hardware")
        for name in ("adapters.py", "worker.py", "prompts.py", "PREREGISTRATION.md"):
            local = Path(__file__).with_name(name).read_bytes()
            require(archive.read("source/" + name) == local, f"Executed and tracked versions of {name} differ")
        for model in GRID:
            lines = member(archive, f"{model}.jsonl").decode().splitlines()
            rows = [json.loads(line) for line in lines]
            states = np.load(io.BytesIO(member(archive, f"{model}-states.npy")), allow_pickle=False)
            receipt = json.loads(member(archive, f"{model}-receipt.json"))
            data[model] = validate(model, rows, states, receipt)
            data[model]["run"] = run
    for pid in IDS:
        reference = data["ouro"]["prompts"][pid]
        for model in ("huginn", "qwen"):
            other = data[model]["prompts"][pid]
            require((reference["text"], reference["gold"]) == (other["text"], other["gold"]),
                    f"Different prompt or gold between models for {pid}")
    return data


def validate(model, rows, states, receipt):
    result = dict(generation={}, trace={}, layer={}, prompts={}, receipt=receipt, states=states)
    require(receipt["revision"] == SHA[model], f"Checkpoint mismatch for {model}")
    require(states.ndim == 2 and states.dtype == np.float16, f"Invalid state matrix for {model}")
    require(states.shape[1] == WIDTH[model], f"Unexpected state dimension for {model}: {states.shape}")
    max_depth = TRACE_DEPTH[model]
    expected_seeds = list(SEEDS) if model == "huginn" else [SEEDS[0]]
    require(receipt["grid"] == list(GRID[model]) and receipt["trace_depth"] == max_depth and
            receipt["executed_seeds"] == expected_seeds and receipt["max_new_tokens"] == MAX_NEW_TOKENS,
            f"Unexpected execution settings for {model}")
    require(receipt["state_shape"] == list(states.shape) and receipt["rows"] == len(rows),
            f"Receipt disagrees with raw evidence for {model}")
    require("T4" in receipt["gpu"] and receipt["transformers"] == "4.55.0" and receipt["dtype"] == "float16",
            f"Unexpected runtime for {model}")
    parity = receipt["parity"]
    checks = {"ouro": {"1", "4", "5"}, "huginn": {"1", "32"}, "qwen": {"1", "2"}}[model]
    require(parity["revision"] == SHA[model] and
            set(parity["native_top1_matches"]) == set(parity["native_max_abs_error"]) == checks and
            all(value is True for value in parity["native_top1_matches"].values()) and
            all(np.isfinite(value) for value in parity["native_max_abs_error"].values()),
            f"Missing native parity check for {model}")
    used = set()
    for row in rows:
        kind, pid = row["kind"], row["prompt_id"]
        require(row["model"] == model and pid in IDS, f"Unexpected row for {model}: {pid}")
        if kind == "prompt":
            require(pid not in result["prompts"] and row["token_ids"] and row["text"] == PROMPTS[pid]["text"], f"Invalid prompt {pid}")
            digest = hashlib.sha256(row["text"].encode()).hexdigest()
            require(row["gold"] == PROMPTS[pid]["aliases"][0] and row["sha256"] == receipt["prompts_sha256"][pid] == digest,
                    f"Prompt manifest disagreement for {model}/{pid}")
            result["prompts"][pid] = row
            continue
        require(kind in ("generation", "trace", "layer"), f"Unknown kind {kind}")
        key = row["arm"], row["seed"], pid, row["depth"]
        require(key not in result[kind], f"Duplicate {kind}/{key}")
        require(key[0] in arms(model) and key[1] in SEEDS, f"Invalid group {key}")
        reused = None if model == "huginn" or key[1] == SEEDS[0] else SEEDS[0]
        require(row["reused_seed"] == reused, f"Invalid seed provenance {key}")
        depth = key[-1]
        if kind == "generation":
            label, answer_key = classify(pid, row["text"])
            require((label, answer_key) == (row["label"], row["answer_key"]), f"Rubric mismatch {key}")
            length = len(row["token_ids"])
            require(label in LABELS and depth in GRID[model] and 0 < length <= MAX_NEW_TOKENS, f"Invalid answer {key}")
            require(row["stop"] in ("eos", "newline", "limit") and
                    (row["stop"] != "limit" or length == MAX_NEW_TOKENS), f"Invalid decoding stop {key}")
        else:
            idx = row["state_index"]
            require(isinstance(idx, int) and 0 <= idx < len(states), f"Missing raw state {key}")
            used.add(idx)
            if kind == "layer":
                require(model == "qwen" and key[0] == "plain" and 1 <= depth <= 28, f"Invalid layer {key}")
            else:
                require(1 <= depth <= max_depth and row["top_id"] >= 0 and
                        np.isfinite(row["margin"]) and row["margin"] >= 0, f"Invalid readout {key}")
        result[kind][key] = row

    require(len(result["prompts"]) == len(IDS), f"Incomplete input manifest for {model}")
    groups = len(arms(model)) * len(SEEDS) * len(IDS)
    require(len(result["generation"]) == groups * len(GRID[model]), f"Missing answers for {model}")
    require(len(result["trace"]) == groups * max_depth, f"Missing readouts for {model}")
    expected_layers = 28 * len(SEEDS) * len(IDS) if model == "qwen" else 0
    require(len(result["layer"]) == expected_layers, f"Incomplete native layer trajectory for {model}")
    measured_states = len(expected_seeds) * len(IDS) * (len(arms(model)) * max_depth + (28 if model == "qwen" else 0))
    require(len(states) == measured_states, f"Unexpected number of unique states for {model}")
    require(used == set(range(len(states))), f"Unreferenced state vectors for {model}")
    for i in range(0, len(states), 512):
        require(np.isfinite(states[i:i+512]).all(), f"Nonfinite {model} states at block {i}")
    for key, row in result["generation"].items():
        require(row["token_ids"][0] == result["trace"][key]["top_id"],
                f"Dense pass and generation disagree at {model}/{key}")
    if model == "qwen":
        for pid in IDS:
            for seed in SEEDS:
                plain = result["generation"]["plain", seed, pid, 1]
                damped = result["generation"]["damped", seed, pid, 1]
                require(plain["token_ids"] == damped["token_ids"] and plain["text"] == damped["text"],
                        f"Qwen damping changed the native output for {pid}")
    # Reused deterministic outputs are bookkeeping rows, not independent seed measurements.
    if model != "huginn":
        for kind, fields in (("generation", ["text", "token_ids"]), ("trace", ["state_index", "top_id", "margin"]),
                             ("layer", ["state_index"])):
            for (arm, seed, pid, depth), row in result[kind].items():
                if seed == SEEDS[0]:
                    continue
                base = result[kind][arm, SEEDS[0], pid, depth]
                require(row.get("reused_seed") == SEEDS[0] and all(row[k] == base[k] for k in fields),
                        f"Deterministic seed mismatch {model}/{kind}/{seed}/{pid}/{depth}")
    return result


def relative_step(previous, current):
    denominator = np.linalg.norm(previous, axis=-1)
    require(np.all(denominator > 0), "Relative step from zero-length state")
    return np.linalg.norm(current - previous, axis=-1) / denominator


def trajectories(model_data, arm, seed, pid, max_depth):
    rows = [model_data["trace"][arm, seed, pid, d] for d in range(1, max_depth + 1)]
    indices = [row["state_index"] for row in rows]
    states = model_data["states"][indices].astype(np.float64)
    steps = relative_step(states[:-1], states[1:])
    return states, np.array([row["top_id"] for row in rows]), steps


def boot(values):
    """Equal-weight prompts. Rows with no eligible observation are excluded."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"n_prompts": 0, "mean": None, "ci95": None}
    draw = np.random.default_rng(BOOT_SEED).integers(0, len(a), size=(BOOT_DRAWS, len(a)))
    ci = np.quantile(a[draw].mean(axis=1), (0.025, 0.975))
    return {"n_prompts": len(a), "mean": float(a.mean()), "ci95": list(ci)}


def paired(values):
    """Array [seed,prompt]. Condition on these seeds; bootstrap prompt clusters."""
    a = np.asarray(values, dtype=float)
    require(a.shape == (len(SEEDS), len(IDS)), "Malformed metric panel")
    n = np.isfinite(a).sum(axis=0)
    pooled = np.divide(np.nansum(a, axis=0), n, out=np.full(len(IDS), np.nan), where=n > 0)
    return {"prompt_mean": boot(pooled), "seeds": {s: boot(a[i]) for i, s in enumerate(SEEDS)}}


def motion_at_changes(model, model_data, arm):
    grid, ref = GRID[model], REFERENCE[model]
    stop = TRACE_DEPTH[model]
    events_metrics = ("first_token_change_rate", "first_token_change_depth", "step_at_first_token_change",
                      "stable_mean_for_flipped_prompts", "first_token_step_for_stable_comparison",
                      "first_token_step_minus_stable_mean", "first_answer_change_rate", "move_at_first_sampled_answer_change")
    metrics = {k: np.full((len(SEEDS), len(IDS)), np.nan) for k in events_metrics}
    examples = []

    def record(name, s, i, value):
        if name not in metrics:
            metrics[name] = np.full((len(SEEDS), len(IDS)), np.nan)
        metrics[name][s, i] = value

    for s, seed in enumerate(SEEDS):
        for i, pid in enumerate(IDS):
            states, top, steps = trajectories(model_data, arm, seed, pid, stop)
            if model != "qwen":
                record("mean_step_25_32", s, i, steps[25-2:32-1].mean())
                for depth in (32, 64, 96):
                    record(f"relative_distance_{depth}_to_128", s, i, relative_step(states[-1], states[depth-1]))
                record("mean_step_121_128", s, i, steps[121-2:128-1].mean())

            # At index j, the adjacent transition ends at depth j+2.
            changed = top[ref:] != top[ref-1:-1]
            post_steps = steps[ref-1:]
            first = np.flatnonzero(changed)
            record("first_token_change_rate", s, i, bool(first.size))
            event = {"seed": seed, "prompt_id": pid}
            if first.size:
                j = int(first[0])
                event.update(token_flip_depth=ref+j+1, token_step=float(post_steps[j]))
                record("first_token_change_depth", s, i, ref+j+1)
                record("step_at_first_token_change", s, i, post_steps[j])
                if (~changed).any():
                    stable = post_steps[~changed].mean()
                    event.update(stable_step_mean=float(stable))
                    record("stable_mean_for_flipped_prompts", s, i, stable)
                    record("first_token_step_for_stable_comparison", s, i, post_steps[j])
                    record("first_token_step_minus_stable_mean", s, i, post_steps[j] - stable)
            depths = [d for d in grid if d >= ref]
            answers = [model_data["generation"][arm, seed, pid, d]["answer_key"] for d in depths]
            grid_change = next(((left, right) for left, right, a, b in
                                zip(depths, depths[1:], answers, answers[1:]) if a != b), None)
            record("first_answer_change_rate", s, i, grid_change is not None)
            if grid_change:
                left, right = grid_change
                move = relative_step(states[left-1], states[right-1])
                event.update(answer_flip_interval=[left, right], endpoint_move=float(move))
                record("move_at_first_sampled_answer_change", s, i, move)
            if pid in EXAMPLE_IDS:
                event["generations"] = [
                    {k: model_data["generation"][arm, seed, pid, d][k] for k in ("depth", "text", "label")}
                    for d in grid
                ]
                event["first_dense_flip"] = None
                if first.size:
                    end = event["token_flip_depth"]
                    event["first_dense_flip"] = [
                        {k: model_data["trace"][arm, seed, pid, d][k] for k in ("depth", "top_id", "top_text")}
                        for d in (end - 1, end)
                    ]
            examples.append(event)
    summary = {name: paired(a) for name, a in metrics.items()}
    return summary, metrics, examples


def project(states):
    centered = states.astype(np.float64)
    centered -= centered.mean(axis=0)
    # At most 128 points in several thousand dimensions. The sample Gram
    # matrix returns the same component scores as a full centered SVD.
    eigvals, axes = np.linalg.eigh(centered @ centered.T)
    eigen = eigvals[::-1].clip(0)
    score = axes[:, ::-1][:, :2] * np.sqrt(eigen[:2])
    for axis in score.T:
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1
    fraction = float(eigen[:2].sum() / eigen.sum()) if eigen.sum() else 0.0
    return score, fraction


def summarize(data):
    report = {"bootstrap_seed": BOOT_SEED, "bootstrap_draws": BOOT_DRAWS, "models": {}, "comparisons": {}}
    report["kaggle_run"] = data["ouro"]["run"]
    report["execution"] = {}
    report["pca_variance_fraction_first_prompt_seed"] = {}
    late_steps = {}
    changes = {}
    for model in GRID:
        by_arm = {}
        receipt = data[model]["receipt"]
        report["execution"][model] = {k: receipt[k] for k in
                                      ("revision", "gpu", "dtype", "transformers", "rows", "state_shape", "executed_seeds")}
        report["execution"][model]["native_max_abs_error"] = max(receipt["parity"]["native_max_abs_error"].values())
        source = "layer" if model == "qwen" else "trace"
        last = 28 if source == "layer" else TRACE_DEPTH[model]
        points = [data[model][source]["plain", SEEDS[0], IDS[0], d]["state_index"] for d in range(1, last+1)]
        _, variance = project(data[model]["states"][points])
        report["pca_variance_fraction_first_prompt_seed"][model] = variance
        for arm in arms(model):
            grid, ref = GRID[model], REFERENCE[model]
            gen = data[model]["generation"]
            depths = {}
            scores = {}
            for d in grid:
                labels = np.array([[gen[arm, s, pid, d]["label"] for pid in IDS] for s in SEEDS])
                scores[d] = (labels == "correct").astype(int)
                depths[d] = {"accuracy": paired(scores[d]),
                             "failure_counts": {s: dict(Counter(labels[j].tolist())) for j, s in enumerate(SEEDS)}}
            last = max(grid)
            delta = scores[last] - scores[ref]
            changes[model, arm] = delta
            timing, raw, events = motion_at_changes(model, data[model], arm)
            if model != "qwen":
                late_steps[model] = raw
            by_arm[arm] = {"reference": ref, "depths": depths, "change_accuracy": paired(delta),
                           "paired_losses": {s: int((delta[i] < 0).sum()) for i, s in enumerate(SEEDS)},
                           "paired_gains": {s: int((delta[i] > 0).sum()) for i, s in enumerate(SEEDS)},
                           "timing": timing, "events": events}
        report["models"][model] = by_arm
    for name in ("relative_distance_64_to_128", "mean_step_25_32", "mean_step_121_128"):
        report["comparisons"]["ouro_minus_huginn_" + name] = paired(late_steps["ouro"][name] - late_steps["huginn"][name])
    report["comparisons"]["qwen_damped_minus_plain_accuracy_change"] = paired(changes["qwen", "damped"] - changes["qwen", "plain"])
    return report


def ballot_key(prompt_id, text):
    return hashlib.sha256(json.dumps([prompt_id, text], ensure_ascii=False).encode()).hexdigest()[:24]


def ballot(data):
    # One judgment per distinct prompt and exact decoded text. A hash supports
    # joining after blinding without disclosing checkpoint, seed, depth or score.
    items = {}
    for model in data.values():
        for row in model["generation"].values():
            pid, text = row["prompt_id"], row["text"]
            key = ballot_key(pid, text)
            if key not in items:
                items[key] = {"key": key, "prompt": PROMPTS[pid]["text"],
                              "gold": PROMPTS[pid]["aliases"][0], "response": text,
                              "reader_label": "", "classifier": row["label"], "count": 0}
            item = items[key]
            require(item["response"] == text and item["classifier"] == row["label"], "Ballot key collision")
            item["count"] += 1
    return items


def write_ballot(data, path):
    rows = list(ballot(data).values())
    random.Random(BOOT_SEED).shuffle(rows)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "prompt", "gold", "response", "reader_label"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def review(data, path):
    items = ballot(data)
    with path.open(newline="", encoding="utf-8") as f:
        judgments = list(csv.DictReader(f))
    keys = [r["key"] for r in judgments]
    require(len(keys) == len(set(keys)) and set(keys) == set(items), "Incomplete or duplicated reader ballot")
    confusion, weighted = Counter(), Counter()
    differences = []
    reader_labels = {}
    for row in judgments:
        item = items[row["key"]]
        require(all(row[k] == item[k] for k in ("prompt", "gold", "response")), "Reader ballot has altered text")
        label = row["reader_label"].strip().lower()
        require(label in LABELS, "Missing or invalid reader label for " + row["key"])
        cell = f"{item['classifier']}/{label}"
        reader_labels[row["key"]] = label
        confusion[cell] += 1
        weighted[cell] += item["count"]
        if label != item["classifier"]:
            differences.append(dict(key=row["key"], classifier=item["classifier"], reader=label, rows=item["count"]))
    models = {}
    for model, grid in GRID.items():
        models[model] = {}
        for arm in arms(model):
            depths, correct = {}, {}
            for depth in grid:
                labels = np.array([
                    [reader_labels[ballot_key(pid, data[model]["generation"][arm, seed, pid, depth]["text"])]
                     for pid in IDS] for seed in SEEDS
                ])
                correct[depth] = (labels == "correct").astype(int)
                counts = {seed: {label: int((labels[i] == label).sum()) for label in LABELS}
                          for i, seed in enumerate(SEEDS)}
                depths[depth] = {"failure_counts": counts, "accuracy": paired(correct[depth])}
            ref = REFERENCE[model]
            delta = correct[max(grid)] - correct[ref]
            models[model][arm] = {
                "reference": ref, "endpoint": max(grid), "depths": depths,
                "change_accuracy": paired(delta),
                "paired_losses": {s: int((delta[i] < 0).sum()) for i, s in enumerate(SEEDS)},
                "paired_gains": {s: int((delta[i] > 0).sum()) for i, s in enumerate(SEEDS)},
            }
    return {"unique_answers": len(keys), "disagreements": differences, "models": models,
            "unique_confusion_classifier_reader": dict(confusion), "row_confusion_classifier_reader": dict(weighted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--ballot", type=Path, help="Write a new blank, blinded second-reader ballot and exit.")
    parser.add_argument("--review", type=Path, help="Audit a completed reader ballot alongside the machine results.")
    args = parser.parse_args()
    data = load(args.archive)
    if args.ballot:
        write_ballot(data, args.ballot)
        raise SystemExit(0)
    summary = summarize(data)
    if args.review:
        summary["second_reader"] = review(data, args.review)
    report = json.dumps(summary, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)
