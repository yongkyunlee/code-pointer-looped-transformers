"""Re-score complete, paired raw logit rows and produce the data used by all figures."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from corpus import CATEGORIES, SEEDS, build, jsonl_bytes
from contrasts import MODELS as CONTRASTS
from mcleish import MODELS as SIBLINGS

MODELS = {**SIBLINGS, **CONTRASTS}
LLAMAS = [f"llama{d}" for d in (4, 8, 16, 32)]
BOOT_DRAWS = 10_000
BOOT_SEED = 20261122


def require(condition, message):
    if not condition:
        raise ValueError(message)


def accuracy(hits):
    n, k = len(hits), int(hits.sum())
    p, z = k / n, 1.959963984540054
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denominator = 1 + z * z / n
    return dict(n=n, correct=k, pct=100 * p, lo=100 * max(0., (center - radius) / denominator),
                hi=100 * min(1., (center + radius) / denominator))


def read_scores(directory, key, spec, items):
    index = {item["id"]: i for i, item in enumerate(items)}
    scores = {depth: np.full((len(items), 2), -1, dtype=np.int8) for depth in spec["depths"]}
    raw = directory / f"{key}.jsonl"
    receipt = json.loads((directory / f"{key}-checks.json").read_text())
    env = receipt["environment"]
    require(receipt["status"] == "complete" and env["dtype"] == "float16" and "T4" in env["gpu"]
            and env["transformers"] == "4.55.0" and env["use_cache"] is False
            and env["add_special_tokens"] is False, f"Incomplete run or wrong environment: {key}")
    require(receipt["model"] == key and receipt["spec"] == json.loads(json.dumps(spec)),
            f"Checkpoint receipt mismatch: {key}")
    require(receipt["jsonl_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
            and receipt["corpus_sha256"] == hashlib.sha256(jsonl_bytes()).hexdigest()
            and receipt["rows"] == len(items) * len(scores), f"Hash/count mismatch: {key}")
    check = receipt["validation"]
    require(check["checkpoint"] == spec["sha"] and check["dtype"] == "float16",
            f"Precision check revision/dtype mismatch: {key}")
    expected = {1, max(2, spec["anchor"])}
    require({int(d) for d in check["native_fp16"]} == expected,
            f"Missing native FP16 depth check: {key}")
    require(all(math.isfinite(v["max_abs"]) and 0 <= v["max_error_ratio"] <= 1
                for v in check["native_fp16"].values()),
            f"Native FP16 tolerance exceeded: {key}")
    full = check["native_fp32"]
    if key in SIBLINGS:
        require(full["depth"] == spec["anchor"] and full["cosine"] >= .999 and full["rmse"] <= .15,
                f"FP32 reference failed: {key}")
    else:
        require(full["depth"] == 1 and full["cosine"] >= .995 and full["relative_l2"] <= .05
                and all(v["top1_equal"] for v in check["native_fp16"].values()),
                f"Native/FP32 reference failed: {key}")
    require(not (directory / f"{key}-failure.json").exists(), f"Failure record for {key}")
    digit_ids = None
    prompt_ids = {}
    with raw.open() as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            depth, i = row["depth"], index[row["id"]]
            where = f"{key} row {line_number} ({row['id']}, {depth})"
            require(row["model"] == key and row["revision"] == spec["sha"], f"Revision/model mismatch: {where}")
            require(all(row[k] == v for k, v in items[i].items()), f"Prompt fields differ: {where}")
            require(depth in scores and type(depth) is int and scores[depth][i, 0] < 0,
                    f"Unexpected/duplicate condition: {where}")
            tokens = row["input_ids"]
            require(tokens and all(type(v) is int and v >= 0 for v in tokens)
                    and tokens == prompt_ids.setdefault(i, tokens), f"Input tokens differ by depth: {where}")
            logits, ids, top = row["digit_logits"], row["digit_ids"], row["top_id"]
            require(len(logits) == 10 and all(math.isfinite(v) for v in logits),
                    f"Invalid digit logits: {where}")
            require(len(ids) == len(set(ids)) == 10 and all(type(v) is int and v >= 0 for v in ids)
                    and type(top) is int and top >= 0, f"Invalid token IDs: {where}")
            if digit_ids is None:
                digit_ids = ids
            require(ids == digit_ids, f"Changed token mapping: {where}")
            if top in ids:
                require(logits[ids.index(top)] == max(logits), f"Inconsistent unrestricted top token: {where}")
            gold = items[i]["gold"]
            scores[depth][i] = [logits.index(max(logits)) == gold, top == ids[gold]]
    for depth, values in scores.items():
        require((values >= 0).all(), f"Incomplete depth {depth} for {key}")
    val_index = index[receipt["validation_prompt_id"]]
    require(check["input_ids"][0] == prompt_ids[val_index], f"Validation prompt token mismatch: {key}")
    return scores, digit_ids, prompt_ids


def bootstrap_weights(items):
    # Each resample preserves each seed/category sample size. Share the same
    # multiplicities across checkpoints and depths to retain prompt pairing.
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.zeros((BOOT_DRAWS, len(items)), dtype=np.int16)
    for seed in SEEDS:
        for category in CATEGORIES:
            cols = [i for i, item in enumerate(items)
                    if item["seed"] == seed and item["category"] == category]
            n = len(cols)
            weights[:, cols] = rng.multinomial(n, np.full(n, 1 / n), size=BOOT_DRAWS)
    return weights


def paired_interval(differences, weights, coverage=.95):
    # int16 accumulators fit signed differences up to +/-2 times 320 items.
    means = (weights @ differences) * (100.0 / len(differences))
    tail = (1 - coverage) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    return dict(delta_pp=float(differences.mean() * 100), lo=float(lo), hi=float(hi))


def discordant_test(before, after):
    up = int((after > before).sum())
    down = int((after < before).sum())
    n = up + down
    # Exact two-sided, conditional on discordant prompt count.
    numerator = sum(math.comb(n, k) for k in range(min(up, down) + 1))
    return dict(gained=up, lost=down, p=min(1.0, 2 * numerator / (2 ** n)))


def holm(primary):
    ordered = sorted(primary, key=lambda result: result["p"])
    largest = 0.
    for i, result in enumerate(ordered):
        largest = max(largest, min(1., result["p"] * (len(ordered) - i)))
        result["p_holm"] = largest


def check_run(raw_dir):
    run = json.loads((raw_dir / "run.json").read_text())
    require(run["exit_codes"] == {key: 0 for key in MODELS}, "Incomplete notebook run")
    require(len(run["cards"]) == 2 and all("T4" in name for name in run["cards"]), "Expected two T4s")
    for name in ("PREREGISTRATION.md", "corpus.py", "mcleish.py", "contrasts.py", "worker.py", "launch.py"):
        source = (raw_dir.parent / "source" / name).read_bytes()
        require(hashlib.sha256(source).hexdigest() == run["source_sha256"][name]
                and source == Path(__file__).with_name(name).read_bytes(), f"Executed source differs: {name}")


def summarize(raw_dir):
    check_run(raw_dir)
    items = build()
    require((raw_dir / "corpus.jsonl").read_bytes() == jsonl_bytes(), "Executed corpus differs from frozen corpus")
    scores = {}
    tokenizations = {}
    for key, spec in MODELS.items():
        scores[key], digit_ids, prompt_ids = read_scores(raw_dir, key, spec, items)
        if key in SIBLINGS:
            tokenizations[key] = (digit_ids, prompt_ids)
    require(all(value == tokenizations["regular"] for value in tokenizations.values()),
            "Sibling digit IDs or prompt token sequences differ")
    seed_masks = {str(s): np.array([r["seed"] == s for r in items]) for s in SEEDS}
    category_masks = {c: np.array([r["category"] == c for r in items]) for c in CATEGORIES}
    weights = bootstrap_weights(items)
    group_weights = {s: np.ascontiguousarray(weights[:, mask]) for s, mask in seed_masks.items()}

    def differences(d, coverage=.95):
        stats = paired_interval(d, weights, coverage)
        stats["seeds"] = {s: paired_interval(d[mask], group_weights[s], coverage)
                          for s, mask in seed_masks.items()}
        return stats

    models = {}
    primary = []
    for key, by_depth in scores.items():
        spec = MODELS[key]
        anchor = spec["anchor"]
        points = {}
        for depth, result in by_depth.items():
            selected, unrestricted = result.T
            points[depth] = dict(
                choice=accuracy(selected), unrestricted=accuracy(unrestricted),
                seeds={s: accuracy(selected[mask]) for s, mask in seed_masks.items()},
                categories={c: accuracy(selected[mask]) for c, mask in category_masks.items()},
                unrestricted_seeds={s: accuracy(unrestricted[mask]) for s, mask in seed_masks.items()},
            )
        changes = {}
        for multiplier in (2, 4, 8):
            dest = anchor * multiplier
            if dest in by_depth:
                before, after = by_depth[anchor][:, 0], by_depth[dest][:, 0]
                entry = {**differences(after - before), **discordant_test(before, after)}
                changes[dest] = entry
                if key in LLAMAS and multiplier == 2:
                    primary.append(entry)
        best = max(p["choice"]["correct"] for p in points.values())
        near_best = min(d for d, p in points.items()
                        if (best - p["choice"]["correct"]) * 100 <= 3 * len(items))
        models[key] = dict(spec=spec, points=points, changes_from_anchor=changes,
                           first_within_3pp=near_best)
    require(len(primary) == 4, "Incomplete four planned anchor-to-double tests")
    holm(primary)

    interactions = []
    for low_key, high_key in zip(LLAMAS, LLAMAS[1:]):
        lo, hi = (MODELS[m]["anchor"] for m in (low_key, high_key))
        low_gain = scores[low_key][hi][:, 0] - scores[low_key][lo][:, 0]
        high_gain = scores[high_key][hi][:, 0] - scores[high_key][lo][:, 0]
        stats = differences(high_gain - low_gain, 1 - .05 / 3)
        interactions.append(dict(lower_mean=lo, higher_mean=hi, start=lo, end=hi, **stats))

    recurrent_change = scores["llama4"][8][:, 0] - scores["llama4"][1][:, 0]
    regular_change = scores["regular"][8][:, 0] - scores["regular"][1][:, 0]
    comparison = differences(recurrent_change - regular_change)
    comparison.update(start=1, end=8, looped_pp=float(recurrent_change.mean() * 100),
                      regular_pp=float(regular_change.mean() * 100))
    return dict(n=len(items), seeds=list(SEEDS), categories=list(CATEGORIES),
                mean4_minus_regular_change=comparison,
                corpus_sha256=hashlib.sha256(jsonl_bytes()).hexdigest(),
                bootstrap_seed=BOOT_SEED, bootstrap_draws=BOOT_DRAWS,
                models=models, adjacent_interactions=interactions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.raw_dir)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
