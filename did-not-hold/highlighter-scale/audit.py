"""Recompute the highlighter statistics from the downloaded Kaggle zip (NumPy only)."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np


SEEDS = (101, 202, 303, 404)
CATEGORIES = ("prose", "code", "arithmetic", "lookup")
TASKS = ("arithmetic", "lookup")
TAUS = (.01, .025, .05, .075, .10, .15, .20, .25, .30, .40, .50, .70, .80, .90, .95)
TV = .15
BOOT_SEED = 3721
DRAWS = 2000
PINS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "ouro26": ("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd"),
    "retro": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
}
EXPECTED_DEPTHS = {
    "ouro": [1, 2, 3, 4], "ouro26": [1, 2, 3, 4], "retro": [1, 2, 3, 4],
    "dense": [4, 8, 12, 16], "qwen": [7, 14, 21, 28], "huginn": list(range(1, 33)),
}
REGULAR = {"dense", "qwen"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def recompute_gold(row):
    text = row["text"]
    if row["category"] == "arithmetic":
        pattern = r"Last digit of 17 \+ 28 =5\. Last digit of (\d+) ([+*]) (\d+)(?: \+ (\d+))? =(\d)"
        match = re.fullmatch(pattern, text)
        require(match is not None, f'{row["id"]}: malformed arithmetic task')
        a, op, b, c, _ = match.groups()
        value = int(a) + int(b) if op == "+" else int(a) * int(b)
        return str((value + int(c or 0)) % 10)
    entries, query = text.split(". Follow names to a digit. Value of ")
    mapping = dict(entry.split("=") for entry in entries.split(", "))
    key, _ = query.split("=")
    for _ in range(len(mapping)):
        key = mapping[key]
        if key.isdigit():
            return key
    raise ValueError(f'{row["id"]}: lookup cycle')


def check_corpus(corpus):
    counts = Counter((r["split"], r["seed"], r["category"]) for r in corpus)
    expected = {(split, seed, cat): size for split, size in [("test", 12), ("calibration", 3)]
                for seed in SEEDS for cat in CATEGORIES}
    require(counts == expected, f"Unbalanced or incomplete corpus: {counts}")
    for key in ("id", "text"):
        require(len({r[key] for r in corpus}) == len(corpus), f"Duplicate {key}")
    for r in corpus:
        if r["category"] in TASKS:
            require(r["answer"] in list("0123456789") and r["text"].endswith(r["answer"]), r["id"])
            require(recompute_gold(r) == r["answer"], f'{r["id"]}: wrong task label')
        else:
            require(r["answer"] is None, r["id"])


def settle(token, depths):
    """Earliest sampled depth whose entire suffix agrees with the final top and TV."""
    answer = depths[-1]
    for depth, best, tv in reversed(list(zip(depths, token["top"], token["tv"]))):
        if best != token["top"][-1] or tv > TV:
            break
        answer = depth
    return answer


def gate_loop(token, tau):
    return next(i for i, mass in enumerate(token["gate"], 1) if mass >= tau)


def check_measurements(name, meta, rows, expected):
    require(meta["name"] == name and (meta["repo"], meta["revision"]) == PINS[name],
            f"{name}: checkpoint provenance")
    depths = EXPECTED_DEPTHS[name]
    require(meta["depths"] == depths, f"{name}: depths")
    require("T4" in meta["gpu"] and meta["dtype"] == "float16", f"{name}: hardware/dtype")
    require(meta["code_revision"] == meta["tokenizer_revision"] == meta["revision"], f"{name}: other revisions")
    require(meta["records"] == len(rows) and meta["seeds"] == list(SEEDS), f"{name}: metadata coverage")
    with_gate = name in ("ouro", "ouro26")
    want = {r["id"]: r for r in expected if r["split"] == "test" or with_gate}
    require(len(rows) == len(want) and {r["id"] for r in rows} == set(want),
            f"{name}: missing, duplicate or extra passage")
    for r in rows:
        rid = r["id"]
        require(all(k in r and r[k] == v for k, v in want[rid].items()), f"{name} {rid}: corpus fields")
        require(np.isfinite(r["native_max_error"]) and r["native_max_error"] >= 0, f"{rid}: native error")
        base, per = meta["fixed_blocks"], meta["blocks_per_depth"]
        observed = r["executed_blocks"]
        expected_blocks = [base + per * d for d in (depths if name == "retro" else depths[-1:])]
        require(observed == expected_blocks, f"{name} {rid}: observed blocks {observed}")
        if name == "retro":
            require(observed == [14, 20, 26, 32], "Recurrent Llama hook counts")
        if name == "dense":
            require(observed == [16], "Regular Llama hook counts")
        tokens = r["tokens"]
        require(bool(tokens), f"{rid}: no tokens")
        for token in tokens:
            require(0 <= token["start"] <= token["end"] <= len(r["text"]), f"{rid}: offsets")
            require(isinstance(token["id"], int) and token["id"] >= 0, f"{rid}: token id")
            require(len(token["top"]) == len(depths) and
                    all(isinstance(t, int) and t >= 0 for t in token["top"]), f"{rid}: top ids")
            require(len(token["tv"]) == len(depths) and token["tv"][-1] == 0 and
                    all(0 <= v <= 1.00001 for v in token["tv"]), f"{rid}: TV")
            gates = token["gate"]
            if with_gate:
                require(len(gates) == len(depths) and gates[-1] == 1 and
                        gates == sorted(gates) and all(0 <= g <= 1 for g in gates), f"{rid}: gate")
            else:
                require(gates is None, f"{rid}: unexpected gate")
        p, gold = r["answer_pos"], r["gold"]
        if r["answer"] is None:
            require(p is None and gold is None, f"{rid}: spurious answer")
        else:
            require(p == len(tokens) - 2 and p >= 0 and tokens[p+1]["id"] == gold, f"{rid}: answer target")
            target = tokens[p+1]
            require(r["text"][target["start"]:target["end"]].strip() == r["answer"], f"{rid}: target span")


def check_llamas(models):
    dense = {r["id"]: r for r in models["dense"][1]}
    for r in models["retro"][1]:
        sibling = dense[r["id"]]
        def encoding(row):
            return [(t["id"], t["start"], t["end"]) for t in row["tokens"]]
        require(encoding(sibling) == encoding(r) and sibling["gold"] == r["gold"],
                f'{r["id"]}: Llama inputs differ')


def read_archive(path, source_dir=None):
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP members")
        source_names = ("measure.py", "corpus.jsonl", "PREREGISTRATION.md")
        inputs = {k: z.read(k) for k in source_names}
        for k, payload in inputs.items():
            require(bool(payload.strip()), f"Empty {k}")
            if source_dir:
                require((Path(source_dir) / k).read_bytes() == payload, f"{k}: local source differs")
        expected = read_lines(inputs["corpus.jsonl"])
        check_corpus(expected)
        models, omitted = {}, {}
        for name in PINS:
            if name == "ouro26" and f"{name}.oom.json" in names:
                require(f"{name}.jsonl.gz" not in names and f"{name}.meta.json" not in names,
                        "Conflicting Ouro-2.6B receipts")
                info = json.loads(z.read(f"{name}.oom.json"))
                require((info["repo"], info["revision"]) == PINS[name] and
                        info["error"] == "cuda_out_of_memory" and "T4" in info["gpu"],
                        "Missing documented 2.6B T4 CUDA OOM")
                omitted[name] = info
                continue
            meta = json.loads(z.read(f"{name}.meta.json"))
            raw = z.read(f"{name}.jsonl.gz")
            for field, payload in (("corpus_sha256", inputs["corpus.jsonl"]),
                                   ("source_sha256", inputs["measure.py"]), ("rows_sha256", raw)):
                require(meta[field] == sha(payload), f"{name}: {field}")
            rows = read_lines(gzip.decompress(raw))
            check_measurements(name, meta, rows, expected)
            models[name] = (meta, rows)
        check_llamas(models)
    return expected, models, omitted, {k: sha(v) for k, v in inputs.items()}


class PassageBootstrap:
    """One draw-count matrix for all checkpoints, depths, thresholds and contrasts."""

    def __init__(self, passages):
        self.ids = [r["id"] for r in passages]
        self.categories = np.array([r["category"] for r in passages])
        self.seeds = np.array([r["seed"] for r in passages])
        rng = np.random.default_rng(BOOT_SEED)
        self.weights = np.ones((DRAWS + 1, len(passages)))
        for seed in SEEDS:
            for category in CATEGORIES:
                idx = np.flatnonzero((self.seeds == seed) & (self.categories == category))
                n = len(idx)
                self.weights[1:, idx] = rng.multinomial(n, np.full(n, 1/n), DRAWS)

    def ratio(self, num, den):
        # Row zero is the estimate on the unresampled corpus.
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        require(num.shape == den.shape == (len(self.ids),), "Bootstrap vector sizes")
        selectors = [np.ones(len(num), dtype=bool)] + [self.seeds == s for s in SEEDS]
        totals = self.weights @ np.stack([num * k for k in selectors], axis=1)
        counts = self.weights @ np.stack([den * k for k in selectors], axis=1)
        return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)

    def mean(self, values, mask=True):
        included = np.ones(len(self.ids), dtype=bool) & mask
        return self.ratio(np.where(included, values, 0), included)


def metric(samples):
    def describe(col):
        valid = np.isfinite(col[1:])
        observed = float(col[0]) if np.isfinite(col[0]) else None
        interval = np.percentile(col[1:], [2.5, 97.5]).tolist() if valid.all() else None
        result = {"value": observed, "ci95": interval}
        if not valid.all():
            result["defined_draws"] = int(valid.sum())
        return result

    res = describe(samples[:, 0])
    res["by_seed"] = {str(seed): describe(samples[:, i]) for i, seed in enumerate(SEEDS, 1)}
    return res


def predicted_at_answer(row):
    return row["tokens"][row["answer_pos"]]["top"] if row["gold"] is not None else None


def summarize_gate(rows, calibration, boot, settles):
    # Exact rational errors make ties independent of accumulation order.
    fit = {}
    for tau in TAUS:
        errors = []
        for r in calibration:
            toks = r["tokens"]
            total = sum(abs(gate_loop(t, tau) - settle(t, [1, 2, 3, 4])) for t in toks)
            errors.append(Fraction(total, len(toks)))
        fit[tau] = sum(errors) / len(errors)
    best = min(TAUS, key=fit.get)
    sweep = {}
    for tau in TAUS:
        stats = defaultdict(list)
        for row, s in zip(rows, settles):
            tokens = row["tokens"]
            g = np.array([gate_loop(t, tau) for t in tokens])
            stats["mean_stop"].append(g.mean())
            stats["mae"].append(np.abs(g-s).mean())
            for label, comparison in [("early", g<s), ("equal", g==s), ("late", g>s)]:
                stats[label].append(comparison.mean())
            stats["top_agreement"].append(np.mean([t["top"][d-1] == t["top"][-1] for t,d in zip(tokens, g)]))
        sweep[str(tau)] = {k: metric(boot.mean(v)) for k,v in stats.items()}
    return {"selected": best, "calibration_passages": len(calibration),
            "calibration_mae": {str(k): float(v) for k,v in fit.items()}, "sweep": sweep}


def arithmetic_space_audit(rows, tests, boot, depths, native_depths):
    # Label single-space IDs with the archived input IDs and their source spans.
    # Huginn supplies no such ID here, so it cannot be classified by this rule.
    spans = defaultdict(set)
    for row in rows:
        for token in row["tokens"]:
            spans[token["id"]].add(row["text"][token["start"]:token["end"]])
    space_ids = sorted(key for key, values in spans.items() if values == {" "})
    arithmetic = boot.categories == "arithmetic"
    result = {"observed_single_space_ids":space_ids, "by_native_depth":{}}
    for depth in native_depths:
        i = depths.index(depth)
        top = [predicted_at_answer(r)[i] if r["gold"] is not None else None for r in tests]
        is_space = np.array([token_id in space_ids for token_id in top])
        wrong = np.array([prediction != r["gold"] for prediction,r in zip(top,tests)])

        def counts(mask):
            return {"passages":int(np.sum(mask)), "incorrect":int(np.sum(wrong & mask)),
                    "space_top":int(np.sum(is_space & mask)) if space_ids else None}

        overall = counts(arithmetic)
        overall["by_seed"] = {str(s):counts(arithmetic & (boot.seeds == s)) for s in SEEDS}
        overall["space_fraction"] = metric(boot.mean(is_space, arithmetic)) if space_ids else None
        result["by_native_depth"][str(depth)] = overall
    return result


def figure_answers(tests, depths):
    examples = {}
    for category in TASKS:
        row = min((r for r in tests if r["category"] == category), key=lambda r:r["id"])
        t = row["tokens"][row["answer_pos"]]
        examples[category] = {
            "id":row["id"], "text":row["text"], "answer":row["answer"],
            "gold_id":row["gold"], "answer_pos":row["answer_pos"],
            "top_ids":t["top"], "correct_by_loop":[x == row["gold"] for x in t["top"]],
            "settle_loop":settle(t, depths)
        }
    return examples


def summarize_model(name, meta, rows, boot, sibling_correct):
    keyed = {r["id"]:r for r in rows}
    tests = [keyed[rid] for rid in boot.ids]
    depths = meta["depths"]
    native_depths = depths[-1:] if name in REGULAR else depths
    count = np.array([len(r["tokens"]) for r in tests])
    settled = [np.array([settle(t, depths) for t in row["tokens"]]) for row in tests]
    means = np.array([s.mean() for s in settled])
    correct = np.array([r["gold"] is not None and predicted_at_answer(r)[-1] == r["gold"] for r in tests])
    answer_settle = np.array([s[r["answer_pos"]] if r["answer_pos"] is not None else 0
                              for s,r in zip(settled, tests)])
    summary = {
        "checkpoint": meta["repo"], "revision": meta["revision"], "readout": meta["readout"],
        "test_passages": len(tests), "test_positions": int(count.sum()),
        "test_positions_by_category": {c:int(count[boot.categories == c].sum()) for c in CATEGORIES},
        "test_positions_by_seed": {str(s):int(count[boot.seeds == s].sum()) for s in SEEDS},
        "native_final_max_error": max(r["native_max_error"] for r in rows),
        "calibration_positions": sum(len(r["tokens"]) for r in rows if r["split"] == "calibration"),
        "executed_full_blocks": tests[0]["executed_blocks"][-1],
    }
    if name in REGULAR:
        # A regular model's early normalized residual projections cannot establish its required depth.
        summary["quarter_lens_final_agreement"] = {
            str(d): metric(boot.mean([np.mean([t["top"][i] == t["top"][-1] for t in r["tokens"]])
                                     for r in tests])) for i, d in enumerate(depths)
        }
    else:
        summary["settle"] = metric(boot.mean(means))
        summary["settle_hist_positions"] = dict(sorted(Counter(int(v) for s in settled for v in s).items()))
        category_samples = {c: boot.mean(means, boot.categories == c) for c in CATEGORIES}
        summary["category"] = {c:metric(val) for c,val in category_samples.items()}
        summary["contrasts"] = {
            f"{a}_minus_{b}": metric(category_samples[a] - category_samples[b])
            for a,b in (("prose", "code"), ("arithmetic", "lookup"))
        }
    summary["answer"] = {}
    for task in TASKS:
        mask = boot.categories == task
        counts = {str(s):int(np.sum(mask & correct & (boot.seeds == s))) for s in SEEDS}
        item = {"total": int(mask.sum()), "final_correct": int(correct[mask].sum()),
                "final_correct_by_seed": counts, "final_accuracy": metric(boot.mean(correct, mask))}
        if name not in REGULAR:
            right = boot.mean(answer_settle, mask & correct)
            wrong = boot.mean(answer_settle, mask & ~correct)
            item.update(correct_settle=metric(right), incorrect_settle=metric(wrong),
                        correct_minus_incorrect=metric(right - wrong))
        summary["answer"][task] = item
    mask = np.isin(boot.categories, TASKS)
    summary["lane"] = {}
    for depth in native_depths:
        i = depths.index(depth)
        accuracy = np.array([r["gold"] is not None and predicted_at_answer(r)[i] == r["gold"] for r in tests])
        agree = [np.mean([t["top"][i] == t["top"][-1] for t in r["tokens"]]) for r in tests]
        lane = {"accuracy":metric(boot.mean(accuracy, mask)),
                "accuracy_by_task":{c:metric(boot.mean(accuracy, boot.categories == c)) for c in TASKS},
                "top_agreement":metric(boot.mean(agree))}
        if name in ("dense", "retro"):
            executed = [r["executed_blocks"][i if name == "retro" else 0] for r in tests]
            require(len(set(executed)) == 1, f"Variable cost at fixed depth {depth}")
            lane["executed_blocks"] = executed[0]
            if name == "retro":
                difference = accuracy.astype(float) - sibling_correct
                lane["accuracy_minus_dense"] = metric(boot.mean(difference, mask))
                lane["accuracy_minus_four_loops"] = metric(boot.mean(accuracy.astype(float) - correct, mask))
        summary["lane"][str(depth)] = lane
    if name == "retro":
        per_passage = meta["fixed_blocks"] + meta["blocks_per_depth"] * means
        totals = np.array([int((meta["fixed_blocks"] + meta["blocks_per_depth"] * s).sum()) for s in settled])
        summary["hindsight_blocks"] = {
            "passage_mean":metric(boot.mean(per_passage)),
            "token_mean":metric(boot.ratio(totals, count)),
            "minus_dense_passage_mean":metric(boot.mean(per_passage - 16)),
            "minus_dense_token_mean":metric(boot.ratio(totals - count * 16, count)),
            "category":{c:metric(boot.mean(per_passage, boot.categories == c)) for c in CATEGORIES},
        }
    if name in ("ouro", "ouro26"):
        calibration = [r for r in rows if r["split"] == "calibration"]
        summary["gate"] = summarize_gate(tests, calibration, boot, settled)
    if name == "huginn":
        checks = [r for r in rows if r["intermediate_native_max_errors"]]
        require(sorted(r["seed"] for r in checks) == list(SEEDS), "Huginn native checks by seed")
        errors = []
        for r in checks:
            require(set(r["intermediate_native_max_errors"]) == {"1", "16"}, "Huginn parity controls")
            errors.extend(r["intermediate_native_max_errors"].values())
        require(all(np.isfinite(errors)) and min(errors) >= 0, "Huginn native parity")
        summary["intermediate_native_max_error"] = max(errors)
    summary["posthoc_arithmetic_space"] = arithmetic_space_audit(rows, tests, boot, depths, native_depths)
    if name == "ouro":
        summary["figure_answers"] = figure_answers(tests, depths)
    return summary


def summarize(path, source_dir=None):
    corpus, models, omitted, hashes = read_archive(path, source_dir)
    passages = sorted((r for r in corpus if r["split"] == "test"), key=lambda r:r["id"])
    boot = PassageBootstrap(passages)
    dense = {r["id"]:r for r in models["dense"][1]}
    sibling = [dense[rid] for rid in boot.ids]
    sibling_correct = np.array([r["gold"] is not None and predicted_at_answer(r)[-1] == r["gold"] for r in sibling])
    return {
        "source_hashes": hashes, "omitted": omitted, "tv": TV,
        "bootstrap_draws": DRAWS, "bootstrap_seed": BOOT_SEED,
        "seeds":SEEDS, "categories":CATEGORIES, "test_passages":len(passages),
        "calibration_passages":len(corpus) - len(passages), "thresholds":TAUS,
        "models":{k:summarize_model(k, meta, rows, boot, sibling_correct) for k,(meta,rows) in models.items()}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--source-dir", type=Path, help="Verify worker, preregistration and corpus against this directory")
    parser.add_argument("--output", type=Path, help="Destination for the reproducible JSON (default stdout)")
    args = parser.parse_args()
    output = json.dumps(summarize(args.zip, args.source_dir), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")
