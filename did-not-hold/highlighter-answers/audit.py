"""Validate the Kaggle archive and recompute item outcomes, intervals and held-out scores.

python audit.py highlighter-answers-results.zip
Requires NumPy. No model loading or inference.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (101, 202, 303, 404)
TASKS = ("arithmetic", "lookup", "counting", "ordering")
MODELS = ("ouro", "ouro26", "retro", "dense")
DEPTHS = {m: ((4, 8, 12, 16) if m == "dense" else (1, 2, 3, 4)) for m in MODELS}
PINS = {
    "ouro": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "ouro26": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
    "retro": "c466903f9ab35d827438d6a3fffcca95c47a5c1e",
    "dense": "004e96ace360c1a37c08f4555227136e845087b3",
}
DRAWS = 2000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_answer(text, eos):
    """Read the first complete integer field, preserving all digits."""
    match = re.match(r"\s*([0-9]+)", text)
    if not match:
        return None
    tail = text[match.end():]
    if not tail:
        return match[1] if eos else None
    if tail[0].isspace() or tail[0] in ";:!?)]}":
        return match[1]
    if tail[0] in ".," and ((len(tail) == 1 and eos) or
                             (len(tail) > 1 and not tail[1].isdigit())):
        return match[1]
    return None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(data):
    return [json.loads(line) for line in data.splitlines()]


def read_run(archive, root):
    """Verify complete pairing, source identity, model pins, control rows and raw hashes."""
    with zipfile.ZipFile(archive) as bundle:
        paths = {Path(name).name: name for name in bundle.namelist() if not name.endswith("/")}
        require(len(paths) == len([n for n in bundle.namelist() if not n.endswith("/")]),
                "Archive has duplicate basenames")
        def read(name):
            return bundle.read(paths[name])
        for name in ("corpus.jsonl", "measure.py", "PREREGISTRATION.md"):
            require(read(name) == (root / name).read_bytes(), f"Archived {name} differs from local file")
        corpus = sorted(jsonl(read("corpus.jsonl")), key=lambda r: r["id"])
        groups = Counter((c["seed"], c["category"]) for c in corpus)
        require(groups == {(s, t): 12 for s in SEEDS for t in TASKS}, "Incomplete corpus strata")
        from build_corpus import build
        rebuilt = build(root.parent / "highlighter-scale" / "corpus.jsonl")
        require(corpus == sorted(rebuilt, key=lambda r: r["id"]), "Corpus or answer keys disagree")
        cases = {c["id"]: c for c in corpus}
        require(len(cases) == len(corpus), "Duplicate case ID")
        require(all(re.fullmatch(r"[0-9]", c["answer"]) for c in corpus), "Invalid gold answer")
        raw, metadata = {}, {}
        for model in MODELS:
            data = read(model + ".jsonl.gz")
            meta = json.loads(read(model + ".meta.json"))
            metadata[model] = meta
            require(meta["corpus_sha256"] == sha(read("corpus.jsonl"))
                    and meta["source_sha256"] == sha(read("measure.py"))
                    and meta["rows_sha256"] == sha(data), model + " digest mismatch")
            require(all(meta[k] == PINS[model] for k in
                        ("revision", "code_revision", "tokenizer_revision")), model + " pin mismatch")
            require(meta["dtype"] == "float16" and "T4" in meta["gpu"], model + " precision/device")
            depths = (*DEPTHS[model], 14) if model == "dense" else DEPTHS[model]
            require(set(meta["depths"]) == set(depths), model + " depth metadata")
            expected_blocks = {d: {"ouro": 24*d, "ouro26": 48*d, "retro": 8+6*d, "dense": d}[model]
                               for d in depths}
            require({int(d): b for d, b in meta["blocks"].items()} == expected_blocks, "Block metadata")
            rows = jsonl(gzip.decompress(data))
            raw[model] = {c["id"]: {} for c in corpus}
            for row in rows:
                case = cases[row["id"]]
                depth = row["depth"]
                by_depth = raw[model][case["id"]]
                require(row["model"] == model and row["seed"] == case["seed"] and
                        row["category"] == case["category"] and depth in depths and depth not in by_depth,
                        f"Invalid raw row {row['id']}/{model}/{depth}")
                require(np.isfinite(row["first_tv"]) and 0 <= row["first_tv"] <= 1.00001,
                        "TV out of bounds")
                require(row["blocks"] == expected_blocks[depth], "Block count mismatch")
                ids = row["generated_ids"]
                require(0 < len(ids) <= 6 and ids[0] == row["first_token_id"] and
                        (row["eos"] or len(ids) == 6) and len(row["prompt_ids"]) > 0
                        and (ids[-1] == meta["eos_token_id"]) == row["eos"]
                        and meta["eos_token_id"] not in ids[:-1],
                        "Incomplete generation")
                by_depth[depth] = row
            for case_id, by_depth in raw[model].items():
                require(set(by_depth) == set(depths), case_id + " incomplete trajectory")
                last = by_depth[DEPTHS[model][-1]]
                require(last["first_tv"] == 0, "Final first-token TV should equal zero")
                require(all(last["prompt_ids"] == r["prompt_ids"] for r in by_depth.values()),
                        case_id + " seed or tokenization changed across depths")
            require(meta["records"] == len(rows), "Record count mismatch")
            controls = meta["controls"]
            require({(c["seed"], c["depth"]) for c in controls} ==
                    {(s, d) for s in SEEDS for d in depths} and
                    len(controls) == len(SEEDS) * len(depths) and all(c["top1_match"] and
                        c["executed_blocks"] == expected_blocks[c["depth"]] and
                        c["seed"] == cases[c["id"]]["seed"] and np.isfinite(c["max_abs"]) for c in controls),
                    "Missing or failed native-reference check")
    for case in corpus:
        i = case["id"]
        require(raw["retro"][i][1]["prompt_ids"] == raw["dense"][i][16]["prompt_ids"],
                f"Sibling prompt IDs differ for {i}")
    return corpus, raw, metadata


def settle_slot(matches_final):
    return 1 + max((j + 1 for j, match in enumerate(matches_final) if not match), default=0)


def score(corpus, raw):
    scored = []
    for case in corpus:
        for model in MODELS:
            depths = DEPTHS[model]
            by_depth = raw[model][case["id"]]
            trajectory = [by_depth[d] for d in depths]
            predictions = [parse_answer(r["generated_text"], r["eos"]) for r in trajectory]
            settled = settle_slot([p == predictions[-1] for p in predictions])
            final_id = trajectory[-1]["first_token_id"]
            token_settled = settle_slot([r["first_token_id"] == final_id and r["first_tv"] <= .15
                                         for r in trajectory])
            previous = None
            for d in sorted(by_depth):
                r = by_depth[d]
                answer = parse_answer(r["generated_text"], r["eos"])
                ok = answer == case["answer"]
                main = d in depths
                event = ""
                if main and previous is not None and ok != previous:
                    event = "fix" if ok else "break"
                scored.append(dict(id=case["id"], seed=case["seed"], category=case["category"],
                                   gold=case["answer"], model=model, depth=d, blocks=r["blocks"],
                                   primary=main, answer=answer, correct=ok, event=event,
                                   generated_text=r["generated_text"], eos=r["eos"],
                                   first_token=r["first_token"], legacy=r["first_token"] == case["answer"],
                                   settle_slot=settled, token_settle_slot=token_settled,
                                   settle_depth=depths[settled-1], token_settle_depth=depths[token_settled-1]))
                if main:
                    previous = ok
    return scored


def resampling(corpus):
    """Identical bootstrap counts across every model, depth, metric and held-out fold."""
    n = len(corpus)
    weights = np.zeros((DRAWS + 1, n), dtype=np.int16)
    weights[0] = 1
    rng = np.random.default_rng(3721)
    for s in SEEDS:
        for task in TASKS:
            idx = [i for i, c in enumerate(corpus) if c["seed"] == s and c["category"] == task]
            sampled = rng.choice(idx, size=(DRAWS, len(idx)), replace=True)
            np.add.at(weights, (np.arange(1, DRAWS + 1)[:, None], sampled), 1)
    return weights


def interval(draws):
    draws = np.asarray(draws, float)
    finite = np.isfinite(draws[1:])
    valid = int(finite.sum())
    return dict(value=float(draws[0]) if np.isfinite(draws[0]) else None,
                ci95=np.quantile(draws[1:], [.025, .975]).tolist() if valid == DRAWS else None,
                valid_draws=valid)


def means(weights, values, group):
    w = weights[:, group]
    v = np.asarray(values)[group]
    den = w.sum(axis=1)
    return np.divide(w @ v.astype(float), den, out=np.full(len(w), np.nan), where=den > 0)


def prediction_losses(weights, final_ok, seed, task, bins):
    """Fit on the other three seeds; refit separately inside every paired bootstrap draw."""
    losses = np.zeros((len(weights), len(SEEDS), 2))
    for t in TASKS:
        counts = np.empty((len(weights), len(SEEDS), 4, 2))
        for j, s in enumerate(SEEDS):
            for k in range(4):
                group = (task == t) & (seed == s) & (bins == k + 1)
                counts[:, j, k, 0] = weights[:, group].sum(axis=1)
                counts[:, j, k, 1] = weights[:, group & final_ok].sum(axis=1)
        for j in range(len(SEEDS)):
            test = counts[:, j]
            train = counts.sum(axis=1) - test
            n, hit = train[:, :, 0], train[:, :, 1]
            baseline = (hit.sum(axis=1) + 1) / (n.sum(axis=1) + 2)
            adjusted = (hit + 4 * baseline[:, None]) / (n + 4)
            for h, prob in enumerate((baseline[:, None], adjusted)):
                misses = test[:, :, 0] - test[:, :, 1]
                losses[:, j, h] += (misses * prob ** 2 + test[:, :, 1] * (1 - prob) ** 2).sum(axis=1)
    results = {}
    for j, s in enumerate((*SEEDS, "all")):
        if s == "all":
            totals, den = losses.sum(axis=1), weights.sum(axis=1)
        else:
            totals, den = losses[:, j], weights[:, seed == s].sum(axis=1)
        a, b = (totals / den[:, None]).T
        results[str(s)] = dict(task_only=interval(a), task_and_settle=interval(b),
                               brier_reduction=interval(a - b))
    return results


def transition_types(before, after, invalid_before, invalid_after, group):
    """Classify the wrong side of every fix and break. Count each changed item once."""
    fixes = group & ~before & after
    breaks = group & before & ~after
    return dict(fixes_from_wrong_integer=int((fixes & ~invalid_before).sum()),
                fixes_from_unparseable=int((fixes & invalid_before).sum()),
                breaks_to_wrong_integer=int((breaks & ~invalid_after).sum()),
                breaks_to_unparseable=int((breaks & invalid_after).sum()))


def summarize(corpus, scored):
    seed = np.array([c["seed"] for c in corpus])
    task = np.array([c["category"] for c in corpus])
    weights = resampling(corpus)
    by_key = {(r["model"], r["id"], r["depth"]): r for r in scored}
    ids = [c["id"] for c in corpus]
    results = {"models": {}, "sibling_equal_blocks": {}, "sibling_relative_depth": {}}
    for model in MODELS:
        terminal = [by_key[model, i, DEPTHS[model][-1]] for i in ids]
        final_ok = np.array([r["correct"] for r in terminal], bool)
        bins = {key: np.array([r[key] for r in terminal]) for key in ("settle_slot", "token_settle_slot")}
        model_results = results["models"][model] = {"subgroups": {}, "prediction": {}}
        for key, slots in bins.items():
            model_results["prediction"][key] = prediction_losses(weights, final_ok, seed, task, slots)
        for s in ("all", *SEEDS):
            seed_mask = seed == s if s != "all" else np.ones(len(seed), bool)
            for t in ("all", *TASKS):
                group = seed_mask & (task == t) if t != "all" else seed_mask
                sub = {"n": int(group.sum()), "depth": {}, "settle": {}}
                model_results["subgroups"][f"{s}/{t}"] = sub
                ok_by_depth = []
                invalid_by_depth = []
                for d in DEPTHS[model]:
                    rows = [by_key[model, i, d] for i in ids]
                    ok = np.array([r["correct"] for r in rows])
                    old = np.array([r["legacy"] for r in rows])
                    invalid = np.array([r["answer"] is None for r in rows])
                    spaces = np.array([r["first_token"] == " " for r in rows])
                    entry = sub["depth"][str(d)] = {}
                    measures = {"accuracy": ok, "legacy_accuracy": old,
                                "correct_minus_legacy": ok.astype(int) - old.astype(int),
                                "invalid": invalid,
                                "space": spaces, "space_correct": spaces & ok}
                    if ok_by_depth:
                        prev = ok_by_depth[-1]
                        entry["n_fix"] = int((group & ok & ~prev).sum())
                        entry["n_break"] = int((group & ~ok & prev).sum())
                        entry["transition_types"] = transition_types(prev, ok, invalid_by_depth[-1], invalid, group)
                        measures.update(fix=ok & ~prev, **{"break": ~ok & prev},
                                        net_change=ok.astype(int) - prev.astype(int))
                    for k, v in measures.items():
                        entry[k] = interval(means(weights, v, group))
                    entry["n_correct"] = int((ok & group).sum())
                    entry["n_legacy"] = int((old & group).sum())
                    entry["n_space"] = int((spaces & group).sum())
                    entry["n_space_correct"] = int((spaces & ok & group).sum())
                    ok_by_depth.append(ok)
                    invalid_by_depth.append(invalid)
                for j in (0, 1):
                    prev = ok_by_depth[j]
                    delta = final_ok.astype(int) - prev.astype(int)
                    sub[f"last_minus_{DEPTHS[model][j]}"] = interval(means(weights, delta, group))
                    sub[f"last_vs_{DEPTHS[model][j]}_transition_types"] = transition_types(
                        prev, final_ok, invalid_by_depth[j], invalid_by_depth[-1], group)
                    sub[f"last_vs_{DEPTHS[model][j]}_fixes"] = int((group & final_ok & ~prev).sum())
                    sub[f"last_vs_{DEPTHS[model][j]}_breaks"] = int((group & ~final_ok & prev).sum())
                for key, slots in bins.items():
                    by_slot = {}
                    for k in range(1, 5):
                        mask = group & (slots == k)
                        by_slot[str(k)] = dict(n=int(mask.sum()), correct=int((mask & final_ok).sum()),
                                               accuracy=interval(means(weights, final_ok, mask)))
                    diff = (means(weights, slots, group & final_ok) -
                            means(weights, slots, group & ~final_ok))
                    sub["settle"][key] = dict(by_slot=by_slot, correct_minus_wrong_slots=interval(diff))
    for s in ("all", *SEEDS):
        for t in ("all", *TASKS):
            group = np.ones(len(seed), bool)
            if s != "all":
                group &= seed == s
            if t != "all":
                group &= task == t
            def difference(rd, dd):
                delta = [int(by_key["retro", i, rd]["correct"]) -
                         int(by_key["dense", i, dd]["correct"]) for i in ids]
                return interval(means(weights, delta, group))
            key = f"{s}/{t}"
            results["sibling_equal_blocks"][key] = difference(1, 14)
            results["sibling_relative_depth"][key] = {str(rd): difference(rd, dd) for rd, dd in
                                                       zip(DEPTHS["retro"], DEPTHS["dense"])}
    return results


def wave1_comparison(corpus, raw, scored, root):
    """Identify original space misses and compare first-token IDs at identical depths."""
    z = root.parent / "highlighter-scale" / "highlighter-scale-results.zip"
    with zipfile.ZipFile(z) as bundle:
        data = jsonl(gzip.decompress(bundle.read("ouro.jsonl.gz")))
    space_tokens = {t["id"] for row in data for t in row["tokens"]
                    if row["text"][t["start"]:t["end"]] == " "}
    require(len(space_tokens) == 1, "Wave 1 single-space token ambiguous")
    cases = {c["id"]: c for c in corpus}
    new = {(r["id"], r["depth"]): r for r in scored if r["model"] == "ouro"}
    results = {}
    for cat in ("arithmetic", "lookup"):
        original = [r for r in data if r["split"] == "test" and r["category"] == cat]
        by_depth = {}
        for d in range(1, 5):
            counts = Counter()
            old_space_ids = []
            for r in original:
                i = r["id"]
                require(cases[i]["prompt"] + cases[i]["answer"] == r["text"], "Wave 1 prompt mismatch")
                top = r["tokens"][r["answer_pos"]]["top"][d-1]
                counts["original_correct"] += int(top == r["gold"])
                current = new[i, d]
                counts["first_id_match"] += int(raw["ouro"][i][d]["first_token_id"] == top)
                if top in space_tokens:
                    old_space_ids.append(i)
                    counts["space_to_correct"] += int(current["correct"])
                    counts["still_space"] += int(current["first_token"] == " ")
            by_depth[str(d)] = dict(n=len(original), original_correct=counts["original_correct"],
                                    first_id_match=counts["first_id_match"], prior_spaces=len(old_space_ids),
                                    space_to_correct=counts["space_to_correct"], still_space=counts["still_space"],
                                    prior_space_item_ids=old_space_ids)
        results[cat] = by_depth
    return results


def write_outputs(archive, root, dest):
    corpus, raw, metadata = read_run(archive, root)
    scored = score(corpus, raw)
    result = summarize(corpus, scored)
    result["wave1_ouro"] = wave1_comparison(corpus, raw, scored, root)
    result["controls"] = {m: {"count": len(meta["controls"]),
                              "max_abs": max(c["max_abs"] for c in meta["controls"])}
                          for m, meta in metadata.items()}
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "summary.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    with (dest / "items.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=scored[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scored)
    print(f"Verified {len(corpus)} paired items, {len(scored)} readouts and {DRAWS} paired bootstrap draws.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    write_outputs(args.archive, args.root, args.out)
