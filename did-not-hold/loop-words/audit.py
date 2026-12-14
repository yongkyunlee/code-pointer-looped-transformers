"""Rebuild W9 estimates, paired intervals, decision rules and the illustration from raw token rows.

From the experiment directory, with NumPy and Pillow installed:
    python audit.py loop-words-results.zip summary.json
    python figure.py summary.json .
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import zipfile

import numpy as np

SEEDS = (101, 202, 303, 404)
CATEGORIES = ("prose", "code", "arithmetic", "lookup")
MODELS = ("retro", "dense", "ouro", "qwen")
PINS = {
    "retro": "c466903f9ab35d827438d6a3fffcca95c47a5c1e",
    "dense": "004e96ace360c1a37c08f4555227136e845087b3",
    "ouro": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "qwen": "8faed761d45a263340a0528343f099c05c9a4323",
}
CORPUS_SHA = "3141743c62180152b9604c5691732a6496abed57ff8df766b5e964e7b7e1ce98"
DISPLAY_ID = "test-101-prose-00"
QUARTERS = ("q1", "q2", "q3", "q4")
BOOT_SEED = 609
N_BOOT = 2000
METHODS = ("tuned", "raw", "aligned", "identity")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive_bytes(archive, filename):
    matches = [name for name in archive.namelist() if Path(name).name == filename]
    require(len(matches) == 1, f"Expected one {filename}, found {matches}")
    return archive.read(matches[0])


def read_corpus(archive):
    content = archive_bytes(archive, "corpus.jsonl")
    require(hashlib.sha256(content).hexdigest() == CORPUS_SHA, "Unexpected corpus SHA")
    docs = [json.loads(line) for line in content.splitlines()]
    by_id = {doc["id"]: doc for doc in docs}
    expected = {(s, c, split): n for s in SEEDS for c in CATEGORIES
                for split, n in [("test", 12), ("calibration", 3)]}
    counts = Counter((d["seed"], d["category"], d["split"]) for d in docs)
    require(counts == expected and len(by_id) == len(docs), "Unbalanced or duplicated corpus")
    return by_id


def verify_run(archive):
    run = json.loads(archive_bytes(archive, "run.json"))
    require(set(run["exit_codes"]) == set(MODELS) and all(x == 0 for x in run["exit_codes"].values()),
            "Missing or failed model worker")
    require(len(run["cards"]) == 2 and all("T4" in str(g) for g in run["cards"]),
            "Expected two Tesla T4s")
    sources = run["source_sha256"]
    require(sources, "Missing source hashes")
    for filename, expected in sources.items():
        names = [n for n in archive.namelist() if n == f"source/{filename}" or n.endswith(f"/source/{filename}")]
        require(len(names) == 1, f"Missing or ambiguous archived source: {filename}")
        require(hashlib.sha256(archive.read(names[0])).hexdigest() == expected, f"Changed source: {filename}")
    return run


def verify_meta(archive, model, corpus, rows, row_hash):
    meta = json.loads(archive_bytes(archive, f"{model}.meta.json"))
    require(meta["name"] == model and meta["revision"] == PINS[model], f"{model} wrong checkpoint")
    require(meta["sha256"] == row_hash and meta["corpus_sha256"] == CORPUS_SHA,
            f"{model} row archive or corpus checksum mismatch")
    ref = meta["fp16_reference"]
    require(ref["revision"] == PINS[model] and ref["dtype"].endswith("float16") and "T4" in ref["gpu"],
            f"{model} wrong precision-check environment")
    for key, bound in (("fp16_native_max_abs", .1), ("fp16_vs_fp32_max_abs", 1.0),
                       ("fp16_vs_fp32_mean_abs", .1)):
        require(0 <= ref[key] <= bound, f"{model} {key} failed")
    require(.8 <= ref["fp16_vs_fp32_top1_fraction"] <= 1 and ref["position_count"] == len(ref["token_ids"])
            and ref["position_count"] > 0, f"{model} invalid precision check")
    n = ref["position_count"]
    errs = ref["fp16_capture_max_errors"]
    require(set(errs) == set(QUARTERS) and all(0 <= v <= .002 for v in errs.values()),
            f"{model} decoder boundary replay failed")
    for field, reported, reduce in (
        ("fp16_vs_fp32_top1_matches", "fp16_vs_fp32_top1_fraction", np.mean),
        ("fp16_vs_fp32_position_max_abs", "fp16_vs_fp32_max_abs", np.max),
        ("fp16_vs_fp32_position_mean_abs", "fp16_vs_fp32_mean_abs", np.mean),
    ):
        vals = np.asarray(ref[field])
        require(len(vals) == n and np.isclose(reduce(vals), ref[reported], rtol=1e-5, atol=1e-7),
                f"{model} inconsistent per-position precision receipt: {field}")
    require(ref["tokenizer_revision"] == PINS[model] and ref["add_special_tokens"] is False,
            f"{model} tokenizer receipt mismatch")
    folds = meta["folds"]
    require(sorted(f["seed"] for f in folds) == list(SEEDS), f"{model} missing held-out panel")
    for f in folds:
        train = sorted(r for r, d in corpus.items() if d["seed"] != f["seed"])
        test = sorted(r for r, d in corpus.items() if d["seed"] == f["seed"])
        expected_positions = sum(min(24, len(rows[r]["tokens"])) for r in train)
        require(sorted(f["train_ids"]) == train and sorted(f["test_ids"]) == test
                and f["train_positions"] == expected_positions,
                f"{model} fold assignment mismatch at {f['seed']}")
    return meta


def positive_id(number):
    return isinstance(number, int) and not isinstance(number, bool) and number >= 0


def read_rows(archive, model, corpus):
    content = archive_bytes(archive, f"{model}.jsonl.gz")
    rows = {}
    labels = {}
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as f:
        for line in f:
            row = json.loads(line)
            rid = row["id"]
            require(rid in corpus and rid not in rows, f"{model} unexpected or repeated {rid}")
            doc = corpus[rid]
            for key in ("text", "seed", "category"):
                require(row[key] == doc[key], f"{model}/{rid} corpus mismatch: {key}")
            tokens = row["tokens"]
            require(len(tokens) >= 2, f"{rid} has too few tokens")
            sites = set(QUARTERS) | ({"inner"} if model == "ouro" else set())
            for i, tok in enumerate(tokens):
                tag = f"{model}/{rid}/{i}"
                require(0 <= tok["start"] <= tok["end"] <= len(row["text"]), f"{tag} offsets")
                require(tok["next"] == (tokens[i+1]["id"] if i+1 < len(tokens) else None),
                        f"{tag} wrong teacher-forced target")
                require(tok["sites"].keys() == sites, f"{tag} wrong sites")
                pairs = [(tok["id"], tok["label"]), (tok["final"], tok["final_label"])]
                for site, data in tok["sites"].items():
                    for method in METHODS:
                        pairs.append((data[method], data[f"{method}_label"]))
                    for key in ("prob", "raw_prob"):
                        require(0 <= data[key] <= 1 and math.isfinite(data[key]), f"{tag} {site} {key}")
                    for key in ("drift", "identity_drift"):
                        require(data[key] >= 0 and math.isfinite(data[key]), f"{tag} {site} {key}")
                for token_id, label in pairs:
                    require(positive_id(token_id) and isinstance(label, str), f"{tag} token ID or label")
                    require(label == labels.setdefault(token_id, label), f"{tag} inconsistent label for {token_id}")
            rows[rid] = row
    require(rows.keys() == corpus.keys(), f"{model} coverage differs from corpus")
    return rows, hashlib.sha256(content).hexdigest()


def token_keys(row):
    return [(t["id"], t["start"], t["end"]) for t in row["tokens"]]


def neighbor_diagnostic(rows, site, method):
    """Pooled counts for interpreting the handoff gate's exact-token agreement."""
    predictions, native, labels = Counter(), set(), {}
    matches = 0
    for row in rows.values():
        for token in row["tokens"]:
            entry = token["sites"][site]
            neighbor = entry[method]
            predictions[neighbor] += 1
            labels[neighbor] = entry[method + "_label"]
            native.add(token["final"])
            matches += neighbor == token["final"]
    common = sorted(predictions.items(), key=lambda pair: (-pair[1], pair[0]))[:3]
    return dict(positions=sum(predictions.values()), native_types=len(native),
                neighbor_types=len(predictions), shared_types=len(native.intersection(predictions)),
                position_matches=matches,
                most_common=[dict(id=idx, label=labels[idx], count=n) for idx, n in common])


def scores(row, donor, site):
    """Compute each rate within a passage, keeping the actual recipient as the target."""
    tokens = row["tokens"]
    others = donor["tokens"]
    totals = Counter()
    for i, token in enumerate(tokens):
        state = token["sites"][site]
        shuffled = others[i*len(others)//len(tokens)]["sites"][site]
        for method in METHODS:
            totals[f"{method}_final"] += state[method] == token["final"]
        if token["next"] is not None:
            totals["tuned_next"] += state["tuned"] == token["next"]
            totals["native_next"] += token["final"] == token["next"]
        for method in ("aligned", "identity"):
            totals[f"{method}_input"] += state[method] == token["id"]
            totals[f"{method}_shuffled_final"] += shuffled[method] == token["final"]
            totals[f"{method}_shuffled_input"] += shuffled[method] == token["id"]
        totals["drift"] += state["drift"]
        totals["identity_drift"] += state["identity_drift"]
    rates = {k: v / (len(tokens) - (k in ("tuned_next", "native_next"))) for k, v in totals.items()}
    for method in ("aligned", "identity"):
        for target in ("final", "input"):
            rates[f"{method}_gain_{target}"] = rates[f"{method}_{target}"] - rates[f"{method}_shuffled_{target}"]
    return rates


def blocks(corpus):
    return [[sorted(rid for rid, doc in corpus.items()
                    if doc["seed"] == seed and doc["category"] == cat)
             for cat in CATEGORIES] for seed in SEEDS]


def vectors(rows, groups, sites):
    """Each vector is indexed by seed, category, and the recipient's lexicographic ID."""
    values = {}
    for site in sites:
        for s, block in enumerate(groups):
            for c, group in enumerate(block):
                for p, rid in enumerate(group):
                    donor = group[(p+1) % len(group)]
                    for key, value in scores(rows[rid], rows[donor], site).items():
                        if (site, key) not in values:
                            values[site, key] = np.empty((len(SEEDS), len(CATEGORIES), len(group)))
                        values[site, key][s, c, p] = value
    return values


class Bootstrap:
    def __init__(self, groups):
        group_size = len(groups[0][0])
        require(all(len(g) == group_size for block in groups for g in block), "Unequal strata")
        rng = np.random.default_rng(BOOT_SEED)
        self.draw = rng.integers(group_size, size=(N_BOOT, len(SEEDS), len(CATEGORIES), group_size))
        self.seed_idx = np.arange(len(SEEDS))[None, :, None, None]
        self.cat_idx = np.arange(len(CATEGORIES))[None, None, :, None]

    @staticmethod
    def interval(value, draws):
        return {"mean": float(value), "ci95": np.quantile(draws, [.025, .975]).tolist()}

    def estimate(self, values):
        samples = values[self.seed_idx, self.cat_idx, self.draw].mean(axis=(2, 3))
        per_seed = values.mean(axis=(1, 2))
        result = self.interval(per_seed.mean(), samples.mean(axis=1))
        result["per_seed"] = {str(seed): self.interval(per_seed[i], samples[:, i])
                              for i, seed in enumerate(SEEDS)}
        return result


def supported(est):
    return est["mean"] >= .10 and est["ci95"][0] > 0


def wave1_language(folder, archive_path):
    """Score the archived text with the frozen primary scoring rule."""
    rubric = runpy.run_path(str(folder / "prompts.py"))
    seeds, ids = rubric["SEEDS"], sorted(rubric["PROMPTS"])
    out = {}
    with zipfile.ZipFile(archive_path) as z:
        require(z.read("source/prompts.py") == (folder / "prompts.py").read_bytes(), "Wave 1 rubric changed")
        for model, depths in (("ouro", (4, 32)), ("huginn", (32, 128))):
            outcomes = {}
            for line in archive_bytes(z, f"{model}.jsonl").splitlines():
                row = json.loads(line)
                if row["kind"] != "generation" or row["depth"] not in depths:
                    continue
                key = row["seed"], row["depth"], row["prompt_id"]
                require(key not in outcomes and row["arm"] == "plain", f"Wave 1 duplicate generation {key}")
                tag, answer = rubric["classify"](row["prompt_id"], row["text"])
                require((tag, answer) == (row["label"], row["answer_key"]), f"Wave 1 score mismatch {key}")
                expect_reuse = seeds[0] if model == "ouro" and row["seed"] != seeds[0] else None
                require(row["reused_seed"] == expect_reuse, "Wave 1 seed provenance")
                outcomes[key] = tag == "correct"
            draws = np.random.default_rng(20261121).integers(len(ids), size=(10000, len(ids)))
            out[model] = {}
            for seed in seeds:
                a, b = (np.array([outcomes[seed, d, k] for k in ids], dtype=int) for d in depths)
                delta = b - a
                out[model][str(seed)] = {
                    "n": len(ids), "depths": list(depths), "correct": [int(a.sum()), int(b.sum())],
                    "lost": int((delta < 0).sum()), "gained": int((delta > 0).sum()),
                    "same_correct_set": bool(np.array_equal(a, b)),
                    "rate_change": Bootstrap.interval(delta.mean(), delta[draws].mean(axis=1)),
                    "reused_seed": seeds[0] if model == "ouro" and seed != seeds[0] else None,
                }
    return out


def wave1_maze(folder, archive_path):
    """Recompute the fixed-four model's path F1 from the published final prediction masks."""
    original = runpy.run_path(str(folder / "audit.py"))
    seeds = original["SEEDS"]
    with zipfile.ZipFile(archive_path) as archive:
        fixture = original["read_npz"](archive, "fixtures/test17.npz")
        original["verify_boards"](fixture, 128, 17)
        truth = fixture["path"].astype(bool)
        data = {d: [] for d in (4, 5, 16)}
        for seed in seeds:
            masks = original["read_npz"](archive, f"fits/{seed}/tied/3600-test17.npz")
            for depth in data:
                pred = original["unpack"](masks[f"tied_{depth:02}"], 128, 17)
                data[depth].append(original["scores"](pred, truth)["f1"])
    rng = np.random.default_rng(772)
    ns, nb = len(seeds), len(truth)
    sw = rng.multinomial(ns, np.full(ns, 1/ns), size=10000) / ns
    bw = rng.multinomial(nb, np.full(nb, 1/nb), size=10000) / nb
    values = {d: np.asarray(panel) for d, panel in data.items()}
    return {"n_boards": nb, "update": 3600,
            "path_f1": {str(d): original["intervals"](v, sw, bw) for d, v in values.items()},
            "five_minus_four": original["intervals"](values[5]-values[4], sw, bw)}


def historical_context(root):
    """Include available Wave 1 archives independently; keep published measurements separate."""
    sources = [
        ("maze", "maze-film", "evidence/maze-film-results-slim.zip",
         "7a298b08dfa61aeab2ac8cf37b0866906438c167a4534e6410c0d2dbe5df58b2", wave1_maze),
        ("language", "ouro-depth-sweep", "ouro-depth-sweep-results.zip",
         "b4847e534091605fc6b98198f7e4b9f1828b557db664d49aa8e15df8f3152dfb", wave1_language),
    ]
    result = {}
    for key, slug, relative, expected, calculate in sources:
        folder = root / slug
        path = folder / relative
        if path.is_file():
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Wave 1 archive changed: {slug}")
            result[key] = {"archive_sha256": expected, "estimates": calculate(folder, path)}
    return result


def audit(archive_path):
    digest = hashlib.sha256()
    with open(archive_path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    with zipfile.ZipFile(archive_path) as archive:
        corpus = read_corpus(archive)
        run = verify_run(archive)
        groups = blocks(corpus)
        bootstrap = Bootstrap(groups)
        output = {"bootstrap_seed": BOOT_SEED, "draws": N_BOOT, "prompt_count": len(corpus),
                  "archive_sha256": digest.hexdigest(), "corpus_sha256": CORPUS_SHA, "run": run, "models": {}, "contrasts": {}, "display": {}}
        signatures = {}
        all_values = {}
        for model in MODELS:
            rows, row_hash = read_rows(archive, model, corpus)
            meta = verify_meta(archive, model, corpus, rows, row_hash)
            if model == "retro":
                signatures = {rid: token_keys(row) for rid, row in rows.items()}
            if model == "dense":
                require(all(token_keys(row) == signatures[rid] for rid, row in rows.items()),
                        "Llama siblings received different tokenizations")
            sites = QUARTERS + (("inner",) if model == "ouro" else ())
            values = vectors(rows, groups, sites)
            all_values[model] = values
            result = {site: {key: bootstrap.estimate(array) for (s,key), array in values.items() if s == site}
                      for site in sites}
            result["row_archive_sha256"] = row_hash
            result["neighbor_diagnostic"] = {
                site: {method: neighbor_diagnostic(rows, site, method) for method in ("identity", "aligned")}
                for site in sites
            }
            result["precision"] = meta["fp16_reference"]
            result["train_positions"] = {str(f["seed"]): f["train_positions"] for f in meta["folds"]}
            result["token_count"] = sum(len(r["tokens"]) for r in rows.values())
            output["models"][model] = result
            output["display"][model] = {"id": DISPLAY_ID, "text": rows[DISPLAY_ID]["text"],
                                        "tokens": rows[DISPLAY_ID]["tokens"][:8]}
        for looped, regular in (("retro", "dense"), ("ouro", "qwen")):
            contrast = {}
            for site in QUARTERS:
                contrast[site] = {}
                for key in ("tuned_final", "raw_final", "tuned_next", "identity_gain_final", "aligned_gain_final"):
                    paired = all_values[looped][site,key] - all_values[regular][site,key]
                    contrast[site][key] = bootstrap.estimate(paired)
            output["contrasts"][f"{looped}_minus_{regular}"] = contrast
        equal_blocks = all_values["retro"]["q2", "tuned_final"] - all_values["dense"]["q4", "tuned_final"]
        output["contrasts"]["equal_16_blocks"] = {"tuned_final": bootstrap.estimate(equal_blocks)}
        primary = output["contrasts"]["retro_minus_dense"]["q3"]["tuned_final"]
        output["primary_pass"] = supported(primary)
        output["a7"] = "go" if all(supported(output["models"]["ouro"][s]["identity_gain_final"])
                                     for s in ("q3", "q4")) else "no-go"
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--wave1-root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Parent directory of the optional maze-film and ouro-depth-sweep archives")
    args = parser.parse_args()
    result = audit(args.archive)
    context = historical_context(args.wave1_root)
    if context:
        result["wave1"] = context
    args.summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
