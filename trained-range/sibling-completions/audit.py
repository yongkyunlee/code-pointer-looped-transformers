"""Audit the Kaggle archive and recreate every estimate and figure input offline."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np

from prepare import freeze


BASE = Path(__file__).resolve().parent
W4 = BASE.parent / "trained-depth-sweep"
W4_HASH = "6a6fb992127f6bd865ee088c15c1e4a3de40a47d703170102da395794ca3ecd8"
MODELS = {"llama4": "c466903f9ab35d827438d6a3fffcca95c47a5c1e",
          "regular": "004e96ace360c1a37c08f4555227136e845087b3"}
DEPTHS = (1, 2, 8, 32, 128)
SEEDS = (101, 202, 303, 404)
CATEGORIES = ("arithmetic", "lookup", "sorting", "indexing")
RNG_SEED, DRAWS = 20261122, 10_000
LEADING_UNIT = re.compile(r"^([A-Za-z0-9]+)(?=$|[\s.,!?;:])")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_answer(text):
    """The first ASCII word or number, after whitespace; never scan for a later answer."""
    text = text.lstrip()
    match = LEADING_UNIT.match(text)
    if not match:
        return None
    unit = match[1].lower()
    if unit.isdigit() and re.match(r"\.\d", text[match.end():]):
        return None
    return unit


def jsonl(data):
    return [json.loads(line) for line in data.splitlines()]


def digest(data):
    return sha256(data).hexdigest()


def key(row):
    return row["model"], row["depth"], row["id"]


def rank_digit(row):
    logits = row["digit_logits"]
    require(len(logits) == 10 and all(math.isfinite(x) for x in logits), "Invalid digit logits")
    return logits.index(max(logits))


def get_reference(path):
    require(digest(path.read_bytes()) == W4_HASH, "W4 archive checksum differs")
    with zipfile.ZipFile(path) as archive:
        corpus = jsonl(archive.read("raw/corpus.jsonl"))
        rows = {}
        for model in MODELS:
            for row in jsonl(archive.read(f"raw/{model}.jsonl")):
                if row["depth"] in DEPTHS:
                    require(row["revision"] == MODELS[model] and key(row) not in rows,
                            "Invalid historical row")
                    rows[key(row)] = row
    require(len(rows) == 320 * len(MODELS) * len(DEPTHS), "Missing historical rows")
    return corpus, rows


def check_manifest(items, corpus):
    original = {p["id"]: p for p in corpus}
    require(len(items) == len(set(p["id"] for p in items)) == 88, "Incomplete/repeated prompt manifest")
    require(len(set(p["text"] for p in items)) == 88, "Repeated prompt text")
    for item in items:
        require(item["answers"] and all(isinstance(a, str) and a == a.lower() for a in item["answers"]),
                "Invalid answer list")
        require(type(item["display"]) is bool and item["seed"] in SEEDS, "Invalid seed or display flag")
        if item["source"] == "w4":
            require(all(item[k] == v for k, v in original[item["id"]].items()), "Prompt differs from W4")
            require(item["answers"] == [str(item["gold"])], "W4 alias list differs")
        else:
            require(item["source"] == item["category"] == "plain", "Unexpected prompt source")
    for si, seed in enumerate(SEEDS):
        plain = [p for p in items if p["seed"] == seed and p["source"] == "plain"]
        require(len(plain) == 2, "Plain prompts per seed differ")
        for ci, cat in enumerate(CATEGORIES):
            stratum = [p for p in corpus if p["category"] == cat and p["seed"] == seed]
            chosen = set()
            for gold in range((si + ci) % 2, 10, 2):
                pair = [p for p in stratum if p["gold"] == gold]
                require(len(pair) == 2, "W4 stratum changed")
                chosen.add(min(pair, key=lambda p: digest(p["id"].encode()))["id"])
            actual = {p["id"] for p in items if p["category"] == cat and p["seed"] == seed}
            require(chosen == actual, f"Sample selection differs in {seed} {cat}")


def decoder(data):
    """Invert the pinned tokenizer's ByteLevel alphabet without a model or network."""
    config = json.loads(data)
    require(config["decoder"]["type"] == "ByteLevel", "Unsupported decoder")
    vocab = {i: token for token, i in config["model"]["vocab"].items()}
    vocab.update({entry["id"]: entry["content"] for entry in config["added_tokens"]})
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {chr(i): i for i in direct}
    for offset, byte in enumerate(sorted(set(range(256)) - set(direct))):
        alphabet[chr(256 + offset)] = byte

    def decode(ids):
        chunks = []
        for i in ids:
            require(type(i) is int and i in vocab, f"Invalid token ID {i}")
            token = vocab[i]
            try:
                chunks.append(bytes(alphabet[c] for c in token))
            except KeyError:
                chunks.append(token.encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace")
    return decode


def check_precision(receipt, model, reference):
    env = receipt["environment"]
    require(receipt["model"] == model and receipt["status"] == "complete" and
            env["dtype"] == "float16" and "T4" in env["gpu"] and env["transformers"] == "4.55.0"
            and env["use_cache"] is False and env["add_special_tokens"] is False,
            f"Wrong execution environment for {model}")
    val = receipt["validation"]
    prompt = reference[model, 1, receipt["validation_prompt_id"]]
    require(val["checkpoint"] == MODELS[model] and val["dtype"] == "float16"
            and val["input_ids"] == [prompt["input_ids"]] and val["seed"] == prompt["seed"],
            f"Wrong reference input or revision for {model}")
    anchor = 4 if model == "llama4" else 1
    half = val["native_fp16"]
    require(set(half) == {"1", str(max(2, anchor))} and
            all(0 <= r["max_error_ratio"] <= 1 and math.isfinite(r["max_abs"]) for r in half.values()),
            f"FP16 native check failed for {model}")
    ref = val["native_fp32"]
    require(ref["depth"] == anchor and ref["cosine"] >= .999 and 0 <= ref["rmse"] <= .15,
            f"FP32 check failed for {model}")


def load_measurements(path, items, reference):
    prompts = {item["id"]: item for item in items}
    measurements, ids_by_prompt, checks = {}, {}, {}
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        require(len(members) == len(set(members)) and
                not any("failure.json" in n or n.endswith(".partial") for n in members),
                "Duplicate archive names or failed run")
        run = json.loads(archive.read("raw/run.json"))
        require(run["exit_codes"] == dict.fromkeys(MODELS, 0) and len(run["cards"]) == 2
                and all("T4" in c for c in run["cards"]), "Incomplete notebook run")
        sources = run["source_sha256"]
        require({"mcleish.py", "prompts.jsonl", "worker.py", "launch.py", "PREREGISTRATION.md"}
                <= set(sources), "Missing executed source")
        for name, sha in sources.items():
            source_path = (W4 if name == "mcleish.py" else BASE) / name
            require(Path(name).name == name and sha == digest(archive.read("source/" + name))
                    == digest(source_path.read_bytes()), "Executed source differs: " + name)
        for model, revision in MODELS.items():
            raw = archive.read(f"raw/{model}.jsonl")
            receipt = json.loads(archive.read(f"raw/{model}-checks.json"))
            token_data = archive.read(f"raw/{model}-tokenizer.json")
            require(receipt["spec"]["sha"] == revision and receipt["corpus_sha256"] == sources["prompts.jsonl"]
                    and digest(raw) == receipt["jsonl_sha256"] and
                    digest(token_data) == receipt["tokenizer_sha256"], "Raw data changed")
            decode = decoder(token_data)
            eos = receipt["eos_token_id"]
            require(type(eos) is int, "Expected a single EOS token")
            rows = jsonl(raw)
            require(receipt["rows"] == len(rows) == len(items) * len(DEPTHS), "Missing rows")
            for row in rows:
                where = key(row)
                require(where not in measurements and row["model"] == model
                        and row["revision"] == revision and type(row["depth"]) is int
                        and row["depth"] in DEPTHS, f"Invalid grid key or revision: {where}")
                p = prompts[row["id"]]
                require(all(row[k] == v for k, v in p.items()), f"Prompt fields differ: {where}")
                inputs = row["input_ids"]
                require(decode(inputs) == p["text"] and
                        ids_by_prompt.setdefault(p["id"], inputs) == inputs, f"Input tokens differ: {where}")
                ids = row["generated_ids"]
                require(1 <= len(ids) <= 8 and ids[0] == row["top_id"] and eos not in ids[:-1],
                        f"Invalid emitted IDs: {where}")
                ended = ids[-1] == eos
                require(row["stop_reason"] == ("eos" if ended else "length") and (ended or len(ids) == 8),
                        f"Stop rule differs: {where}")
                completion = decode(ids[:-1] if ended else ids)
                require(completion == row["completion"], f"Decoded text differs: {where}")
                parsed = parse_answer(completion)
                values = dict(completion=parsed in p["answers"], parsed=parsed, text=completion,
                              first_text=decode([ids[0]]))
                if p["source"] == "w4":
                    hist = reference[where]
                    require(hist["input_ids"] == inputs and hist["digit_ids"] == row["digit_ids"]
                            and all(decode([i]) == str(d) for d, i in enumerate(row["digit_ids"])),
                            f"W4 tokenization differs: {where}")
                    digit = rank_digit(row)
                    if row["top_id"] in row["digit_ids"]:
                        i = row["digit_ids"].index(row["top_id"])
                        require(row["digit_logits"][i] == max(row["digit_logits"]), f"Inconsistent top token: {where}")
                    hist_digit = rank_digit(hist)
                    values.update(immediate_gold=ids[0] == row["digit_ids"][p["gold"]],
                                  w4_digit=hist_digit == p["gold"], repeat_digit=digit == p["gold"],
                                  digit_id_match=digit == hist_digit, top_id_match=ids[0] == hist["top_id"],
                                  w4_unrestricted=hist["top_id"] == hist["digit_ids"][p["gold"]])
                else:
                    require(row["digit_logits"] == row["digit_ids"] == [], f"Unexpected digit probes: {where}")
                measurements[where] = values
            check_precision(receipt, model, reference)
            checks[model] = receipt
    require(len({c["environment"]["cuda_visible_devices"] for c in checks.values()}) == 2,
            "Sibling workers reported the same GPU")
    return measurements, checks, run


def rate(x):
    n, k, z = len(x), int(x.sum()), 1.959963984540054
    p = k / n
    center = p + z*z / (2*n)
    radius = z * math.sqrt(p * (1-p) / n + z*z / (4*n*n))
    den = 1 + z*z / n
    return dict(n=n, correct=k, pct=100*p, lo=100*max(0., (center-radius)/den),
                hi=100*min(1., (center+radius)/den))


def strata_weights(items):
    rng = np.random.default_rng(RNG_SEED)
    groups = defaultdict(list)
    for i, p in enumerate(items):
        groups[p["seed"], p["category"]].append(i)
    weights = np.zeros((DRAWS, len(items)), dtype=np.int16)
    for cols in groups.values():
        n = len(cols)
        weights[:, cols] = rng.multinomial(n, np.full(n, 1/n), size=DRAWS)
    return weights


def paired(x, weights):
    draws = (weights @ x) * (100.0 / len(x))
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(delta_pp=float(100*x.mean()), lo=float(lo), hi=float(hi))


def summarize_panel(items, measurements, metrics, intervals=False):
    seed_idx = {str(s): np.array([i for i, p in enumerate(items) if p["seed"] == s], dtype=int)
                for s in SEEDS if any(p["seed"] == s for p in items)}
    weights = strata_weights(items) if intervals else None
    points, contrasts, vectors = {}, {}, {}

    def by_seed(x):
        return dict(**rate(x), seeds={s: rate(x[idx]) for s, idx in seed_idx.items()})

    for model in MODELS:
        points[model] = {}
        for depth in DEPTHS:
            cells = [measurements[model, depth, p["id"]] for p in items]
            point = {}
            for metric in metrics:
                vector = np.array([cell[metric] for cell in cells], dtype=np.int16)
                vectors[model, depth, metric] = vector
                point[metric] = by_seed(vector)
            if "completion" in metrics and "w4_digit" in metrics:
                gen, digit = (vectors[model, depth, m] for m in ("completion", "w4_digit"))
                point["agreement"] = by_seed(gen == digit)
                point["contingency"] = dict(both_correct=int(sum((gen == 1) & (digit == 1))),
                                            completion_only=int(sum(gen > digit)), w4_only=int(sum(gen < digit)),
                                            both_wrong=int(sum((gen == 0) & (digit == 0))))
            points[model][str(depth)] = point
    for start, end in ((1, 8), (8, 128)):
        transition = {}
        for metric in (m for m in metrics if m in ("completion", "w4_digit", "w4_unrestricted")):
            changes = {m: vectors[m, end, metric] - vectors[m, start, metric] for m in MODELS}
            changes["interaction"] = changes["llama4"] - changes["regular"]
            transition[metric] = {}
            for model, diff in changes.items():
                def describe(idx):
                    x = diff[idx]
                    stats = paired(x, weights[:, idx]) if intervals else dict(delta_pp=float(100*x.mean()))
                    if model in MODELS:
                        stats.update(gained=int(sum(x > 0)), lost=int(sum(x < 0)))
                    return stats
                stats = describe(slice(None))
                stats["seeds"] = {s: describe(idx) for s, idx in seed_idx.items()}
                transition[metric][model] = stats
        contrasts[f"{start}_to_{end}"] = transition
    return dict(n=len(items), points=points, contrasts=contrasts)



def exploratory(items, rows):
    """Post-run descriptive diagnostics. Keep fixed endpoints and displays unchanged."""
    sample = [p for p in items if p["source"] == "w4"]
    diagnostics = {}
    for model in MODELS:
        tasks = {}
        openings = {}
        invalid_openers = {}
        for depth in DEPTHS:
            digit_rows = [rows[model, depth, p["id"]] for p in sample]
            if depth in (1, 8):
                tasks[depth] = {}
                for task in CATEGORIES:
                    group = [r for p, r in zip(sample, digit_rows) if p["category"] == task]
                    tasks[depth][task] = {metric: int(sum(r[metric] for r in group))
                                          for metric in ("completion", "repeat_digit", "w4_digit")}
                    tasks[depth][task]["n"] = len(group)
            # Disjoint by first-token ID (gold digit), then whitespace-only
            # decoded token, then any remaining token. Cross with the ultimate
            # leading-answer grade to distinguish rescue and invalidation.
            opening = {group: {"correct": 0, "wrong_unit": 0, "unparsed": 0}
                       for group in ("gold_digit", "whitespace", "other")}
            for r in digit_rows:
                group = ("gold_digit" if r["immediate_gold"] else
                         "whitespace" if r["first_text"].isspace() else "other")
                outcome = "correct" if r["completion"] else "unparsed" if r["parsed"] is None else "wrong_unit"
                opening[group][outcome] += 1
            openings[depth] = opening
            invalid_openers[depth] = [
                {"id": p["id"], "task": p["category"], "gold": p["gold"], "completion": r["text"]}
                for p, r in zip(sample, digit_rows) if r["immediate_gold"] and not r["completion"]]
        stability = {}
        for source in ("w4", "plain"):
            def count(group):
                exact = sum(rows[model, 8, p["id"]]["text"] == rows[model, 128, p["id"]]["text"]
                            for p in group)
                return {"n": len(group), "identical_text": exact}
            group = [p for p in items if p["source"] == source]
            stats = count(group)
            stats["seeds"] = {str(seed): count([p for p in group if p["seed"] == seed]) for seed in SEEDS}
            stability[source] = stats
        diagnostics[model] = dict(task_counts=tasks, first_token_and_completion=openings,
                                  gold_first_token_scored_wrong=invalid_openers,
                                  identical_decoded_text_8_to_128=stability)
    return diagnostics

def summarize(archive, historical):
    corpus, reference = get_reference(historical)
    manifest = (BASE / "prompts.jsonl").read_bytes()
    require(manifest == freeze(historical), "Frozen prompts or display examples differ")
    items = jsonl(manifest)
    check_manifest(items, corpus)
    rows, checks, run = load_measurements(archive, items, reference)
    sample = [p for p in items if p["source"] == "w4"]
    plain = [p for p in items if p["source"] == "plain"]
    shown = [p for p in items if p["display"]]
    archive_rows = {k: dict(w4_digit=rank_digit(r) == r["gold"],
                            w4_unrestricted=r["top_id"] == r["digit_ids"][r["gold"]])
                    for k, r in reference.items()}
    metrics = ("completion", "w4_digit", "repeat_digit", "w4_unrestricted", "digit_id_match", "top_id_match")
    panels = dict(sample=summarize_panel(sample, rows, metrics, True),
                  plain=summarize_panel(plain, rows, ["completion"]),
                  full_w4=summarize_panel(corpus, archive_rows, ["w4_digit", "w4_unrestricted"], True))
    for source in ("w4", "plain"):
        subset = [p for p in shown if p["source"] == source]
        if subset:
            panels[f"display_{source}"] = summarize_panel(subset, rows, metrics if source == "w4" else ["completion"])
    # Compare each subset directly to its parent, preserving the direction and scale
    # of the display bias and the historical sample-selection difference.
    representation = {}
    for small, large, metric in (("display_w4", "sample", "completion"),
                                 ("display_plain", "plain", "completion"),
                                 ("sample", "full_w4", "w4_digit"),
                                 ("display_w4", "full_w4", "w4_digit")):
        gap = {}
        for model in MODELS:
            gap[model] = {}
            for depth in DEPTHS:
                def pct(panel):
                    return panels[panel]["points"][model][str(depth)][metric]["pct"]
                gap[model][str(depth)] = pct(small) - pct(large)
        representation[f"{small}_minus_{large}_pp"] = gap
    parity = {}
    for model in MODELS:
        parity[model] = {}
        for metric in ("digit_id_match", "top_id_match"):
            parity[model][metric + "_mismatches"] = [
                {"id": item["id"], "depth": d} for item in sample for d in DEPTHS
                if not rows[(model, d, item["id"])][metric]]
    main = panels["sample"]["contrasts"]["1_to_8"]
    direction = {metric: main[metric]["llama4"]["delta_pp"] > 0
                 and main[metric]["regular"]["delta_pp"] < 0
                 for metric in ("completion", "w4_digit")}
    display = []
    for p in shown:
        cells = {}
        for model in MODELS:
            cells[model] = {}
            for depth in DEPTHS:
                record = rows[model, depth, p["id"]]
                cells[model][str(depth)] = dict(completion=record["text"], correct=record["completion"],
                                               parsed=record["parsed"])
        display.append(dict(**p, cells=cells))
    return dict(archive_sha256=digest(archive.read_bytes()), w4_archive_sha256=W4_HASH,
                thresholds=dict(bootstrap_seed=RNG_SEED, bootstrap_draws=DRAWS),
                revisions=MODELS, checks={m: r["validation"] for m, r in checks.items()}, run=run,
                row_count=len(rows), panels=panels, display=display, representation=representation,
                replay=parity, recurrent_up_regular_down_1_to_8=direction, exploratory=exploratory(items, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--w4", type=Path, default=W4/"trained-depth-sweep-results.zip")
    parser.add_argument("--out", type=Path, default=BASE/"summary.json")
    args = parser.parse_args()
    summary = summarize(args.archive, args.w4)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
