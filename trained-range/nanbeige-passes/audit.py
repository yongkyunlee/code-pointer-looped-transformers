"""Rebuild scores, seed-level estimates and paired contrasts from complete raw JSONL shards."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from task_suite import build_cases, score

PASSES = (1, 2, 3, 4)
SEEDS = (1729, 1730, 1731, 1732)
METRICS = ("exact", "valid_json", "tool_name", "arguments")
T95 = 3.182446305284263  # t(.975), df=3, four independent data panels


EOS_ID = 166101
EOS_TEXT = "<|im_end|>"
FIRST_LINE = re.compile(r"[^\r\n]*\S[^\r\n]*?(?:\r\n|\n|\r)", flags=re.ASCII)


def check_response(raw, where):
    tokens = raw["token_ids"]
    if not 1 <= len(tokens) <= 48 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError(f"{where}: invalid generated tokens")
    if EOS_ID in tokens[:-1]:
        raise ValueError(f"{where}: generation continued after EOS")
    eos = tokens[-1] == EOS_ID
    text = raw["raw_decoded"]
    if eos:
        if not text.endswith(EOS_TEXT):
            raise ValueError(f"{where}: EOS token absent from decoded output")
        text = text[:-len(EOS_TEXT)]
    body = raw["decoded_body"]
    # SentencePiece may join trailing whitespace differently around an EOS token.
    if (eos and text.strip() != body.strip()) or (not eos and text != body):
        raise ValueError(f"{where}: raw decoding disagrees with the recorded body")
    text = body
    first_line = FIRST_LINE.search(text)
    if first_line:
        text = text[:first_line.end()].rstrip("\r\n")
        stop = "newline"
    elif eos:
        stop = "eos"
    elif len(tokens) == 48:
        stop = "limit"
    else:
        raise ValueError(f"{where}: unexplained end of generation")
    if text != raw["response"] or text != raw["text"] or stop != raw["stop"]:
        raise ValueError(f"{where}: decoded text, scored response or stopping reason mismatch")


def validated_rows(paths):
    cases = {case["prompt_id"]: case for case in build_cases()}
    if len(cases) != 384:
        raise ValueError(f"Expected 384 prompt IDs, got {len(cases)}")
    missing = {(pid, depth) for pid in cases for depth in PASSES}
    rows = []
    for path in paths:
        with path.open() as handle:
            for line_no, line in enumerate(handle, 1):
                raw = json.loads(line)
                pair = raw["prompt_id"], raw["passes"]
                where = f"{path}:{line_no}: {pair}"
                if type(raw["passes"]) is not int or pair not in missing:
                    raise ValueError(f"{where}: unexpected or duplicate row")
                missing.remove(pair)
                case = cases[pair[0]]
                digest = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()
                if (raw["prompt_sha256"] != digest or raw["target"] != case["target"]
                        or raw["prompt"] != case["prompt"]):
                    raise ValueError(f"{where}: prompt digest or target mismatch")
                for key in ("seed", "item", "family", "wording", "shots", "case_id", "task", "error", "dependencies"):
                    if key in raw and raw[key] != case[key]:
                        raise ValueError(f"{where}: metadata mismatch for {key}")
                check_response(raw, where)
                scores = score(raw["response"], case["target"])
                if "scores" in raw and raw["scores"] != scores:
                    raise ValueError(f"{where}: disagreement with stored scores")
                for metric in METRICS:
                    if metric in raw and raw[metric] != scores[metric]:
                        raise ValueError(f"{where}: disagreement on {metric}")
                rows.append({**case, **scores, "passes": pair[1]})
    if missing:
        raise ValueError(f"{len(missing)} missing generations; e.g. {min(missing)}")
    return rows


def groups(row):
    yield "all", "all"
    yield row["family"], "all"
    yield row["family"], f"wording={row['wording']}"
    yield row["family"], f"shots={row['shots']}"
    yield row["family"], f"{row['wording']}/{row['shots']}"
    yield row["family"], f"outcome={'error' if row['error'] else 'success'}"
    if row["family"] == "w6":
        yield "w6", f"dependencies={row['dependencies']}"
    else:
        yield "hard", f"task={row['task']}"


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, out):
    # Each counter has one denominator and four marginal numerators. Syntax and
    # field accuracy use every response, including responses that failed to parse.
    counts = defaultdict(lambda: [0] * (len(METRICS) + 1))
    for row in rows:
        for group in groups(row):
            counter = counts[group, row["passes"], row["seed"]]
            counter[0] += 1
            for i, metric in enumerate(METRICS, 1):
                counter[i] += row[metric]
    cells = sorted({group for group, _, _ in counts})
    rates = {}
    estimates, seeds = [], []

    def add(group, depth, metric, comparison, values, successes=None, totals=None):
        center = mean(values)
        half = T95 * stdev(values) / math.sqrt(len(SEEDS))
        key = dict(family=group[0], condition=group[1], passes=depth, metric=metric,
                   comparison=comparison)
        estimates.append(dict(**key, correct=sum(successes) if successes else "",
                              n=sum(totals) if totals else "", mean=center,
                              low95=center-half, high95=center+half))
        for i, seed in enumerate(SEEDS):
            seeds.append(dict(**key, seed=seed, correct=successes[i] if successes else "",
                              n=totals[i] if totals else "", value=values[i]))

    for group in cells:
        for depth in PASSES:
            panel = [counts[group, depth, seed] for seed in SEEDS]
            totals = [c[0] for c in panel]
            if min(totals) == 0 or min(totals) != max(totals):
                raise ValueError(f"Unbalanced seed counts for {group}, passes={depth}: {totals}")
            for i, metric in enumerate(METRICS, 1):
                successes = [c[i] for c in panel]
                values = [100*k/n for k, n in zip(successes, totals)]
                rates[group, depth, metric] = values
                add(group, depth, metric, "rate", values, successes, totals)

    def diff(a, b):
        return [x-y for x, y in zip(a, b)]

    for group in cells:
        for depth in (1, 3, 4):
            for metric in METRICS:
                add(group, depth, metric, "vs_2", diff(rates[group, depth, metric],
                                                        rates[group, 2, metric]))

    # Hardness interaction. Difference the family changes within each seed
    # before estimating uncertainty, preserving the shared shipment and target.
    for depth in (3, 4):
        for metric in METRICS:
            changes = [diff(rates[(family, "all"), depth, metric],
                            rates[(family, "all"), 2, metric]) for family in ("hard", "w6")]
            add(("hard-w6", "all"), depth, metric, "vs_2_interaction", diff(*changes))

    # Marginal prompt contrasts average across the other balanced factor. Crossed
    # rates above keep the direct-with-examples and manual-with-examples split.
    for family in ("hard", "w6"):
        for condition_a, condition_b in (("shots=2", "shots=0"), ("wording=manual", "wording=direct")):
            for depth in PASSES:
                for metric in METRICS:
                    a = rates[(family, condition_a), depth, metric]
                    b = rates[(family, condition_b), depth, metric]
                    add((family, f"{condition_a} minus {condition_b}"), depth, metric,
                        "prompt_contrast", diff(a, b))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "estimates.csv", estimates)
    write_csv(out / "per-seed.csv", seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = validated_rows(args.shards)
    summarize(rows, args.out)
    print(f"Verified {len(rows)} distinct generations against the paired prompt grid.")


if __name__ == "__main__":
    main()
