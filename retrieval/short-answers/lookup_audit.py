"""Post hoc lookup sensitivity on archived continuations. No model execution.

python lookup_audit.py results/highlighter-answers-results.zip
Writes lookup-items.csv and lookup-sensitivity.json next to this script.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from audit import DEPTHS, MODELS, SEEDS, interval, parse_answer, prediction_losses, read_run, resampling, settle_slot


ROOT = Path(__file__).resolve().parent


def labels(prompt):
    entries, query = prompt.removesuffix("=").split(". Follow names to a digit. Value of ")
    values = dict(pair.split("=") for pair in entries.split(", "))
    target = values[query]
    return query, target if target in values else ""


def parse_lookup_integer(text, eos, accept_period):
    value = parse_answer(text, eos)
    if value is None and accept_period and not eos:
        # Only relax the ambiguous terminal period at the six-token horizon.
        match = re.fullmatch(r"\s*([0-9]+)\.", text)
        if match:
            return match[1]
    return value


def read_field(case, record, accept_period):
    text, eos = record["generated_text"], record["eos"]
    primary = parse_answer(text, eos)
    query, alias = labels(case["prompt"])
    answer = parse_lookup_integer(text, eos, accept_period)
    reason = "leading integer" if primary is not None else "leading integer with terminal period"
    if answer is None:
        reason = "no explicit eligible field"
        # The label must start the answer, be exact (including case) and lie on the query path.
        match = re.match(r"\s*([a-z]+)(?:\s*(=)\s*|\s+(is)\s+)", text)
        if match and match[1] in {query, alias}:
            answer = parse_lookup_integer(text[match.end():], eos, accept_period)
            if answer is None:
                reason = "eligible label without complete integer"
            else:
                role = "query" if match[1] == query else "alias"
                reason = f"{role} {match[2] or match[3]} integer"
        elif match:
            reason = "ineligible label"
    return dict(id=case["id"], seed=case["seed"], prompt=case["prompt"], query=query, alias=alias,
                variant="period" if accept_period else "strict", gold=case["answer"], model=record["model"], depth=record["depth"], primary=primary,
                alternate=answer, primary_correct=primary == case["answer"],
                alternate_correct=answer == case["answer"], reason=reason,
                generated_text=text, eos=eos)


def summarize(corpus, raw, accept_period):
    full_weights = resampling(corpus)
    lookup_indices = [i for i, c in enumerate(corpus) if c["category"] == "lookup"]
    cases = [corpus[i] for i in lookup_indices]
    weights = full_weights[:, lookup_indices]
    seed = np.array([c["seed"] for c in cases])
    models = {}
    all_rows = []
    for model in MODELS:
        trajectories = raw[model]
        depths = sorted(trajectories[cases[0]["id"]])
        rows = {d: [read_field(c, trajectories[c["id"]][d], accept_period) for c in cases] for d in depths}
        all_rows.extend(r for rs in rows.values() for r in rs)
        before_depth, after_depth = DEPTHS[model][1], DEPTHS[model][-1]
        groups = {}
        for panel in ("all", *SEEDS):
            mask = np.ones(len(cases), dtype=bool) if panel == "all" else seed == panel
            w = weights[:, mask].astype(np.int16)
            n = int(mask.sum())

            def counts(metric):
                v = np.asarray(metric, dtype=np.int16)[mask]
                count = w @ v
                return dict(count=int(count[0]), fraction=interval(count / n))

            stages = {}
            for d in depths:
                rs = rows[d]
                reasons = Counter(r["reason"] for r, keep in zip(rs, mask) if keep)
                expanded = [r["reason"].startswith(("query ", "alias ")) for r in rs]
                stages[d] = dict(
                    primary_correct=counts([r["primary_correct"] for r in rs]),
                    alternate_correct=counts([r["alternate_correct"] for r in rs]),
                    explicit_label_with_integer=counts(expanded),
                    explicit_label_correct=counts([b and r["alternate_correct"] for b, r in zip(expanded, rs)]),
                    reasons=dict(sorted(reasons.items())),
                )
            changes = {}
            for metric in ("primary_correct", "alternate_correct"):
                before = np.array([r[metric] for r in rows[before_depth]])
                after = np.array([r[metric] for r in rows[after_depth]])
                changes[metric] = dict(fixes=counts(~before & after), breaks=counts(before & ~after),
                                       net=counts(after.astype(int) - before.astype(int)))
            unique = {r["id"] for d in depths for r, keep in zip(rows[d], mask)
                      if keep and r["reason"].startswith(("query ", "alias "))}
            groups[str(panel)] = dict(n=n, stages=stages, second_to_final=changes,
                                      lookup_items_with_explicit_label_at_any_depth=len(unique))
        lookup_answers = {(r["id"], r["depth"]): r["alternate"] for rs in rows.values() for r in rs}
        slots, final_correct = [], []
        for c in corpus:
            predictions = []
            for d in DEPTHS[model]:
                r = trajectories[c["id"]][d]
                if c["category"] == "lookup":
                    value = lookup_answers[c["id"], d]
                else:
                    value = parse_answer(r["generated_text"], r["eos"])
                predictions.append(value)
            slots.append(settle_slot([v == predictions[-1] for v in predictions]))
            final_correct.append(predictions[-1] == c["answer"])
        prediction = prediction_losses(full_weights, np.array(final_correct),
                                       np.array([c["seed"] for c in corpus]),
                                       np.array([c["category"] for c in corpus]), np.array(slots))
        models[model] = dict(before_depth=before_depth, after_depth=after_depth, panels=groups,
                             all_tasks_answer_settle_prediction=prediction)
    return models, all_rows


def write_outputs(archive, root, out):
    corpus, raw, _ = read_run(archive, root)
    variants = {}
    rows = []
    for key in ("strict", "period"):
        variants[key], scored = summarize(corpus, raw, accept_period=key == "period")
        rows.extend(scored)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lookup-items.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(analysis="Post hoc sensitivity on lookup. Preserve primary leading integer. Otherwise accept "
                   "only an exact leading query or its actual one-hop alias, followed by '=' or whitespace-delimited "
                   "'is', then a complete integer under the preregistered parser. Never resolve an emitted label to "
                   "an unstated number. Strict keeps the preregistered boundary rule. Period also accepts a terminal "
                   "period on a complete-looking numeral at the six-token limit, for plain and labeled lookup answers. "
                   "The refitted all-task predictor changes only lookup parsing, including its final target and settle "
                   "stage; its folds, shrinkage, resampling, and other three tasks match the primary analysis.",
                   variants=variants)
    (out / "lookup-sensitivity.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    write_outputs(args.archive, args.root, args.out)
