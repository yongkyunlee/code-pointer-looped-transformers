"""Reconstruct the four intermediate next-token readouts from Wave 1 token IDs."""

import gzip
import hashlib
import json
import re
from math import isclose
from statistics import mean
from zipfile import ZipFile


EXPERIMENT = "experiments/loop-transformer/highlighter-scale/"
REPORTS = "markdowns/recurrent-pretraining/"
MODELS = {
    "ouro": ("Ouro-1.4B", "Looped"),
    "retro": ("Recurrent Llama", "Looped"),
    "dense": ("Regular Llama", "Regular"),
    "qwen": ("Qwen2.5-1.5B", "Regular"),
}


def check(condition, message):
    if not condition:
        raise ValueError(f"Readout audit: {message}")


def published_rates(text, pattern, keys, models, source):
    match = re.search(pattern, text)
    check(match is not None, f"missing comparison in {source}")
    for key, reported in zip(keys, match.groups()):
        computed = f"{100 * models[key]['agreement']:.1f}"
        check(computed == reported, f"{source}: {key} reports {reported}% vs {computed}%")


def collect(sources):
    summary = json.loads(sources.text(EXPERIMENT + "summary.json"))
    seeds = summary["seeds"]
    models, passage_rates, llama_encodings = {}, {}, {}
    with ZipFile(sources.archive(EXPERIMENT + "highlighter-scale-results.zip")) as archive:
        corpus_bytes = archive.read("corpus.jsonl")
        check(hashlib.sha256(corpus_bytes).hexdigest() == summary["source_hashes"]["corpus.jsonl"],
              "archived passages differ from the Wave 1 summary")
        corpus = {row["id"]: row for row in map(json.loads, corpus_bytes.splitlines()) if row["split"] == "test"}
        check(len(corpus) == summary["test_passages"], "test corpus size")
        for key, (label, architecture) in MODELS.items():
            metadata = json.loads(archive.read(f"{key}.meta.json"))
            reference = summary["models"][key]
            check(metadata["repo"] == reference["checkpoint"] and metadata["revision"] == reference["revision"],
                  f"{key}: checkpoint identity")
            depths = metadata["depths"]
            final_depth = depths[-1]
            check(final_depth % 4 == 0, f"{key}: exact three-quarter sample")
            depth = 3 * final_depth // 4
            index = depths.index(depth)
            rates, matches, positions = {}, 0, 0
            with archive.open(f"{key}.jsonl.gz") as packed, gzip.open(packed, "rt", encoding="utf-8") as rows:
                for row in map(json.loads, rows):
                    if row["split"] != "test":
                        continue
                    pid = row["id"]
                    check(pid in corpus and pid not in rates, f"{key}: extra or duplicate passage {pid}")
                    check(all(row[field] == corpus[pid][field] for field in ("seed", "text", "category")),
                          f"{key}: different passage {pid}")
                    tokens = row["tokens"]
                    check(tokens and all(len(t["top"]) == len(depths) for t in tokens),
                          f"{key} {pid}: incomplete token predictions")
                    check(row["native_max_error"] == reference["native_final_max_error"] == 0,
                          f"{key} {pid}: final readout disagrees with native logits")
                    hits = sum(t["top"][index] == t["top"][-1] for t in tokens)
                    rates[pid] = hits / len(tokens)
                    matches += hits
                    positions += len(tokens)
                    if key in ("retro", "dense"):
                        llama_encodings.setdefault(key, {})[pid] = [
                            (t["id"], t["start"], t["end"]) for t in tokens
                        ]
            check(rates.keys() == corpus.keys(), f"{key}: same set of test passages")
            check(positions == reference["test_positions"], f"{key}: test position count")
            by_seed = {str(s): mean(rate for pid, rate in rates.items() if corpus[pid]["seed"] == s)
                       for s in seeds}
            agreement = mean(rates.values())
            if architecture == "Regular":
                metric = reference["quarter_lens_final_agreement"][str(depth)]
                check(isclose(agreement, metric["value"], abs_tol=1e-12), f"{key}: Wave 1 summary")
                for seed, value in by_seed.items():
                    check(isclose(value, metric["by_seed"][seed]["value"], abs_tol=1e-12),
                          f"{key}: Wave 1 summary for seed {seed}")
            models[key] = {
                "label": label, "architecture": architecture, "depth": depth, "final_depth": final_depth,
                "unit": "loop" if architecture == "Looped" else "layer", "agreement": agreement,
                "by_seed": by_seed, "matches": matches, "positions": positions,
            }
            passage_rates[key] = rates
    check(llama_encodings["retro"] == llama_encodings["dense"], "Llama siblings used different tokenizations")

    # The plan prints the looped rates. The Wave 1 write-up prints only the regular rates.
    plan = sources.text(REPORTS + "00v_loop_viral_experiments_v2_claude.html")
    contrast = plan.split('<section id="contrast"', 1)[1].split("</section>", 1)[0]
    published_rates(
        contrast, r"Ouro-1\.4B's top next token matched its final one at ([\d.]+)% of positions, "
        r"and the recurrent Llama at ([\d.]+)%\. At three-quarters depth, "
        r"the regular Llama matched at ([\d.]+)% and Qwen at ([\d.]+)%",
        ("ouro", "retro", "dense", "qwen"), models, "plan #contrast",
    )
    report = sources.text(REPORTS + "00zh_highlighter-scale_results_claude.md")
    published_rates(report, r"([\d.]+)% of positions for regular Llama and ([\d.]+)% for Qwen, averaged by passage",
                    ("dense", "qwen"), models, "00zh")

    passage_wins = {}
    for looped, regular in (("retro", "dense"), ("ouro", "qwen")):
        passage_wins[f"{looped}_over_{regular}"] = sum(
            passage_rates[looped][pid] > passage_rates[regular][pid] for pid in corpus
        )
    return {
        "models": models, "passages": len(corpus), "seeds": seeds, "passage_wins": passage_wins,
        "passages_by_seed": {str(s): sum(row["seed"] == s for row in corpus.values()) for s in seeds},
        "weighting": "Compute the fraction of matching top-token IDs in each test passage, then average passages equally.",
        "checks": [
            "All four rates reproduce #contrast at its displayed precision.",
            "The regular-model estimates and seed means reproduce summary.json; the rounded means reproduce 00zh.",
            "00zh gives the readout method, but prints no loop-3 agreement rate for Ouro or recurrent Llama.",
            "All four checkpoints saw the same test passages. The Llama siblings also used identical input IDs and offsets.",
        ],
    }
