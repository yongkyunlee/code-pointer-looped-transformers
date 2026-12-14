"""Recount the archived language-model completions under the Wave 1 scoring rule."""
import json
import re
from collections import Counter
from zipfile import ZipFile


RUN = "experiments/loop-transformer/ouro-depth-sweep"
REPORT = "markdowns/recurrent-pretraining/00zi_ouro-depth-sweep_results_claude.md"


def require(ok, message):
    if not ok:
        raise ValueError(f"Language audit: {message}")


def model_scores(archive, summary, model, depths):
    """Keep executed runs only. The archive copies Ouro/Qwen rows for two Huginn seeds."""
    receipt = json.loads(archive.read(f"{model}-receipt.json"))
    seeds = receipt["executed_seeds"]
    require(seeds == summary["execution"][model]["executed_seeds"], f"{model} executed seeds")
    prompts = {}
    labels = {(seed, depth): {} for seed in seeds for depth in depths}
    with archive.open(f"{model}.jsonl") as lines:
        for line in lines:
            row = json.loads(line)
            pid = row["prompt_id"]
            if row["kind"] == "prompt":
                require(pid not in prompts, f"{model} duplicate prompt {pid}")
                prompts[pid] = row["text"], row["gold"]
            elif (row["kind"] == "generation" and row["arm"] == "plain"
                  and row["reused_seed"] is None and row["depth"] in depths):
                by_prompt = labels[row["seed"], row["depth"]]
                require(pid not in by_prompt, f"{model} duplicate completion {pid}")
                by_prompt[pid] = row["label"]

    scores = {}
    for (seed, depth), panel in labels.items():
        require(panel.keys() == prompts.keys(), f"{model}/{seed}/{depth} incomplete panel")
        result = summary["models"][model]["plain"]["depths"][str(depth)]
        require(dict(Counter(panel.values())) == result["failure_counts"][str(seed)],
                f"{model}/{seed}/{depth} labels disagree with summary.json")
        require(len(panel) == result["accuracy"]["seeds"][str(seed)]["n_prompts"],
                f"{model}/{seed}/{depth} denominator disagrees with summary.json")
        scores[seed, depth] = {pid for pid, label in panel.items() if label == "correct"}
    return prompts, scores, seeds


def collect(sources):
    summary = json.loads(sources.text(f"{RUN}/summary.json"))
    report = sources.text(REPORT)
    estimates = {}
    correct = {}
    prompts = None
    with ZipFile(sources.archive(f"{RUN}/ouro-depth-sweep-results.zip")) as archive:
        for model, extended in (("ouro", 16), ("qwen", 4)):
            native = summary["models"][model]["plain"]["reference"]
            depths = (native, extended, 32) if model == "ouro" else (native, extended)
            panel, scores, seeds = model_scores(archive, summary, model, depths)
            if prompts is None:
                prompts = panel
            require(panel == prompts, f"{model} prompt texts or target answers differ")
            require(len(seeds) == 1, f"{model} expected one deterministic run")
            baseline, extra = scores[seeds[0], native], scores[seeds[0], extended]
            estimates[model] = {
                "native_depth": native, "extended_depth": extended,
                "native_correct": len(baseline), "extended_correct": len(extra),
                "lost": len(baseline - extra), "gained": len(extra - baseline),
            }
            correct[model] = baseline, extra
            if model == "ouro":
                estimates["ouro_at_32"] = len(scores[seeds[0], 32])

        protocol = archive.read("source/PREREGISTRATION.md").decode()
        layer_range = re.search(r"run layers (\d+) through (\d+) a total of", protocol)
        require(layer_range is not None, "missing Qwen repeat range in frozen protocol")
        first, last = map(int, layer_range.groups())
        estimates["qwen"]["middle_layers"] = last - first + 1
        reference = summary["models"]["huginn"]["plain"]["reference"]
        depths = (reference, 64, 128)
        panel, scores, seeds = model_scores(archive, summary, "huginn", depths)
        require(panel == prompts, "Huginn prompt texts or target answers differ")
        stable = scores[seeds[0], reference]
        require(all(ids == stable for ids in scores.values()),
                "Huginn's correct prompts changed across seeds or measured late depths")
        estimates["huginn"] = {"reference_depth": reference, "last_depth": max(depths),
                               "correct": len(stable), "seeds": seeds}

    estimates["prompt_rows"] = [
        {"id": pid, "ouro_native": pid in correct["ouro"][0], "ouro_extended": pid in correct["ouro"][1],
         "qwen_native": pid in correct["qwen"][0], "qwen_extended": pid in correct["qwen"][1]}
        for pid in prompts
    ]
    ouro, qwen = correct["ouro"][1], correct["qwen"][1]
    estimates["n_prompts"] = n = len(prompts)
    estimates["extended_comparison"] = {
        "ouro_only": len(ouro - qwen), "qwen_only": len(qwen - ouro), "tied": n - len(ouro ^ qwen),
    }

    shared_native = correct["ouro"][0] & correct["qwen"][0]
    estimates["shared_native_correct"] = {
        "n_prompts": len(shared_native),
        "ouro_extended_correct": len(shared_native & ouro),
        "qwen_extended_correct": len(shared_native & qwen),
    }

    # 00zi reports the four-pass Qwen point separately from its eight-pass table.
    # Check specific model/depth statements so an unrelated matching numeral cannot pass.
    require(f"out of {n}" in report, "00zi panel denominator differs")
    ouro, qwen = estimates["ouro"], estimates["qwen"]
    require(f'{ouro["native_correct"]} at four, six and eight loops, '
            f'and {ouro["extended_correct"]} at sixteen.' in report
            and (ouro["native_depth"], ouro["extended_depth"]) == (4, 16), "00zi Ouro at 4 and 16")
    require(f'| Ouro, 4 to 32 loops | {ouro["native_correct"]} → {estimates["ouro_at_32"]} |' in report,
            "00zi Ouro at 32")
    require(f'| Qwen, 1 to 8 middle passes | {qwen["native_correct"]} →' in report
            and qwen["native_depth"] == 1, "00zi Qwen native score")
    require("At four passes the plain and damped versions scored zero and five." in report
            and (qwen["extended_depth"], qwen["extended_correct"]) == (4, 0), "00zi Qwen plain at 4")
    require(f'middle {qwen["middle_layers"]} layers' in report, "00zi Qwen layer range")
    h = estimates["huginn"]
    require(f'| Huginn, {h["reference_depth"]} to {h["last_depth"]} loops | {h["correct"]} → {h["correct"]} |'
            in report, "00zi Huginn at 32 and 128")
    return estimates
