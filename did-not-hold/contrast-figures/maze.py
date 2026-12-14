"""Recompute W8 maze path F1 from the two independent Wave 1 runs."""
import io
import json
import math
import re
from statistics import fmean
from zipfile import ZipFile

import numpy as np


BASE = "experiments/loop-transformer/"
REPORTS = "markdowns/recurrent-pretraining/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_mean(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            f"{label}: raw {actual}, summary {expected}")


def check_text(passage, words, source):
    require(words in passage, f"Missing measurement in {source}: {words}")


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def board_scores(data, truth):
    predicted = np.unpackbits(data, axis=1, bitorder="little")[:, :truth.shape[1]]
    true_positives = (predicted & truth).sum(axis=1)
    board_f1 = 2 * true_positives / (predicted.sum(axis=1) + truth.sum(axis=1))
    return float(board_f1.mean()), float((predicted == truth).all(axis=1).mean())


def film(sources):
    directory = BASE + "maze-film/evidence/"
    audit = json.loads(sources.text(directory + "audit.json"))
    report = sources.text(REPORTS + "00zf_maze-film_results_claude.md")
    arms = {"tied": ("tied_04", "tied_05", "tied_16"), "untied": ("native_08", "repeat_32")}
    scores = {}
    with ZipFile(sources.archive(directory + "maze-film-results-slim.zip")) as archive:
        runner = archive.read("source/runner.py").decode()
        block_index = re.search(r"h = model.step\(h, x, \d+ \+ extra, block_index=(\d+)\)", runner)
        block_budget = re.search(r"range\((\d+) \* max\(loops\)\)", runner)
        require(block_index and block_budget, "Missing layer-repeat schedule in maze-film runner")
        repeated_layer = int(block_index[1]) + 1
        blocks_per_loop = int(block_budget[1])
        run = json.loads(archive.read("run.json"))
        seeds, final = run["seeds"], max(run["updates"])
        require(seeds == audit["seed_ids"] and final == max(audit["updates"]), "Maze film run mismatch")
        with np.load(io.BytesIO(archive.read("fixtures/test17.npz")), allow_pickle=False) as fixtures:
            n, size, _ = fixtures["path"].shape
            truth = fixtures["path"].reshape(n, -1)
        for i, seed in enumerate(seeds):
            fits = []
            for kind, channels in arms.items():
                stem = f"fits/{seed}/{kind}/"
                fits.append(json.loads(archive.read(stem + "fit.json")))
                with np.load(io.BytesIO(archive.read(stem + f"{final:04d}-test17.npz")),
                             allow_pickle=False) as packed:
                    for channel in channels:
                        f1, exact = board_scores(packed[channel], truth)
                        scores[seed, channel] = f1, exact
                        for metric, value in (("f1", f1), ("exact", exact)):
                            ref = audit["means"][f"{kind}/test17/{channel}/{metric}"][i][-1]
                            check_mean(value, ref, f"maze film {seed}/{channel}/{metric}")
            for key in ("initial_pair_hash", "stream_hash", "label_stream_hash"):
                require(fits[0][key] == fits[1][key], f"Unpaired fits for {seed}: {key}")

    results = {"seeds": len(seeds), "boards": n, "board_side": size}
    for kind, name, interval in (("tied", "looped", "loop16_minus_4_final"),
                                 ("untied", "regular", "regular32_minus_8_final")):
        start, end = arms[kind][0], arms[kind][-1]
        rows = []
        for seed in seeds:
            native = scores[seed, start][0]
            extended = scores[seed, end][0]
            rows.append(dict(seed=seed, native=native, extended=extended, delta=extended - native))
        result = {key: fmean(row[key] for row in rows) for key in ("native", "extended", "delta")}
        check_mean(result["delta"], audit["intervals"]["f1"][interval]["mean"], interval)
        result.update(native_depth=int(start.split("_")[1]), extended_depth=int(end.split("_")[1]),
                      gained_seeds=sum(row["delta"] > 0 for row in rows), by_seed=rows)
        results[name] = result
    looped, regular = results["looped"], results["regular"]
    regular["repeated_layer"] = repeated_layer
    looped["blocks_per_loop"] = blocks_per_loop
    results["looped_higher_delta"] = sum(
        a["delta"] > b["delta"] for a, b in zip(looped["by_seed"], regular["by_seed"]))
    fifth = fmean(scores[seed, "tied_05"][0] for seed in seeds)
    results["five_loop"] = dict(mean=fifth, gained_seeds=sum(
        scores[seed, "tied_05"][0] > scores[seed, "tied_04"][0] for seed in seeds))
    results["looped_exact"] = {name: fmean(scores[seed, key][1] for seed in seeds)
                               for name, key in (("native", "tied_04"), ("extended", "tied_16"))}
    # Connect derived values to the named comparisons in 00zf at publication precision.
    for words in (f"On {n} new {size}×{size} mazes",
                  f"rose from {looped['native']:.3f} to {fifth:.3f}",
                  f"At sixteen loops, F1 fell to {looped['extended']:.3f}",
                  f"corresponding final change was {signed(looped['delta'])}",
                  f"regular model scored {regular['native']:.3f} F1 at eight blocks",
                  f"{regular['extended']:.3f} at 32",
                  f"from eight to 32 was {signed(regular['delta'])}"):
        check_text(report, words, "00zf")
    for a, b in zip(looped["by_seed"], regular["by_seed"]):
        row = next(line for line in report.splitlines() if line.startswith(f"| {a['seed']} |"))
        cells = row.split("|")
        for column, arm in ((3, a), (4, b)):
            require(cells[column].strip().startswith(signed(arm["delta"]) + " ["),
                    f"00zf per-seed depth change disagrees for {arm['seed']}")
    return results


def recipes(sources):
    directory = BASE + "maze-recipes/"
    summary = json.loads(sources.text(directory + "summary.json"))
    report = sources.text(REPORTS + "00ze_maze-recipes_results_claude.md")
    # These are different fits from the film, with three seeds and a separate test set.
    labels = {"fixed4": "Fixed 4, final loss", "random_all": "Random 2–8, loss at every loop",
              "fixed16": "Fixed 16, final loss"}
    depths = (4, 8, 16, 32)
    selected_blocks = {2 * depth for depth in depths}
    result = {"seeds": len(summary["seeds"])}
    with ZipFile(sources.archive(directory + "maze-recipes-results.zip")) as archive:
        for recipe, label in labels.items():
            by_depth = {depth: [] for depth in depths}
            for seed in summary["seeds"]:
                boards = {depth: {} for depth in depths}
                with archive.open(f"test/{seed}-{recipe}/paths.jsonl") as rows:
                    for row in map(json.loads, rows):
                        # Each loop makes two block calls. Archive rows count blocks.
                        if row["size"] != 17 or row["blocks"] not in selected_blocks:
                            continue
                        depth, idx = row["blocks"] // 2, row["index"]
                        require((row["recipe"], row["seed"], row["split"]) == (recipe, seed, "test")
                                and idx not in boards[depth], f"Bad recipe row for {recipe}/{seed}")
                        tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
                        boards[depth][idx] = 2 * tp / (2 * tp + fp + fn)
                for depth in depths:
                    require(set(boards[depth]) == set(range(128)), f"Missing 17×17 boards for {recipe}/{seed}")
                    by_depth[depth].append(fmean(boards[depth].values()))
            means = {}
            for depth, per_seed in by_depth.items():
                row = next(r for r in summary["test"] if (r["size"], r["recipe"], r["blocks"], r["metric"])
                           == (17, recipe, 2*depth, "f1"))
                for raw, expected in zip(per_seed, row["by_seed"]):
                    check_mean(raw, expected, f"maze recipes {recipe}/{depth}")
                means[str(depth)] = fmean(per_seed)
                check_mean(means[str(depth)], row["mean"], f"maze recipes {recipe}/{depth}")
            delta = means["16"] - means["4"]
            table = next(line for line in report.splitlines() if line.startswith(f"| {label} |"))
            check_text(table, " | ".join(f"{means[str(d)]:.3f}" for d in depths), "00ze " + label)
            check_text(table, f"| {signed(delta)} [", "00ze " + label)
            result[recipe] = dict(f1_by_loop=means, delta_4_to_16=delta)
    return result


def collect(sources):
    result = film(sources)
    result["recipes"] = recipes(sources)
    return result
