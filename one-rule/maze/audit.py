"""Audit downloaded Kaggle evidence and compute paired differences on common test mazes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import make_maze


def audit(root):
    meta = json.loads((root / "run.json").read_text())
    for name, expected in meta["source"].items():
        assert hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() == expected
    by_seed = {}
    train_hashes = {}
    for folder in sorted((root / "test").iterdir()):
        if not folder.is_dir() or not (folder / "metrics.json").exists():
            continue
        seed, kind = folder.name.split("-")
        metrics = json.loads((folder / "metrics.json").read_text())
        checkpoint = root / "fits" / (folder.name + ".pt")
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == metrics["checkpoint_sha256"]
        training = json.loads(checkpoint.with_suffix(".json").read_text())
        assert (str(training["seed"]), training["kind"]) == (seed, kind)
        assert training["log"][-1]["step"] == meta["steps"]
        train_hashes.setdefault(seed, set()).add(training["stream_hash"])
        rows = json.loads((folder / "rows.json").read_text())
        grouped = {}
        for r in rows:
            group = grouped.setdefault((r["size"], r["arm"], r["blocks"]), {})
            assert r["index"] not in group
            group[r["index"]] = r
        for score in metrics["scores"]:
            group = grouped[score["size"], score["arm"], score["blocks"]]
            assert set(group) == set(range(metrics["count"]))
            for field in ("exact", "f1"):
                assert np.isclose(np.mean([r[field] for r in group.values()]), score[field])
        for example in json.loads((folder / "example-zero.json").read_text()):
            truth = make_maze(example["size"], "test", 0)
            assert np.array_equal(example["path"], truth.path)
            assert np.array_equal(example["grid"], truth.grid)
            pred = np.asarray(example["predicted"], bool)
            r = grouped[example["size"], example["arm"], example["blocks"]][0]
            assert r["exact"] == np.array_equal(pred, truth.path)
            assert r["missed"] == (truth.path & ~pred).sum()
        by_seed.setdefault(seed, {}).update(grouped)
    seeds = sorted(by_seed)
    assert {int(s) for s in seeds} == set(meta["seeds"])
    assert all(len(hashes) == 1 for hashes in train_hashes.values())
    assert len(set.union(*train_hashes.values())) == len(seeds)
    for seed in seeds:
        kinds = [p.stem.split("-")[-1] for p in (root / "fits").glob(f"{seed}-*.pt")]
        assert set(kinds) == ({"tied","untied","deep","narrow"} if int(seed) == meta["seeds"][0] else {"tied","untied"})
    output = {}
    for size, depth in [(9, 16), (17, 32)]:
        for baseline in ["tied", "untied"]:
            for metric in ("exact", "f1"):
                deltas = []
                for seed in seeds:
                    first = by_seed[seed][size, "tied", depth]
                    second = by_seed[seed][size, baseline, 8]
                    assert set(first) == set(second)
                    deltas.append([first[i][metric] - second[i][metric] for i in sorted(first)])
                mean = np.mean(deltas, axis=0)
                # Bootstrap the common test mazes, conditional on these fitted seeds.
                rng = np.random.default_rng(772)
                boot = mean[rng.integers(0, len(mean), (10000, len(mean)))].mean(axis=1)
                output[f"{size}_{metric}_extra_vs_{baseline}_native"] = dict(
                    delta=float(mean.mean()), by_seed=np.mean(deltas, axis=1).tolist(),
                    interval=np.quantile(boot, [.025, .975]).tolist())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
