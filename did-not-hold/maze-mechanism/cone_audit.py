"""Rebuild M4 and M6 estimates from the recorded cell and board measurements."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


BOOTSTRAPS = 2000
DIMS = (17, 17)
SHAPES = {"cone": (64, 5), "stop": (128, None)}


def checked(condition, context):
    if not condition:
        raise ValueError(context)


def read_boards(path, task):
    boards = defaultdict(dict)
    identities = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        identities.add((r["seed"], r["kind"]))
        index = r["board"]
        depth = r["lag" if task == "cone" else "loop"]
        checked(depth not in boards[index], f"duplicate depth in {path}")
        boards[index][depth] = r
    checked(len(identities) == 1, f"mixed or missing runs in {path}")
    seed, kind = identities.pop()
    checked(kind in ("tied", "untied"), f"unexpected architecture {kind}")
    n, steps = SHAPES[task]
    checked(set(boards) == set(range(n)), f"incomplete board set in {path}")
    expected = range(steps) if task == "cone" else range(1, 17 if kind == "tied" else 5)
    ids = []
    for i in range(n):
        checked(set(boards[i]) == set(expected), f"incomplete depths on board {i} in {path}")
        hashes = {r["grid"] for r in boards[i].values()}
        checked(len(hashes) == 1, f"board changed with depth in {path}")
        ids.append(hashes.pop())
    return (seed, kind), ids, boards


def cone_metrics(rows):
    measures = {}
    yy, xx = np.indices(DIMS)
    y, x = rows[0]["source"]
    radius = abs(yy - y) + abs(xx - x)
    offsite = radius > 0
    initial = np.asarray(rows[0]["l2"])
    checked(initial.shape == DIMS and np.all(initial[offsite] == 0),
            "patch changed an unselected cell at lag zero")
    measures["patch_l2_lag0"] = initial[y, x]
    measures["nonzero_sham_anywhere"] = float(any(r["sham_max"] > 0 for r in rows.values()))
    measures["max_sham_on_board"] = max(r["sham_max"] for r in rows.values())
    for lag in range(1, 5):
        r = rows[lag]
        checked(r["source"] == [y, x], "source moved")
        delta = np.asarray(r["l2"])
        att = np.asarray(r["attention"])
        checked(delta.shape == att.shape == DIMS and np.all(delta >= 0), "invalid cell map")
        checked(np.all(att >= 0) and np.isclose(att.sum(), 1, atol=1e-4), "invalid attention")
        total = delta[offsite].sum()
        k = f"lag{lag}_"
        measures[k + "no_offsite_change"] = float(total == 0)
        measures[k + "attention_self"] = att[y, x]
        measures[k + "attention_neighbors"] = att[radius == 1].sum()
        measures[k + "attention_uniform_neighbors"] = (radius == 1).mean()
        measures[k + "outside_block_radius"] = delta[radius > lag].sum() / total if total else np.nan
        if lag % 2 == 0:
            measures[k + "outside_loop_radius"] = (
                delta[radius > lag // 2].sum() / total if total else np.nan
            )
        rings = np.bincount(radius[offsite], weights=delta[offsite])
        measures[k + "r90"] = np.searchsorted(rings.cumsum(), 0.9 * total) if total else np.nan
    measures["r90_lag4_minus_lag1"] = measures["lag4_r90"] - measures["lag1_r90"]
    return measures


def stop_metrics(rows):
    measures = {}
    drifts, exact = [np.nan], [False]
    length = rows[1]["path_edges"]
    for t in range(1, len(rows) + 1):
        r = rows[t]
        checked(length == r["path_edges"] and r["tp"] + r["fn"] == length + 1, "path changed")
        checked(r["previous_norm"] > 0 and r["change"] >= 0, "invalid hidden norm")
        drifts.append(r["change"] / r["previous_norm"])
        exact.append(r["fp"] == 0 and r["fn"] == 0)
        measures[f"pair{t}_relative_change"] = drifts[t]
        measures[f"pair{t}_exact"] = int(exact[t])
    for horizon in sorted({4, len(rows)}):
        first = next((t for t in range(1, horizon + 1) if exact[t]), None)
        stop = next((t for t in range(2, horizon + 1)
                     if max(drifts[t - 1:t + 1]) <= .05), None)
        chosen = stop or horizon
        vals = dict(
            triggered=int(stop is not None), censored=int(stop is None),
            early=int(chosen < horizon), policy_pairs=chosen, pairs_saved=horizon - chosen,
            exact_policy=int(exact[chosen]), exact_horizon=int(exact[horizon]), exact_native=int(exact[4]),
            exact_policy_minus_horizon=int(exact[chosen]) - int(exact[horizon]),
            exact_policy_minus_native=int(exact[chosen]) - int(exact[4]),
            exact_at_trigger=int(exact[stop]) if stop else np.nan,
            ever_exact=int(first is not None),
            first_exact_change=drifts[first] if first else np.nan,
            trigger_before_first_exact=int(bool(stop and first and stop < first)),
            trigger_at_first_exact=int(bool(stop and first and stop == first)),
            trigger_after_first_exact=int(bool(stop and first and stop > first)),
            trigger_never_exact=int(bool(stop and first is None)),
            trigger_vs_edges_slope=(length, stop) if stop else (np.nan, np.nan),
        )
        for label, value in vals.items():
            measures[f"h{horizon}_" + label] = value
    return measures


def estimate(values, draws):
    valid = np.isfinite(values) if values.ndim == 1 else np.isfinite(values).all(1)
    weights = draws[:, valid]
    observed = values[valid]
    n = weights.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if values.ndim == 1:
            return (weights @ observed) / n, int(valid.sum())
        # OLS slope of observed stop pair as a function of true path length.
        x, y = observed.T
        sx, sy = weights @ x, weights @ y
        denominator = n * (weights @ (x * x)) - sx * sx
        numerator = n * (weights @ (x * y)) - sx * sy
        return np.where(denominator > 0, numerator / denominator, np.nan), int(valid.sum())


def wilson(values):
    """Boundary-aware per-seed interval for rates, conditional on eligible boards."""
    eligible = values[np.isfinite(values)]
    n = len(eligible)
    if not n:
        return None
    rate = eligible.mean()
    z = 1.959963984540054
    center = (rate + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [max(0., center - half), min(1., center + half)]


def is_board_rate(name):
    suffix = name.split("_", 1)[-1]
    return (name == "nonzero_sham_anywhere" or suffix in {
        "no_offsite_change", "exact", "triggered", "censored", "early",
        "exact_policy", "exact_horizon", "exact_native", "exact_at_trigger",
        "ever_exact", "trigger_before_first_exact", "trigger_at_first_exact",
        "trigger_after_first_exact", "trigger_never_exact",
    })


def interval(samples):
    valid = samples[1:][np.isfinite(samples[1:])]
    return dict(mean=float(samples[0]) if np.isfinite(samples[0]) else None,
                ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                bootstrap_valid=len(valid))


def summarize(root):
    report = {}
    root = Path(root)
    for task, func in (("cone", cone_metrics), ("stop", stop_metrics)):
        group, reference, runs = {}, None, set()
        n = SHAPES[task][0]
        rng = np.random.default_rng(41061)
        draws = np.vstack((np.ones(n), rng.multinomial(n, [1/n] * n, size=BOOTSTRAPS)))
        per_seed, overall = {}, {}
        for path in sorted(root.rglob(f"{task}.jsonl")):
            key, identity, rows = read_boards(path, task)
            checked(key not in runs, f"duplicate run {key}")
            runs.add(key)
            if reference is not None:
                checked(identity == reference, f"unpaired boards at {path}")
            reference = identity
            metrics = [func(rows[i]) for i in range(n)]
            seed, kind = key
            for name in metrics[0]:
                v = np.array([m[name] for m in metrics])
                samples, count = estimate(v, draws)
                group.setdefault(name, {}).setdefault(kind, {})[seed] = samples
                entry = dict(n=count, **interval(samples))
                if is_board_rate(name):
                    entry["wilson95"] = wilson(v)
                per_seed.setdefault(str(seed), {}).setdefault(kind, {})[name] = entry
        checked(len(runs) > 0, f"no {task} inputs")
        seeds = sorted({seed for seed, _ in runs})
        checked(runs == {(s, k) for s in seeds for k in ("tied", "untied")}, "incomplete seed pairs")
        for name, arms in group.items():
            overall[name] = {}
            for kind, by_seed in arms.items():
                checked(set(by_seed) == set(seeds), f"incomplete seeds for {name}")
                overall[name][kind] = interval(np.mean(list(by_seed.values()), axis=0))
            if "tied" in arms and "untied" in arms:
                paired = []
                for s in seeds:
                    diff = arms["tied"][s] - arms["untied"][s]
                    per_seed[str(s)].setdefault("tied_minus_untied", {})[name] = interval(diff)
                    paired.append(diff)
                overall[name]["tied_minus_untied"] = interval(np.mean(paired, axis=0))
        report[task] = dict(per_seed=per_seed, overall=overall)
    checked(report["cone"]["per_seed"].keys() == report["stop"]["per_seed"].keys(),
            "M4 and M6 seed sets differ")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extracted", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(summarize(args.extracted), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    else:
        print(data)
