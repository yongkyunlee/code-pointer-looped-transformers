"""Audit raw probes.npz files in the extracted results tree without PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np


def _balanced(pred, labels, mask):
    """One balanced accuracy per board, averaging over positive and negative cells."""
    pos, neg = labels & mask, ~labels & mask
    if np.any(pos.sum(-1) == 0) or np.any(neg.sum(-1) == 0):
        raise ValueError("M2 board lacks a class")
    return .5 * ((pred & pos).sum(-1) / pos.sum(-1) + (~pred & neg).sum(-1) / neg.sum(-1))


def _class_rates(scores, mask):
    n = mask.sum(axis=(-2, -1))
    return np.divide(((scores >= .5) & mask).sum(axis=(-2, -1)), n,
                     out=np.full(scores.shape[:-2], np.nan), where=n > 0)


def _vectors(a):
    grid = a["grid"]
    count, height, width = grid.shape
    cells = height * width
    assert (height, width, count) == (17, 17, 64)
    assert np.all((grid == 2).sum((1, 2)) == 1)
    dist = a["distance"].reshape(count, cells)
    floors = (grid == 1).reshape(count, cells)
    y0, x0 = np.where(grid == 2)[1:]
    yy, xx = np.indices((height, width))
    md = abs(yy - y0[:, None, None]) + abs(xx - x0[:, None, None])
    interior = (yy > 0) & (xx > 0) & (yy < height - 1) & (xx < width - 1)
    predictions = np.unpackbits(a["m2"], axis=-1, count=cells).astype(bool)
    expected = (2, 2, 2, 8, 8, count, cells)
    if predictions.shape != expected:
        raise ValueError(f"Unexpected M2 shape: {predictions.shape}")
    measures, details = {}, {}
    for t, target in enumerate(("frontier", "fixed4")):
        geom = []
        for j in range(8):
            radius = j + 1 if t == 0 else 4
            label = (dist >= 0) & (dist <= radius)
            geom.append(_balanced(md.reshape(count, cells) <= radius, label, floors))
        measures[f"{target}.manhattan"] = np.mean(geom, axis=0)
        for net_id, net in enumerate(("trained", "random")):
            for r, reader in enumerate(("matched", "shuffled")):
                matrix = np.empty((8, 8, count))
                for j in range(8):
                    radius = j + 1 if t == 0 else 4
                    label = (dist >= 0) & (dist <= radius)
                    matrix[:, j] = _balanced(predictions[net_id, t, r, :, j], label, floors)
                prefix = f"{target}.{net}.{reader}"
                details[prefix] = matrix.mean(-1).tolist()
                eye = np.eye(8, dtype=bool)
                diag = matrix[eye].mean(0)
                other = matrix[~eye].mean(0)
                measures[prefix + ".diag"] = diag
                measures[prefix + ".offdiag"] = other
                measures[prefix + ".refit_minus_transfer"] = diag - other
                measures[prefix + ".2to8"] = matrix[1, 7]
                measures[prefix + ".8to8"] = matrix[7, 7]
        for cond in ("offdiag", "diag"):
            original = measures[f"{target}.trained.matched.{cond}"]
            for baseline in ("random.matched", "trained.shuffled"):
                measures[f"{target}.{cond}.gain_over_{baseline}"] = original - measures[f"{target}.{baseline}.{cond}"]
    near = md == 1
    masks = (near & (grid == 1), near & (grid == 0) & interior, (~near) & (grid == 1))
    steps = a["m3"]
    physical = steps.shape[2]
    if steps.shape != (2, 2, physical, 2, count, height, width) or not np.isfinite(steps).all():
        raise ValueError("Unexpected M3 dimensions or nonfinite response")
    if not np.array_equal(steps[:, 0, 0], steps[:, 1, 0]):
        raise ValueError("Frozen and native readers should agree on block one")
    details["m3_physical_blocks"] = physical
    details["m3_boards_with_interior_wall_neighbor"] = int(masks[1].any((1, 2)).sum())
    for n, net in enumerate(("trained", "random")):
        for r, reader in enumerate(("first", "refit")):
            prefix = f"m3.{net}.{reader}"
            # dimensions are physical block, marked/sham, board
            op, wall, far = [_class_rates(steps[n, r], mask) for mask in masks]
            o, w, f = [k[:, 0] - k[:, 1] for k in (op, wall, far)]
            # Require stronger marker response on open neighbors than on each
            # negative group. A positive value must pass the harder comparison.
            spec = np.minimum(o - w, o - f)
            for name, arr in (("open_on", op[:, 0]), ("wall_on", wall[:, 0]),
                              ("far_on", far[:, 0]), ("open_gain", o),
                              ("wall_gain", w), ("far_gain", f), ("specificity", spec)):
                measures[prefix + "." + name] = arr.mean(0)
                if name == "specificity":
                    for i, row in enumerate(arr, 1):
                        measures[f"{prefix}.{name}.block{i}"] = row
            measures[prefix + ".weakest_block"] = spec.min(0)
        measures[f"m3.{net}.refit_minus_first"] = (
            measures[f"m3.{net}.refit.specificity"] - measures[f"m3.{net}.first.specificity"])
    for r in ("first", "refit"):
        measures[f"m3.{r}.gain_over_random"] = (
            measures[f"m3.trained.{r}.specificity"] - measures[f"m3.random.{r}.specificity"])
    return measures, details


def _interval(x, weights):
    valid = np.isfinite(x)
    if not valid.any():
        raise ValueError("A metric has no eligible boards")
    x = x[valid]
    draw = weights[:, valid]
    den = draw.sum(1)
    means = np.sum(draw * x, axis=1)[den > 0] / den[den > 0]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(x.mean()), low=float(lo), high=float(hi), boards=int(len(x)))


def summarize(root):
    paths = sorted(Path(root).rglob("probes.npz"))
    if not paths:
        raise ValueError("No probes.npz under results root")
    stats, matrices = {}, {}
    fixture = None
    for p in paths:
        with np.load(p, allow_pickle=False) as a:
            seed, kind = int(a["seed"]), str(a["kind"])
            if (seed, kind) in stats:
                raise ValueError(f"Duplicate probe rows for {seed}, {kind}")
            if fixture is None:
                fixture = (a["grid"], a["distance"])
            if not all(np.array_equal(x, a[k]) for x, k in zip(fixture, ("grid", "distance"))):
                raise ValueError("Probe fixtures differ across jobs")
            v, details = _vectors(a)
            stats[seed, kind] = v
            matrices[f"{seed}-{kind}"] = details
    count = len(fixture[0])
    rng = np.random.default_rng(20261121)
    weights = rng.multinomial(count, np.full(count, 1/count), size=2000)
    seeds = sorted({seed for seed, _ in stats})
    summarized = {f"{seed}-{kind}": {k: _interval(x, weights) for k, x in v.items()}
                  for (seed, kind), v in stats.items()}
    # Tied-minus-regular comparisons for like estimands only. Physical block
    # indices are not commensurate, so the per-block rows stay architecture-specific.
    common = set.intersection(*(set(v) for v in stats.values()))
    common = sorted(k for k in common if ".block" not in k)
    diffs = {}
    for seed in seeds:
        t, u = stats[seed, "tied"], stats[seed, "untied"]
        diffs[seed] = {k: t[k] - u[k] for k in common}
        summarized[f"{seed}-paired"] = {k: _interval(x, weights) for k, x in diffs[seed].items()}
    for label in ("tied", "untied", "paired"):
        values = [diffs[s] if label == "paired" else stats[s, label] for s in seeds]
        keys = sorted(set.intersection(*(set(v) for v in values)))
        summarized["mean-" + label] = {
            k: _interval(np.mean([v[k] for v in values], axis=0), weights) for k in keys}
    return dict(m2_matrices_and_m3_counts=matrices, board_bootstrap=summarized)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="Directory containing extracted per-job outputs")
    args = ap.parse_args()
    print(json.dumps(summarize(args.results), allow_nan=False))
