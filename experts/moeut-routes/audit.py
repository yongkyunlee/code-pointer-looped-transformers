"""Recompute gate, itinerary, freeze and perturbation statistics from archived rows."""

import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from spec import BLOCKS, MODELS, MODES, SCALES, SEED, TOL, WINDOW, digest, write_json


def read(path):
    return json.loads(path.read_text())


def suffix_settle(matches):
    if not matches[-1].all():
        raise ValueError("Every trajectory must settle at the final visit")
    return 1 + np.logical_and.accumulate(matches[::-1], axis=0)[::-1].argmax(axis=0)


def jaccard(ids, final):
    shared = (ids[..., :, None] == final[..., None, :]).any(-1).sum(-1)
    return shared / (2 * ids.shape[-1] - shared)


def gate_summary(path):
    width, repeats, ppl, _ = MODELS[path.name]
    expected = [[p, r] for r in range(repeats) for p in range(width)]
    parities = read(path / "parity.json") if (path / "parity.json").exists() else []
    val = read(path / "validation.json") if (path / "validation.json").exists() else []
    prompts = read_lines(path.parent / "data" / "prompts.jsonl") if parities else []
    matched = 0
    for idx, row in enumerate(parities):
        file = path / f"reference-{idx * 4:03d}.npz"
        if not file.is_file():
            continue
        with np.load(file) as archive:
            scores = archive["logits"]
            same = (
                hashlib.sha256(scores.tobytes()).hexdigest()
                == row["native_sha256"]
                == row["hooked_sha256"]
            )
            ok = (
                same
                and row["start"] == idx * 4
                and scores.shape == (4, 40, 8000)
                and list(scores.shape) == row["shape"]
                and np.isfinite(scores).all()
                and np.array_equal(
                    archive["ids"], [r["ids"][:40] for r in prompts[idx * 4 : idx * 4 + 4]]
                )
                and row["visits"] == expected
                and row["sites"] == [["mlp", "o", "v"]] * len(expected)
                and row["calls"] > 0
            )
            if ok:
                matched += len(scores)
    nll = float(np.sum(val) / (WINDOW * len(val))) if val else None
    return dict(
        published_ppl=ppl,
        contexts=len(val),
        nll=nll,
        matched_prompts=matched,
        expected_visits=len(expected),
        tolerance_nats=TOL,
        passed=matched == 100 and len(val) == BLOCKS and abs(nll - math.log(ppl)) <= TOL,
    )


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def r1(path, condition, lens_names):
    from scipy.sparse import csr_matrix
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression

    width, repeats = MODELS[path.name][:2]
    routes, docs = [], []
    tops = {name: [] for name in lens_names}
    grid = []
    for i in range(0, 100, 4):
        with np.load(path / f"{condition}-{i:03d}.npz") as a:
            lengths = a["lengths"]
            positions = np.arange(40)[None, :] < lengths[:, None]
            visits = a["visits"]
            assert np.array_equal(visits, [(p, r) for r in range(repeats) for p in range(width)])
            ids = a["mlp_ids"][::width]
            routes.append(ids[:, positions])
            docs.extend(np.repeat(np.arange(i, i + 4), lengths))
            for name in lens_names:
                tops[name].append(a[name][:, positions])
            if i == 0:
                grid = [ids[:, b, 7].tolist() for b in (0, 1)]
    sets = np.concatenate(routes, axis=1)
    overlap = jaccard(sets, sets[-1])
    route_settle = suffix_settle(overlap >= 0.8)
    rng = np.random.default_rng(SEED)
    chance = np.zeros(repeats)
    for _ in range(100):
        final = rng.permutation(sets[-1])
        for r in range(repeats - 1):
            chance[r] += jaccard(rng.permutation(sets[r]), final).mean()
        chance[-1] += 1  # Final set compared with itself in each randomized trajectory.
    vocab = int(sets.max()) + 1
    nvisits, ntokens, k = sets.shape
    flat = sets.reshape(nvisits * ntokens, k)
    features = csr_matrix(
        (np.ones(flat.size), flat.ravel(), np.arange(0, flat.size + 1, k)),
        shape=(nvisits * ntokens, vocab),
    )
    train = np.tile(np.asarray(docs) < 50, nvisits)
    labels = np.repeat(np.arange(nvisits), ntokens)
    clf = LogisticRegression(max_iter=500, random_state=SEED, solver="lbfgs")
    clf.fit(features[train], labels[train])
    result = dict(
        tokens=len(docs),
        observed_jaccard=overlap.mean(1).tolist(),
        chance_jaccard=(chance / 100).tolist(),
        classifier_chance=1 / repeats,
        classifier_accuracy=clf.score(features[~train], labels[~train]),
        expert_grid=grid,
        lenses={},
    )
    for name in lens_names:
        top = np.concatenate(tops[name], axis=1)
        pred = suffix_settle(top == top[-1])
        rho = (
            None
            if np.ptp(pred) == 0 or np.ptp(route_settle) == 0
            else float(spearmanr(route_settle, pred).statistic)
        )
        lag = float(np.median(pred - route_settle))
        hist = np.zeros((repeats, repeats), dtype=int)
        np.add.at(hist, (route_settle - 1, pred - 1), 1)
        outcome = "inconclusive"
        if (route_settle == 1).all() or (rho is not None and abs(rho) <= 0.1):
            outcome = "refutes"
        elif rho is not None and rho > 0.4 and lag > 0:
            outcome = "supports"
        result["lenses"][name] = dict(
            spearman=rho, median_lag=lag, counts=hist.tolist(), outcome=outcome
        )
    return result


def scores(rows, task):
    if len(rows) != 64:
        raise ValueError("Missing task rows")
    success, total, nll, hits, invalid, invalid_items = 0, 0, 0.0, 0, 0, 0
    for row in rows:
        target = row["ids"][row["start"] :]
        assert len(row["nll"]) == len(row["top"]) == len(target) > 0
        success += row["top"] == target
        hits += sum(a == b for a, b in zip(row["top"], target))
        assert all((loss is None) == (top is None) for loss, top in zip(row["nll"], row["top"]))
        invalid += row["nll"].count(None)
        invalid_items += None in row["nll"]
        nll += sum(loss for loss in row["nll"] if loss is not None)
        total += len(target)
    if invalid:
        return dict(accuracy=None, nll=None, tokens=total, nonfinite_targets=invalid,
                    items_with_nonfinite_targets=invalid_items)
    return dict(
        accuracy=hits / total if task == "text" else success / 64, nll=nll / total, tokens=total
    )


def r2(path):
    clean = {t: scores(rows, t) for t, rows in read(path / "eligibility.json").items()}
    eligible = [t for t, x in clean.items() if x["accuracy"] >= 0.6]
    result = dict(
        clean=clean, eligible=eligible, status="stopped_eligibility", arms={}, contrasts={}
    )
    if len(eligible) < 2:
        if (path / "freeze.jsonl").exists():
            raise ValueError("Intervention ran below the eligibility gate")
        return result
    repeats = MODELS[path.name][1]
    groups = {}
    for r in read_lines(path / "freeze.jsonl"):
        if r["mode"] == "noop" and (r["logit_sha256"] != r["native_sha256"] or r["touched"] <= 0):
            if any(row["mode"] != "noop" for row in read_lines(path / "freeze.jsonl")):
                raise ValueError("Active intervention ran despite failed no-op")
            result.update(
                status="stopped_noop",
                failure=dict(task=r["task"], repeat=r["repeat"], start=r["start"]),
            )
            return result
        key = r["mode"], r["task"], r["repeat"]
        rows = groups.setdefault(key, [])
        if r["start"] != len(rows):
            raise ValueError("Missing or duplicate item batch")
        rows.extend(r["rows"])
    for mode in MODES:
        result["arms"][mode] = {}
        for task in eligible:
            rows = [scores(groups[mode, task, v], task) for v in range(repeats)]
            for r in rows:
                r["delta_nll"] = None if r["nll"] is None else r["nll"] - clean[task]["nll"]
            result["arms"][mode][task] = rows
    for task in ("two-hop", "carry"):
        if task in eligible and "copy" in eligible:
            arm = result["arms"]["set"]
            result["contrasts"][task] = arm[task][0]["delta_nll"] - arm["copy"][0]["delta_nll"]
    result["status"] = "complete"
    return result


def r4(path):
    depth = np.prod(MODELS[path.name][:2]).item()
    curve = dict(
        model="MoEUT-C4-" + path.name,
        relative_depth=((np.arange(depth) + 1) / depth).tolist(),
        route_change_share={},
        answer_change_share={},
    )
    details = {}
    for scale in SCALES:
        counts = {s: np.zeros(depth) for s in ("mlp", "v", "o")}
        n = 0
        answers = 0
        for i in range(0, 100, 4):
            with np.load(path / f"nudge-{scale}-{i:03d}.npz") as a:
                assert len(a["answer"]) == len(a["clean_answer"]) == 4
                answers += int(np.sum(a["answer"] != a["clean_answer"]))
                for s in counts:
                    flags = a[s + "_change"]
                    assert flags.shape[:3] == (depth, 4, 40)
                    assert not (flags[0].any() or flags[:, :, :7].any())
                    assert np.isfinite(a[s + "_margin"]).all()
                    per_token = flags if s == "mlp" else flags.any(-1)
                    counts[s] += per_token.sum((1, 2))
                n += 160
        details[scale] = {s: (v / n).tolist() for s, v in counts.items()}
        curve["route_change_share"][scale] = details[scale]["mlp"]
        curve["answer_change_share"][scale] = answers / 100
    return curve, details


def audit(root, out):
    run = read(root / "run.json")
    result = dict(
        status=run["status"],
        notebook_seconds=run["seconds"],
        cards=run["cards"],
        allocated_device_hours=len(run["cards"]) * run["seconds"] / 3600,
        models={},
    )
    if run["status"] == "awaiting_kaggle":
        result["preflight"] = read(root / "preflight.json")
        result["gpu_gate"] = "unrun"
    if (root / "data/prompts.jsonl").is_file():
        result["data_sha256"] = {p.name: digest(p) for p in sorted((root / "data").iterdir())}
    for name in MODELS:
        path = root / name
        if not path.is_dir():
            continue
        g = gate_summary(path)
        row = result["models"][name] = {"gate": g}
        if not (path / "routes-ok.json").exists():
            continue
        if not g["passed"] or any(not gate_summary(root / m)["passed"] for m in MODELS):
            raise ValueError("Main experiment ran without passing every gate")
        fit = read(path / "lens.json")
        names = ["identity"]
        if fit["status"] == "fitted":
            names.append("tuned")
            fit["mean_identity_kl"] = float(np.mean([c["identity"] for c in fit["checks"]]))
            fit["mean_tuned_kl"] = float(np.mean([c["tuned"] for c in fit["checks"]]))
        row["primary_lens"] = (
            "tuned"
            if "tuned" in names and fit["mean_tuned_kl"] < fit["mean_identity_kl"]
            else "identity"
        )
        row["lens_fit"] = fit
        row["r1"] = {c: r1(path, c, names) for c in ("clean", "shuffle")}
        freeze_done = any((path / name).exists() for name in ("main-ok.json", "freeze-ok.json"))
        row["r2"] = r2(path) if freeze_done else {"status": "incomplete"}
        curve, details = r4(path)
        with np.load(path / "nudge-0.01-000.npz") as sample:
            row["nudge_grid"] = sample["mlp_change"][:, 0, :].T.astype(int).tolist()
        row["r4"] = {
            "curve": curve,
            "per_site": details,
            "final_minus_second": details["0.01"]["mlp"][-1] - details["0.01"]["mlp"][1],
        }
        (out / name).mkdir(parents=True, exist_ok=True)
        write_json(out / name / "route_change_curve.json", curve)
        if name == "1040M":
            write_json(out / "route_change_curve.json", curve)
    if run["status"] == "complete" and (
        len(result["models"]) != 3
        or not all("r4" in result["models"][m] for m in ("244M", "1040M"))
    ):
        raise ValueError("Incomplete run labeled complete")
    write_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.archive) as z:
        root = Path(tmp)
        run = json.loads(z.read("raw/run.json"))
        for name, expected in run.get("source_sha256", {}).items():
            if hashlib.sha256(z.read("source/" + name)).hexdigest() != expected:
                raise ValueError(f"Archived source mismatch: {name}")
        if "previous_sha256" in run:
            prior = json.loads(z.read("raw/first-version/run.json"))
            for name, expected in prior["source_sha256"].items():
                if hashlib.sha256(z.read("first-version/source/" + name)).hexdigest() != expected:
                    raise ValueError(f"Prior source mismatch: {name}")
        for info in z.infolist():
            if info.filename.startswith("raw/"):
                z.extract(info, root)
        if (root / "raw/data/prompts.jsonl").is_file():
            for name, expected in json.loads(z.read("source/data-sha256.json")).items():
                if digest(root / "raw/data" / name) != expected:
                    raise ValueError(f"Archived corpus mismatch: {name}")
        audit(root / "raw", args.out)
