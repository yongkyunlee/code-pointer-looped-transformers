"""Recompute the two Life endpoints from raw masks, on a directory or results ZIP."""
import argparse
import json
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from design import (DENSE, fit_id, pilot_jobs, matched_jobs, select, ARMS, BATCH, GENERATIONS, PREREG_REV, SEEDS, SIDE, SIZES,
                    bank, digest, packed, schedule, test_boards, unpack)

INPUT_SHA = "8e72ba803ba25a2b2b305186cbb661be3e0bf3c2c5e7038900618ddae9ffd175"


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def truth(boards, generations=GENERATIONS):
    """Count eight neighbors with padded slices, independently of the training oracle."""
    result = {}
    for generation in range(1, 33):
        padded = np.pad(boards, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        count = sum(padded[:, y:y+SIDE, x:x+SIDE] for y in range(3) for x in range(3)
                    if (x, y) != (1, 1))
        boards = ((count == 3) | ((boards == 1) & (count == 2))).astype(np.uint8)
        if generation in generations:
            result[str(generation)] = [packed(b) for b in boards]
    return result


def matches(observed, expected):
    require(len(observed) == len(expected) == 64, "Expected one prediction for every test input")
    require(all(len(s) == 64 and len(bytes.fromhex(s)) == 32 for s in observed), "Malformed mask")
    return sum(a == b for a, b in zip(observed, expected))


def compare_replay(ids, observed, archived, oracle):
    """Report every changed cell in row-major order and score each mask against Life."""
    require(set(observed) == set(archived) == set(oracle) == {"8", "32"}, "Wrong generations")
    report = {}
    for g in oracle:
        count = matches(observed[g], archived[g])
        changes = {}
        for board_id, old, new in zip(ids, archived[g], observed[g], strict=True):
            if old == new:
                continue
            before, after = unpack(old), unpack(new)
            changes[board_id] = [
                {"row": int(y), "col": int(x), "archive": int(before[y, x]), "replay": int(after[y, x])}
                for y, x in np.argwhere(before != after)
            ]
        report[g] = dict(matching_boards=count, changed_cells=sum(map(len, changes.values())),
                         differences_by_board=changes, archive_exact=matches(archived[g], oracle[g]),
                         replay_exact=matches(observed[g], oracle[g]))
    return report


def replay_passes(report):
    return (report["8"]["changed_cells"] == 0 and
            report["32"]["archive_exact"] == report["32"]["replay_exact"])


def score(folder, ids, oracle, dense):
    pred = read(folder / "predictions.json")
    keys = ("4", "8", "32") if dense else ("8", "32")
    require(pred["board_ids"] == ids and set(pred["masks"]) == set(keys), "Incomplete predictions")
    if not dense:
        require(pred["direct_native_equal"] is True, "Native logits disagree")
    return {g: matches(pred["masks"][g], oracle[g]) for g in keys}


def recorded_pilot_counts(raw, source):
    ref = read(source / "reference/boards.json")
    oracle = truth(test_boards(ref), (4, 8, 32))
    return {fit_id(j): score(raw / "pilot" / fit_id(j), ref["ids"], oracle, j[2] == DENSE)
            for j in pilot_jobs()}


def summarize(root):
    raw, source = root / "raw", root / "source"
    run = read(raw / "run.json")
    revision = (source / "REVISION").read_bytes().decode().strip()
    require(run["source_commit"] == revision and len(revision) == 40, "Source revision mismatch")
    for name, checksum in run["source_sha256"].items():
        require(digest((source / name).read_bytes()) == checksum, f"Changed source {name}")
    ref = read(source / "reference/boards.json")
    require(ref["ids"] == [f"random_{n:02d}" for n in range(64)], "Wrong test order")
    require(digest(b"".join(bytes.fromhex(b) for b in ref["inputs"])) == INPUT_SHA, "Wrong test boards")
    oracle = truth(test_boards(ref), (4, 8, 32))
    replay = {}
    for arm in ARMS:
        path = raw / f"gate-{arm}.json"
        if path.is_file():
            replay[arm] = compare_replay(ref["ids"], read(path), ref["predictions"][arm],
                                         {str(g): oracle[str(g)] for g in GENERATIONS})
    status = run["status"]
    gated = run["gate_exit"] == 0
    if gated:
        require(status in ("awaiting_kaggle", "stopped_at_pilot", "complete", "incomplete"), "Wrong state")
        require(len(replay) == 2 and all(replay_passes(r) for r in replay.values()), "Replay failed")
        require(read(raw / "data-checks.json") == read(source / "reference/k4b-checks.json"), "K4b mismatch")
    else:
        require(status == "stopped_at_gate", "Unexpected replay status")
    runtime = run["runtime"]
    summary = dict(status=status, source_commit=revision, preregistration_commit=PREREG_REV,
                   test_inputs=64, packed_test_sha256=INPUT_SHA, gate_replay=replay,
                   sizes=list(SIZES), seeds=list(SEEDS), pilot={}, selection=None, successful_fits=0,
                   curves=None, primary=None, runtime=runtime,
                   k4b_curves=read(source / "reference/k4b-curves.json"))
    if runtime["mode"] == "kaggle":
        require(len(runtime["gpu_names"]) == 2 and all("T4" in v for v in runtime["gpu_names"]), "Expected T4 ×2")
        summary["launcher_allocated_t4_hours"] = runtime["seconds"] * 2 / 3600
    else:
        require(status in ("awaiting_kaggle", "stopped_at_gate"), "Training requires Kaggle")
    if not gated or status == "awaiting_kaggle":
        require(not any((raw / phase).is_dir() for phase in ("pilot", "matched")), "Premature fits")
        return summary

    banks = {seed: bank(seed) for seed in SEEDS}
    for boards in banks.values():
        unique = {packed(b) for b in boards}
        require(len(unique) == SIZES[-1] and unique.isdisjoint(ref["inputs"]), "Train/test overlap")
    stream_cache, shared, init = {}, {}, {}
    max_mem, train_seconds, retries, dense_skips = 0, 0., 0, 0
    chosen = None
    for phase in ("pilot", "matched"):
        jobs = pilot_jobs() if phase == "pilot" else (matched_jobs(*chosen) if chosen else [])
        phase_path = raw / phase
        folders = {p.name for p in phase_path.iterdir()} if phase_path.is_dir() else set()
        require(folders <= {fit_id(j) for j in jobs}, f"Unregistered {phase} fits")
        counts = {}
        for job in jobs:
            seed, size, arm, steps, rate = job
            name = fit_id(job)
            folder = phase_path / name
            if not (folder / "predictions.json").is_file():
                require(status == "incomplete", f"Missing {phase} predictions for {name}")
                continue
            meta = read(folder / "train.json")
            require((meta["seed"], meta["size"], meta["arm"], meta["steps"], meta["peak_lr"]) == job
                    and meta["source_commit"] == revision, f"Fit identity mismatch for {name}")
            key = seed, size, steps
            if key not in stream_cache:
                indices, depths = schedule(*key)
                boards = banks[seed]
                if arm != DENSE:
                    exposures = np.bincount(indices.ravel(), minlength=size)
                    require(np.all(exposures == steps * BATCH // size), "Unequal board exposure")
                    require(np.all(np.sort(depths.reshape(-1, 8), axis=1) == np.arange(1, 9)), "Unequal horizons")
                stream_cache[key] = dict(bank_sha256=digest(boards[:size].tobytes()),
                    index_sha256=digest(indices.tobytes()), board_stream_sha256=digest(boards[indices].tobytes()),
                    depth_sha256=digest(depths.tobytes()), tied_calls=int(depths.sum()))
            stream = stream_cache[key]
            require(all(meta[k] == stream[k] for k in ("bank_sha256", "index_sha256", "board_stream_sha256")),
                    f"Wrong training stream for {name}")
            require(digest((folder / "checkpoint.pt").read_bytes()) == meta["checkpoint_sha256"], name)
            completed = meta["successful_steps"]
            if arm == DENSE:
                import csv
                rows = list(csv.DictReader((folder / "steps.csv").read_bytes().decode().splitlines()))
                logged_skips = [int(r["step"]) for r in rows if int(r["skipped"])]
                require(len(rows) == steps and logged_skips == meta["skipped_steps"] and
                        [int(r["step"]) for r in rows] == list(range(1, steps+1)) and
                        all(r["visits"] == r["heads"] == "4" for r in rows) and
                        np.isclose(float(rows[0]["lr"]), rate) and np.isclose(float(rows[-1]["lr"]), rate/10),
                        "K2b training log mismatch")
                require(completed + len(logged_skips) == steps and len(logged_skips) <= .01*steps and
                        meta["params"] == 154609 and meta["block_calls"] == steps*8, "K2b fit mismatch")
                dense_skips += len(logged_skips)
            else:
                require(completed == steps and meta["log"][-1]["step"] == steps and
                        np.isclose(meta["log"][-1]["lr"], rate/10) and meta["depth_sha256"] == stream["depth_sha256"]
                        and meta["block_calls"] == (steps*8 if arm == "regular_every" else stream["tied_calls"])
                        and meta["params"] == (43905 if arm == "regular_every" else 5625), name)
                require(meta["initial_shared_sha256"] == shared.setdefault(seed, meta["initial_shared_sha256"]) and
                        meta["initial_model_sha256"] == init.setdefault((seed, arm), meta["initial_model_sha256"]),
                        "Different initial weights")
                retries += len(meta["skipped_steps"])
            counts[name] = score(folder, ref["ids"], oracle, arm == DENSE)
            max_mem = max(max_mem, meta["peak_allocated_bytes"])
            train_seconds += meta["train_seconds"]
        summary["successful_fits"] += len(counts)
        if phase == "pilot":
            summary["pilot"] = counts
            decision_path = raw / "selection.json"
            if run["pilot_exits"] == [0, 0]:
                chosen = select(counts)
                require(read(decision_path) == (list(chosen) if chosen else None), "Wrong pilot selection")
                summary["selection"] = list(chosen) if chosen else None
                if not chosen:
                    require(status == "stopped_at_pilot", "Missed pilot stop")
                else:
                    require(status in ("incomplete", "complete"), "Passing pilot requires sweep")
            else:
                require(status == "incomplete" and not decision_path.is_file(), "Decision with partial pilot")
        elif not chosen:
            require(not folders and not run["matched_exits"], "Sweep started without a passing pilot")
        elif status == "complete":
            require(len(counts) == 72 and run["matched_exits"] == [0, 0], "Incomplete matched grid")
            curves = {arm: {} for arm in ARMS}
            for arm in ARMS:
                for size in SIZES:
                    cell = {}
                    for g in GENERATIONS:
                        group = [counts[fit_id((s, size, arm, *chosen))][str(g)] for s in SEEDS]
                        cell[str(g)] = dict(exact_out_of_64_by_seed=group, mean_fraction=sum(group)/256)
                    curves[arm][str(size)] = cell
            crossings = {arm: next((size for size in SIZES if sum(
                curves[arm][str(size)]["8"]["exact_out_of_64_by_seed"]) >= 244), None) for arm in ARMS}
            tied, regular = (crossings[a] for a in ARMS)
            summary.update(curves=curves, primary=dict(minimum_tested_size=crossings,
                           regular_over_tied=regular/tied if regular and tied else None))
    summary.update(peak_allocated_bytes=max_mem or None, summed_train_seconds=train_seconds,
                   retried_overflows=retries, dense_skipped_updates=dense_skips)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        root = ZipPath(z)
        summary = summarize(root)
        output = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
        require(output.encode() == (root / "summary.json").read_bytes(), "Archived summary differs")
    if args.output:
        args.output.write_text(output)
    print(summary["status"], summary["successful_fits"], summary["primary"])


if __name__ == "__main__":
    main()
