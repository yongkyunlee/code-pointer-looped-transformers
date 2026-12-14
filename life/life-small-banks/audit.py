"""Recompute the two Life endpoints from raw masks, on a directory or results ZIP."""
import argparse
import json
import math
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from design import (fit_id, matched_jobs, STEPS, ARMS, BATCH, GENERATIONS, PREREG_REV, SEEDS, SIDE, SIZES,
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


def check_streams(source, raw, ref):
    recorded = read(raw / "data-checks.json")
    reference = read(source / "reference/k4c-anchor.json")
    original = read(source / "reference/k4b-checks.json")
    require(len(recorded) == len(SEEDS) * len(SIZES), "Wrong number of small-bank schedules")
    for seed in SEEDS:
        boards = bank(seed)
        unique = {packed(b) for b in boards}
        require(len(unique) == 16384 and unique.isdisjoint(ref["inputs"]), "Bank collision")
        for size in (2**p for p in range(6, 15)):
            indices, depths = schedule(seed, size, 1024)
            require(original[f"{seed}-{size}"] == dict(bank_sha256=digest(boards[:size].tobytes()),
                    index_sha256=digest(indices.tobytes()), depth_sha256=digest(depths.tobytes()),
                    exposures=1024 * BATCH // size), "Changed legacy schedule")
        for size in SIZES:
            indices, depths = schedule(seed, size)
            exposures = STEPS * BATCH // size
            require(np.array_equal(np.sort(indices.reshape(-1, size), axis=1),
                                   np.broadcast_to(np.arange(size), (exposures, size))), "Invalid permutation")
            require(np.all(np.sort(depths.reshape(-1, 8), axis=1) == np.arange(1, 9)), "Wrong horizons")
            stream = dict(bank_sha256=digest(boards[:size].tobytes()), index_sha256=digest(indices.tobytes()),
                          depth_sha256=digest(depths.tobytes()), board_stream_sha256=digest(boards[indices].tobytes()))
            require(recorded[f"{seed}-{size}"] == dict(**stream, exposures=exposures), "Wrong recorded stream")
            if size == 64:
                require(stream == reference[str(seed)]["stream"], "K4c anchor stream differs")
    return recorded


def summarize(root):
    raw, source = root / "raw", root / "source"
    run = read(raw / "run.json")
    revision = (source / "REVISION").read_bytes().decode().strip()
    require(run["source_commit"] == revision and len(revision) == 40, "Wrong source revision")
    for name, checksum in run["source_sha256"].items():
        require(digest((source / name).read_bytes()) == checksum, f"Changed source {name}")
    ref = read(source / "reference/boards.json")
    ids = ref["ids"]
    require(ids == [f"random_{n:02d}" for n in range(64)], "Wrong test order")
    require(digest(b"".join(bytes.fromhex(b) for b in ref["inputs"])) == INPUT_SHA, "Wrong test inputs")
    oracle = truth(test_boards(ref))
    replay = {}
    for arm in ARMS:
        require(digest((source / f"reference/{arm}.pt").read_bytes()) == ref["checkpoint_sha256"][arm],
                "Wrong replay checkpoint")
        path = raw / f"gate-{arm}.json"
        if path.is_file():
            replay[arm] = compare_replay(ids, read(path), ref["predictions"][arm], oracle)
    status, runtime = run["status"], run["runtime"]
    summary = dict(status=status, preregistration_commit=PREREG_REV, source_commit=revision,
                   test_inputs=64, packed_test_sha256=INPUT_SHA, seeds=list(SEEDS), sizes=list(SIZES),
                   gate_replay=replay, runtime=runtime, successful_fits=0, fits={}, primary=None)
    phase = raw / "matched"
    if runtime["mode"] == "kaggle":
        cards = runtime["gpu_names"]
        require(len(cards) == 2 and all("T4" in card for card in cards), "Expected two T4s")
        summary["launcher_allocated_t4_hours"] = 2 * runtime["seconds"] / 3600
    else:
        require(runtime["mode"] == "local" and status in ("awaiting_kaggle", "stopped_at_gate"), "Wrong host")
    if run["gate_exit"] != 0:
        require(status == "stopped_at_gate" and not phase.is_dir(), "Failed replay precedes training")
        return summary
    require(set(replay) == set(ARMS) and all(map(replay_passes, replay.values())), "Replay gate failed")
    streams = check_streams(source, raw, ref)
    summary["exposures_per_board"] = {str(size): streams[f"{SEEDS[0]}-{size}"]["exposures"] for size in SIZES}
    if status == "awaiting_kaggle":
        require(runtime["mode"] == "local" and not phase.is_dir(), "Local training")
        return summary
    require(status in ("complete", "incomplete"), "Wrong training status")
    jobs = matched_jobs()
    folders = {p.name for p in phase.iterdir()} if phase.is_dir() else set()
    require(folders <= {fit_id(job) for job in jobs}, "Unregistered fit")
    initial, shared = {}, {}
    anchor = read(source / "reference/k4c-anchor.json")
    retries, peak = 0, 0
    for job in jobs:
        seed, size, arm, steps, rate = job
        name = fit_id(job)
        folder = phase / name
        if not (folder / "predictions.json").is_file():
            require(status == "incomplete", f"Missing predictions for {name}")
            continue
        log = read(folder / "train.json")
        require(tuple(log[k] for k in ("seed", "size", "arm", "steps", "peak_lr")) == job
                and log["source_commit"] == revision, f"Wrong fit identity for {name}")
        stream = streams[f"{seed}-{size}"]
        require(all(log[k] == v for k, v in stream.items() if k != "exposures"), f"Wrong stream for {name}")
        require(log["successful_steps"] == steps and log["params"] == (43905 if arm == "regular_every" else 5625)
                and log["block_calls"] == (8 * steps if arm == "regular_every" else 36 * (steps // 8)), name)
        require([r["step"] for r in log["log"]] == [*range(100, steps, 100), steps], "Incomplete training log")
        for row in log["log"]:
            lr = rate / 10 + (rate - rate / 10) * (1 + math.cos(math.pi * (row["step"] - 1) / (steps - 1))) / 2
            require(math.isclose(lr, row["lr"]) and math.isfinite(row["loss"]), f"Wrong schedule or loss for {name}")
        require(all(1 <= s <= steps for s in log["skipped_steps"]), "Invalid retry index")
        require(digest((folder / "checkpoint.pt").read_bytes()) == log["checkpoint_sha256"], "Changed checkpoint")
        require(log["initial_shared_sha256"] == shared.setdefault(seed, log["initial_shared_sha256"])
                and log["initial_model_sha256"] == initial.setdefault((seed, arm), log["initial_model_sha256"]),
                "Inconsistent initialization")
        retries += len(log["skipped_steps"])
        peak = max(peak, log["peak_allocated_bytes"])
        pred = read(folder / "predictions.json")
        require(pred["board_ids"] == ids and set(pred["masks"]) == set(oracle)
                and pred["direct_native_equal"] is True, "Incomplete predictions")
        summary["fits"][name] = {g: matches(pred["masks"][g], oracle[g]) for g in oracle}
    summary.update(successful_fits=len(summary["fits"]), retried_overflows=retries, peak_allocated_bytes=peak)
    if status == "complete":
        require(len(summary["fits"]) == 40 and run["matched_exits"] == [0, 0], "Incomplete grid")
        curves, crossings = {}, {}
        for arm in ARMS:
            curves[arm] = {}
            for size in SIZES:
                group = [summary["fits"][fit_id(j)] for j in jobs if j[1:3] == (size, arm)]
                curves[arm][str(size)] = {g: sum(row[g] for row in group) for g in oracle}
            crossings[arm] = next((s for s in SIZES if curves[arm][str(s)]["8"] >= 244), None)
        tied, regular = (crossings[a] for a in ARMS)
        summary.update(totals_out_of_256=curves, primary=dict(minimum_tested_size=crossings,
                       regular_over_tied=regular / tied if regular and tied else None))
        summary["k4c_anchor_out_of_64"] = {arm: {str(g): [anchor[str(s)][arm][str(g)] for s in SEEDS]
                                                 for g in GENERATIONS} for arm in ARMS}
        summary["matching_k4c_initializations"] = sum(initial[s, a] == anchor[str(s)][a]["initial_model_sha256"]
                                                       for s in SEEDS for a in ARMS)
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
