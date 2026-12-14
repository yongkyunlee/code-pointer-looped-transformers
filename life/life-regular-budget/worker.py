"""Replay the Life-fair scoring gate or train one half of the paired sweep."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from design import (DENSE, fit_id, matched_jobs, pilot_jobs, ARMS, BATCH, GENERATIONS, SEEDS, SIDE, SIZES, SOURCE, STEPS,
                    TRAIN_REV, bank, digest, dump, packed, schedule, test_boards)
from audit import compare_replay, replay_passes, truth
from train import LifeTransformer, fit


@torch.inference_mode()
def predict(model, boards):
    """Adapted from life-fair/evaluate.py at 9ce28521b5b3538ac860432cc7d5d8a9750a54fd."""
    masks = {str(g): [] for g in GENERATIONS}
    for start in range(0, len(boards), 8):
        inputs = torch.from_numpy(boards[start:start + 8]).float()
        state = model.start(inputs, 8)
        for generation in range(1, 33):
            block = min(generation, 8) if model.regular else generation
            state = model.advance(state, block)
            if generation not in GENERATIONS:
                continue
            logits = model.read(state)
            if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid FP32 evaluation logits")
            if generation == 8 and not torch.equal(logits, model(inputs, 8)):
                raise ValueError("Stepped and direct native logits differ")
            masks[str(generation)].extend(packed(b) for b in (logits >= 0).numpy())
    return masks


def gate(raw, reference):
    boards = test_boards(reference)
    regenerated = (np.random.default_rng(481518).random((64, SIDE, SIDE)) < .30).astype(np.uint8)
    test = set(reference["inputs"])
    if len(test) != 64 or not np.array_equal(boards, regenerated):
        raise ValueError("The Life-fair random inputs differ")
    checks = {}
    for seed in SEEDS:
        training = bank(seed)
        unique = {packed(b) for b in training}
        if len(unique) != SIZES[-1] or not unique.isdisjoint(test):
            raise ValueError(f"Duplicate or test board in training bank {seed}")
        for size in SIZES:
            indices, depths = schedule(seed, size)
            exposures = STEPS * BATCH // size
            if indices.shape != (STEPS, BATCH) or not np.array_equal(
                    np.bincount(indices.ravel()), np.full(size, exposures)):
                raise ValueError(f"Wrong board exposures for {seed}/{size}")
            if not np.all(np.sort(depths.reshape(-1, 8), axis=1) == np.arange(1, 9)):
                raise ValueError(f"Wrong horizon stream for {seed}/{size}")
            checks[f"{seed}-{size}"] = dict(bank_sha256=digest(training[:size].tobytes()),
                                            index_sha256=digest(indices.tobytes()),
                                            depth_sha256=digest(depths.tobytes()), exposures=exposures)
    if checks != json.loads((SOURCE / "reference/k4b-checks.json").read_text()):
        raise ValueError("K4b training data or schedule differs")
    dump(raw / "data-checks.json", checks)
    oracle = truth(boards)
    failed = []
    for arm in ARMS:
        ckpt = SOURCE / f"reference/{arm}.pt"
        if digest(ckpt.read_bytes()) != reference["checkpoint_sha256"][arm]:
            raise ValueError(f"Wrong gate checkpoint for {arm}")
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        if (payload["seed"], payload["arm"], payload["source_commit"]) != (17, arm, TRAIN_REV):
            raise ValueError(f"Wrong gate identity for {arm}")
        model = LifeTransformer(arm)
        model.load_state_dict(payload["weights"], strict=True)
        masks = predict(model.eval(), boards)
        dump(raw / f"gate-{arm}.json", masks)
        report = compare_replay(reference["ids"], masks, reference["predictions"][arm], oracle)
        for g, row in report.items():
            print(f"{arm} generation {g}: {row['changed_cells']} cells differ, "
                  f"archive {row['archive_exact']}/64 exact, replay {row['replay_exact']}/64 exact.",
                  flush=True)
        if not replay_passes(report):
            failed.append(arm)
    if failed:
        raise ValueError(f"Amended replay gate failed for {', '.join(failed)}")
    print("Both checkpoints passed the amended replay gate.", flush=True)


def run_jobs(raw, phase, card, reference):
    from dense import fit_dense
    boards = test_boards(reference)
    revision = (SOURCE / "REVISION").read_text().strip()
    if phase == "pilot":
        jobs = pilot_jobs()
        # Longest fits first, then assign the next job to the least loaded card.
        lanes = [[], []]
        loads = [0, 0]
        for job in sorted(jobs, key=lambda j: -j[3]):
            lane = min(range(2), key=loads.__getitem__)
            lanes[lane].append(job)
            loads[lane] += job[3]
        assigned = lanes[card]
    else:
        steps, rate = json.loads((raw / "selection.json").read_text())
        assigned = [job for job in matched_jobs(steps, rate)
                    if (SEEDS.index(job[0]) + SIZES.index(job[1]) + ARMS.index(job[2])) % 2 == card]
    for job in assigned:
        seed, size, arm, steps, rate = job
        folder = raw / phase / fit_id(job)
        folder.mkdir(parents=True, exist_ok=False)
        print("Starting", folder.name, "on card", card, flush=True)
        training = bank(seed)
        if arm == DENSE:
            masks = fit_dense(job, training, boards, folder, revision)
            dump(folder / "predictions.json", dict(board_ids=reference["ids"], masks=masks))
        else:
            model = fit(seed, size, arm, training, folder, revision, steps, rate)
            started = time.monotonic()
            masks = predict(model, boards)
            dump(folder / "predictions.json", dict(board_ids=reference["ids"], masks=masks,
                 direct_native_equal=True, evaluation_seconds=time.monotonic() - started))
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("mode", choices=("gate", "pilot", "matched"))
    parser.add_argument("--card", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    reference = json.loads((SOURCE / "reference/boards.json").read_text())
    if args.mode == "gate":
        torch.use_deterministic_algorithms(True)
        gate(args.raw, reference)
    else:
        if args.card is None or torch.cuda.device_count() != 1:
            raise RuntimeError("Assign one visible T4 to each sweep worker")
        run_jobs(args.raw, args.mode, args.card, reference)
