"""Evaluate the archived Life checkpoints in the private Kaggle CPU notebook."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "life-loop-results.zip"
OUTPUT = Path("/kaggle/working/life-fair-results.zip")
ARCHIVE_COMMIT = "1f9c7d507246bf8fec5a239eb03bc19e3700b270"
TRAINING_COMMIT = "24a3843f379f525211beb8c75cfe9a063277cae2"
ARCHIVE_SHA256 = "6dd480ee3346dfdef040678db0e570639b837e12de01ad9a3e97b7e587ff3d50"
TRAINING_SOURCE_SHA256 = {
    "train.py": "d7b09b65b0083b96e1b130b2ca622ad8b669fbb3696d97b98201c24feaaec2a0",
    "measure.py": "cca0eeb5e8fbac4ff2330d45c33a8ca7ef2dd006173b5840b3966c74d6ab83d5",
}
SEEDS = (17, 29, 43, 71)
ARMS = ("tied_every", "tied_gate", "regular_every")
RANDOM_BOARD_SEED = 481518
LAST_GENERATION = 32
NATIVE_DEPTH = 8
BATCH_SIZE = 8
PAIR_FIELDS = ("board_stream_sha256", "drawn_depth_sha256", "used_depth_sha256",
               "initial_shared_sha256")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_archive(archive):
    manifest = json.loads(archive.read("manifest.json"))
    if manifest["source_commit"] != TRAINING_COMMIT:
        raise ValueError("Original run has a different training revision")
    members = manifest["sha256"]
    if sorted(archive.namelist()) != sorted([*members, "manifest.json"]):
        raise ValueError("Archive membership differs from the manifest")
    for name, expected in members.items():
        if digest(archive.read(name)) != expected:
            raise ValueError(f"Invalid original archive member {name}")
    for name, expected in TRAINING_SOURCE_SHA256.items():
        if digest((HERE / name).read_bytes()) != expected or members[f"source/{name}"] != expected:
            raise ValueError(f"Wrong training source {name}")
    return members


def load_checkpoint(archive, members, model_type, arm, seed):
    folder = f"jobs/{seed}-{arm}/"
    metadata = json.loads(archive.read(folder + "train.json"))
    path = folder + "checkpoint.pt"
    data = archive.read(path)
    actual = digest(data)
    if actual != metadata["checkpoint_sha256"] or actual != members[path]:
        raise ValueError(f"Checkpoint digest mismatch for {path}")
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    for key, expected in {"seed": seed, "arm": arm, "source_commit": TRAINING_COMMIT}.items():
        if metadata[key] != expected or payload[key] != expected:
            raise ValueError(f"Invalid checkpoint {key} for {path}")
    model = model_type(arm)
    model.load_state_dict(payload["weights"], strict=True)
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError(f"Non-FP32 weights in {path}")
    if sum(p.numel() for p in model.parameters()) != metadata["params"]:
        raise ValueError(f"Parameter count mismatch in {path}")
    record = {key: metadata[key] for key in
              ("seed", "arm", "checkpoint_sha256", "params", *PAIR_FIELDS)}
    return model.eval(), record


def pack_hex(board):
    return np.packbits(board.reshape(-1), bitorder="big").tobytes().hex()


@torch.inference_mode()
def evaluate_model(model, seed, arm, boards, ids, writer):
    """Use the native stack to eight, then repeat block eight for the regular model."""
    direct_max_abs = 0.0
    for start in range(0, len(boards), BATCH_SIZE):
        inputs = torch.from_numpy(boards[start:start + BATCH_SIZE]).float()
        state = model.start(inputs, NATIVE_DEPTH)
        for generation in range(1, LAST_GENERATION + 1):
            block = min(generation, NATIVE_DEPTH) if model.regular else generation
            state = model.advance(state, block)
            logits = model.read(state)
            if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise FloatingPointError(f"Invalid logits at {seed}/{arm}/{start}/{generation}")
            if generation == NATIVE_DEPTH:
                direct = model(inputs, NATIVE_DEPTH)
                if not torch.equal(logits, direct):
                    error = (logits - direct).abs().max().item()
                    raise ValueError(f"Stepped and direct generation 8 differ by {error}")
                direct_max_abs = max(direct_max_abs, (logits - direct).abs().max().item())
            for offset, board in enumerate((logits >= 0).numpy()):
                writer.writerow((seed, arm, ids[start + offset], generation, pack_hex(board)))
    return direct_max_abs


def run(revision):
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/temp").is_dir():
        raise RuntimeError("Run inference in the private Kaggle notebook")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Supply the full follow-up source commit")
    if digest(ARCHIVE.read_bytes()) != ARCHIVE_SHA256:
        raise ValueError("The archived training run differs from the pinned Git blob")
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    start_utc = datetime.now(timezone.utc).isoformat()

    with ZipFile(ARCHIVE) as original, tempfile.TemporaryDirectory(dir="/kaggle/temp") as temp:
        members = verify_archive(original)
        # Execute the archived definitions only after verifying their source.
        import measure
        import train

        boards = np.concatenate([measure.patterns()[:2], measure.soup(RANDOM_BOARD_SEED)])
        ids = ["glider", "blinker", *[f"random_{idx:02d}" for idx in range(64)]]
        if boards.shape != (len(ids), 16, 16):
            raise ValueError("Unexpected board dimensions")
        path = Path(temp)
        with (path / "boards.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("board_id", "input_hex"))
            writer.writerows((name, pack_hex(board)) for name, board in zip(ids, boards))
        jobs = {}
        with (path / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("seed", "arm", "board_id", "generation", "prediction_hex"))
            for seed in SEEDS:
                reference = None
                for arm in ARMS:
                    model, job = load_checkpoint(original, members, train.LifeTransformer, arm, seed)
                    paired = tuple(job[key] for key in PAIR_FIELDS)
                    if reference is not None and paired != reference:
                        raise ValueError(f"Unpaired training metadata for {seed}/{arm}")
                    reference = paired
                    job["direct_native_g8_max_abs"] = evaluate_model(model, seed, arm, boards, ids, writer)
                    jobs[f"{seed}-{arm}"] = job
                    print(f"Evaluated {seed} {arm}", flush=True)
        provenance = {
            "source_commit": revision, "training_commit": TRAINING_COMMIT,
            "archive_commit": ARCHIVE_COMMIT, "archive_sha256": ARCHIVE_SHA256,
            "source_sha256": {**TRAINING_SOURCE_SHA256, "evaluate.py": digest(Path(__file__).read_bytes())},
            "outputs_sha256": {name: digest((path / name).read_bytes())
                               for name in ("boards.csv", "predictions.csv")},
            "jobs": jobs,
            "config": {
                "seeds": SEEDS, "arms": ARMS, "random_board_seed": RANDOM_BOARD_SEED,
                "random_boards": 64, "requested_horizon": NATIVE_DEPTH, "last_generation": LAST_GENERATION,
                "batch_size": BATCH_SIZE, "regular_continuation": "repeat layer 8 on continuous state",
                "threshold": "logit >= 0", "encoding": "row-major 16x16, big bit order, hex",
            },
            "runtime": {
                "started_utc": start_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                "device": "cpu", "dtype": "float32", "machine": platform.machine(),
                "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                "matmul_precision": torch.get_float32_matmul_precision(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            },
        }
        (path / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        partial = OUTPUT.with_suffix(".partial")
        with ZipFile(partial, "w", compression=ZIP_DEFLATED) as output:
            for member in ("boards.csv", "predictions.csv", "provenance.json"):
                output.write(path / member, member)
        partial.replace(OUTPUT)
    print(f"{OUTPUT.name} sha256={digest(OUTPUT.read_bytes())}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    run(parser.parse_args().source_commit)
