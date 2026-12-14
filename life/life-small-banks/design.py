"""Fixed data banks, training schedules and file conventions for the small-bank Life sweep."""
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (17, 29, 43, 71)
REFERENCE_SIZES = tuple(2**i for i in range(6, 15))
SIZES = (4, 8, 16, 32, 64)
ARMS = ("tied_every", "regular_every")
GENERATIONS = (8, 32)
STEPS = 16384
PEAK_LR = .002
BATCH = 16
SIDE = 16
SOURCE = Path(__file__).resolve().parent
TRAIN_REV = "24a3843f379f525211beb8c75cfe9a063277cae2"
PREREG_REV = "3729442b0bb2039481b50eb8af52633bed552c7f"


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bank(seed):
    uniform = np.random.default_rng(seed + 10000)
    return (uniform.random((REFERENCE_SIZES[-1], SIDE, SIDE), dtype=np.float32) < .30).astype(np.uint8)


def schedule(seed, size, steps=STEPS):
    rng = np.random.default_rng(seed + 30000)
    epochs = (steps * BATCH + size - 1) // size
    indices = np.concatenate([rng.permutation(size) for _ in range(epochs)])[:steps * BATCH]
    time_rng = np.random.default_rng(seed + 20000)
    depths = np.concatenate([time_rng.permutation(np.arange(1, 9)) for _ in range((steps + 7) // 8)])
    return indices.astype("<u2").reshape(steps, BATCH), depths[:steps].astype(np.uint8)


def packed(board):
    return np.packbits(board.reshape(-1), bitorder="big").tobytes().hex()


def unpack(mask):
    if len(mask) != SIDE * SIDE // 4:
        raise ValueError("A Life mask must contain 256 bits")
    return np.unpackbits(np.frombuffer(bytes.fromhex(mask), np.uint8)).reshape(SIDE, SIDE)


def test_boards(reference):
    return np.stack([unpack(mask) for mask in reference["inputs"]])


def job_id(seed, size, arm):
    return f"{seed}-{size}-{arm}"


def matched_jobs():
    return [(seed, size, arm, STEPS, PEAK_LR) for seed in SEEDS for size in SIZES for arm in ARMS]


def fit_id(job):
    seed, size, arm, steps, rate = job
    return f"{job_id(seed, size, arm)}-{steps}-{rate:.3f}"
