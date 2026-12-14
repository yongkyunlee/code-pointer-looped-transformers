"""Fixed data banks, training schedules and file conventions for K4c."""
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (17, 29, 43, 71)
SIZES = tuple(2**i for i in range(6, 15))
ARMS = ("tied_every", "regular_every")
GENERATIONS = (8, 32)
STEPS = 1024
BATCH = 16
SIDE = 16
SOURCE = Path(__file__).resolve().parent
TRAIN_REV = "24a3843f379f525211beb8c75cfe9a063277cae2"
PREREG_REV = "299067c1752d214aea9370bd3743995c0d345b46"


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bank(seed):
    uniform = np.random.default_rng(seed + 10000)
    return (uniform.random((SIZES[-1], SIDE, SIDE), dtype=np.float32) < .30).astype(np.uint8)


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


BUDGETS = (1024, 4096, 16384)
RATES = (.001, .002, .004)
DENSE = "dense_untied"


def pilot_jobs():
    return [(17, SIZES[-1], "regular_every", steps, rate) for steps in BUDGETS for rate in RATES] + [
        (17, SIZES[-1], DENSE, 1000, .002)]


def matched_jobs(steps, rate):
    return [(seed, size, arm, steps, rate) for seed in SEEDS for size in SIZES for arm in ARMS]


def fit_id(job):
    seed, size, arm, steps, rate = job
    return f"{job_id(seed, size, arm)}-{steps}-{rate:.3f}"


def select(pilot_counts):
    if set(pilot_counts) != {fit_id(job) for job in pilot_jobs()}:
        raise ValueError("Selection requires all ten pilot fits")
    qualified = [(steps, rate) for seed, size, arm, steps, rate in pilot_jobs() if arm != DENSE
                 and pilot_counts[fit_id((seed, size, arm, steps, rate))]["8"] >= 61]
    return min(qualified) if qualified else None
