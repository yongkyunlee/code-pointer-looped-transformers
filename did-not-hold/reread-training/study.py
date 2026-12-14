"""Task definitions. All learned modules and oracle transitions come from earlier runs."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
# The two pre-existing train.py files have different module-level dependencies.
sys.path.extend(str(BASE / name) for name in ("maze", "life-regular-budget", "dynamics-classes"))
from data import batch as mazes
from dynamics import Simulator, rings, trajectory
from train import Net as MazeNet


def load_source(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


life = load_source("life_train", "life-regular-budget/train.py")
life_panel = load_source("life_panel", "life-loop/measure.py")
growth = load_source("growth", "growth-and-break/measure.py")
SEEDS = (17, 29, 43, 71)
ARMS = ("carry-only", "re-read")
TASKS = ("rule110", "life", "maze")
NATIVE = {"rule110": 8, "life": 8, "maze": 4}
END = {"rule110": 72, "life": 32, "maze": 16}
UPDATES = {"rule110": 1000, "life": 1000, "maze": 1200}
BATCH = 16
TEST_SEED = 481518
MAZE_TEST = "recipe-robustness-test"


def targets(task, x, steps):
    if task == "rule110":
        return trajectory(task, x, steps).astype(np.uint8)
    states = []
    for _ in range(steps):
        x = life.life_step(x)
        states.append(x)
    return np.stack(states)


def training_data(task, seed):
    rng = np.random.default_rng(10000 + seed)
    for i in range(UPDATES[task]):
        if task == "maze":
            x, path = mazes(9, "train", i * BATCH, BATCH, seed=seed)
            yield x, path[None]
        else:
            x = (rings(task, rng, BATCH) if task == "rule110" else
                 (rng.random((BATCH, 16, 16), dtype=np.float32) < .30).astype(np.uint8))
            yield x, targets(task, x, NATIVE[task])


def test_panel(task, native_maze=False):
    if task == "maze":
        x, path = mazes(9 if native_maze else 17, MAZE_TEST, 0, 128, seed=0)
        steps = NATIVE[task] if native_maze else END[task]
        return x, np.broadcast_to(path, (steps, *path.shape))
    x = (rings(task, np.random.default_rng(TEST_SEED), 64) if task == "rule110"
         else life_panel.soup(TEST_SEED))
    return x, targets(task, x, END[task])


class Model(nn.Module):
    def __init__(self, task, arm):
        super().__init__()
        self.task = task
        self.reread = arm == "re-read"
        if task == "rule110":
            self.net = Simulator(task, "looped")
        elif task == "life":
            self.net = life.LifeTransformer("tied_every")
        else:
            self.net = MazeNet("tied", 48)

    def embed(self, x):
        if self.task == "rule110":
            return self.net.initial(x)
        if self.task == "life":
            return self.net.start(x, NATIVE["life"])
        return self.net.embed(x.long())

    def step(self, state, embedding, depth):
        if depth > 1 and self.reread:
            state = state + embedding
        if self.task == "rule110":
            return self.net.pairs[0](state)
        if self.task == "life":
            return self.net.advance(state, depth)
        # Calls 0 and 1 select the tied pair without the upstream implicit recall.
        # In these calls the second tensor only supplies grid shape and device.
        state = self.net.step(state, embedding, 0)
        return self.net.step(state, embedding, 1)

    def read(self, state):
        if self.task == "rule110":
            return self.net.head(state).squeeze(-1)
        return self.net.read(state)

    def forward(self, x):
        state = embedding = self.embed(x)
        exits = []
        for depth in range(1, NATIVE[self.task] + 1):
            state = self.step(state, embedding, depth)
            if self.task != "maze" or depth == NATIVE[self.task]:
                exits.append(self.read(state))
        return torch.stack(exits)
