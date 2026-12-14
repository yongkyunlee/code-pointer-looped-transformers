"""G1 ring systems and FP32 local Transformers. See PREREGISTRATION.md for sources."""
import copy
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SYSTEMS = ("diffusion", "shift", "rule110", "logistic")
ARMS = ("looped", "regular")
SEEDS = (17, 29, 43, 71)
CELLS, NATIVE, END, TEST_SEED = 64, 8, 72, 481518
UPDATES, BATCH = 1000, 16


def rings(system, rng, count):
    shape = (count, CELLS)
    if system == "rule110":
        return (rng.random(shape) < 0.5).astype("float32")
    if system == "logistic":
        return rng.uniform(.2, .8, shape).astype("float32")
    u = np.zeros(shape)
    for _ in range(4):
        center = rng.uniform(0, CELLS, (count, 1))
        width = rng.uniform(2, 6, (count, 1))
        amplitude = rng.uniform(.4, 1, (count, 1))
        delta = np.abs(np.arange(CELLS) - center)
        distance = np.minimum(delta, CELLS - delta)
        u += amplitude * np.exp(-.5 * (distance / width) ** 2)
    return (u / u.max(axis=1, keepdims=True)).astype("float32")


def advance(system, u):
    if system == "logistic":
        u = 3.9 * u * (1 - u)
    left = np.roll(u, 1, axis=-1)
    if system == "shift":
        return left
    right = np.roll(u, -1, axis=-1)
    if system == "diffusion":
        return u + .12 * (left - 2 * u + right)
    if system == "rule110":
        patterns = (4 * left + 2 * u + right).astype(np.uint8)
        return ((110 >> patterns) & 1).astype(u.dtype)
    if system == "logistic":
        return .9 * u + .05 * (left + right)
    raise ValueError(system)


def trajectory(system, start, steps):
    u = start.astype(np.float64)
    frames = []
    for _ in range(steps):
        u = advance(system, u)
        frames.append(u)
    return np.stack(frames)


def array_hash(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


class LocalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 24)
        self.bias = nn.Parameter(torch.tensor([1., -1.]))
        self.out = nn.Linear(8, 16)
        self.ff_norm = nn.LayerNorm(16)
        self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        self.state_norm = nn.LayerNorm(16)

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, 2, 4)).unbind(dim=-3)
        # Two-key softmax reduces to sigmoid(score_left - score_right).
        dk = k.roll(1, 1) - k.roll(-1, 1)
        left_weight = ((q * dk).sum(-1) / math.sqrt(4) + self.bias).sigmoid()
        right_v = v.roll(-1, 1)
        mix = torch.lerp(right_v, v.roll(1, 1), left_weight.unsqueeze(-1))
        hidden = x + self.out(mix.flatten(-2))
        return self.state_norm(hidden + self.ff(self.ff_norm(hidden)))


class Simulator(nn.Module):
    def __init__(self, system, arm):
        super().__init__()
        self.binary = system == "rule110"
        self.embedding = nn.Embedding(2, 16) if self.binary else nn.Linear(1, 16)
        self.head = nn.Linear(16, 1)
        pair = nn.Sequential(LocalLayer(), LocalLayer())
        self.pairs = nn.ModuleList([copy.deepcopy(pair) for _ in range(1 if arm == "looped" else NATIVE)])

    def initial(self, x):
        return self.embedding(x.long() if self.binary else x.unsqueeze(-1))

    def forward(self, x, steps):
        state = self.initial(x)
        outputs = []
        for i in range(steps):
            state = self.pairs[min(i, len(self.pairs) - 1)](state)
            outputs.append(self.head(state).squeeze(-1))
        return torch.stack(outputs)

    def native_last(self, x):
        state = self.initial(x)
        for pair in self.pairs:
            state = pair(state)
        return self.head(state).squeeze(-1)


def loss_for(system, output, target):
    return (F.binary_cross_entropy_with_logits(output, target)
            if system == "rule110" else F.mse_loss(output, target))

