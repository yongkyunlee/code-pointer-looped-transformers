"""P1 Stage A: variable tracing with a target after every hop, looped against regular.

Each program is a set of assignment lines from K chains. A chain of h lines reads
x_h = x_{h-1}, ..., x_2 = x_1, x_1 = digit. The query names x_h of one chain; the
answer is that chain's digit. One input position holds one line, embedded as
E_lhs(lhs) + E_rhs(rhs), so the model has no positional encoding and a line's
place in the program carries no information. The query position holds E_q(name).

Looped arm: one shared layer applied once per step. Regular arm: eight distinct
layers. Both arms run 8 steps in training with a readout after every step; the
target after step k is the name reached after k hops, or the digit once the
chain ends (min(k, h)). Past 8 steps the regular arm repeats its last layer.
"""
import functools
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NAMES = 64
DIGITS = 10
VOCAB_OUT = NAMES + DIGITS          # output classes: names 0..63, digits 64..73
CHAINS = 4
TRAIN_HOPS = tuple(range(1, 9))
TEST_HOPS = tuple(range(1, 17))
TRAIN_STEPS = 8
WIDTH = 64
HEADS = 4
FF = 256
BATCH = 32
UPDATES = 8192
PEAK_LR = 2e-3
SEEDS = (17, 29, 43, 71)
SIZES = (8192, 16384, 32768, 65536, 131072, 262144)
ARMS = ("looped", "regular")
TEST_PER_HOP = 256


def dump(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ data
def program(rng, h):
    """Return (lhs[L], rhs[L], query, targets[TRAIN or more steps]) for one program with hop count h."""
    names = rng.choice(NAMES, size=CHAINS * h, replace=False).reshape(CHAINS, h)
    digits = rng.choice(DIGITS, size=CHAINS, replace=False)
    lhs, rhs = [], []
    for c in range(CHAINS):
        for j in range(h):
            lhs.append(names[c, j])
            rhs.append(NAMES + digits[c] if j == 0 else names[c, j - 1])
    order = rng.permutation(len(lhs))
    q = rng.integers(CHAINS)
    # targets: after step k (1-based), node reached after k hops from x_h
    chain = [names[q, j] for j in range(h - 1, -1, -1)] + [NAMES + digits[q]]  # x_h, x_{h-1}, ..., x_1, digit
    return np.array(lhs)[order], np.array(rhs)[order], names[q, h - 1], np.array(chain[1:])


@functools.lru_cache(maxsize=16)
def build_set(seed, h, n, salt):
    rng = np.random.default_rng([seed, h, salt])
    rows = [program(rng, h) for _ in range(n)]
    lhs = np.stack([r[0] for r in rows]).astype(np.int64)
    rhs = np.stack([r[1] for r in rows]).astype(np.int64)
    q = np.array([r[2] for r in rows], np.int64)
    path = np.stack([r[3] for r in rows]).astype(np.int64)   # [n, h]
    return dict(lhs=lhs, rhs=rhs, q=q, path=path)


def train_bank(seed, size):
    """size distinct programs, split evenly over hops 1..8, nested across sizes (prefix of the largest bank)."""
    per = size // len(TRAIN_HOPS)
    return {h: {k: v[:per] for k, v in build_set(seed, h, SIZES[-1] // len(TRAIN_HOPS), 1).items()}
            for h in TRAIN_HOPS}


def test_set(h):
    return build_set(999, h, TEST_PER_HOP, 2)


def targets_for(path, steps):
    h = path.shape[1]
    idx = np.minimum(np.arange(steps), h - 1)
    return path[:, idx]                                       # [n, steps]


# ------------------------------------------------------------------ model
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.n2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, FF), nn.GELU(), nn.Linear(FF, WIDTH))
        self.out_norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        y = self.n1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        x = x + self.ff(self.n2(x))
        return self.out_norm(x)


class Tracer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.lhs = nn.Embedding(NAMES, WIDTH)
        self.rhs = nn.Embedding(VOCAB_OUT, WIDTH)
        self.query = nn.Embedding(NAMES, WIDTH)
        self.layers = nn.ModuleList([Layer() for _ in range(TRAIN_STEPS if arm == "regular" else 1)])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VOCAB_OUT))

    def start(self, lhs, rhs, q):
        lines = self.lhs(lhs) + self.rhs(rhs)
        return torch.cat([lines, self.query(q)[:, None]], 1)

    def step(self, x, k):
        layer = self.layers[min(k, len(self.layers)) - 1]
        return layer(x)

    def read(self, x):
        return self.head(x[:, -1])

    def run(self, lhs, rhs, q, steps):
        x = self.start(lhs, rhs, q)
        out = []
        for k in range(1, steps + 1):
            x = self.step(x, k)
            out.append(self.read(x))
        return torch.stack(out, 1)                             # [B, steps, V]


def params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ fit and score
def fit(seed, size, arm, device, updates=UPDATES, log_every=512):
    started = time.monotonic()
    torch.manual_seed(seed)
    bank = train_bank(seed, size)
    model = Tracer(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    rng = np.random.default_rng([seed, size, 7])
    hops = np.concatenate([rng.permutation(TRAIN_HOPS) for _ in range(updates // len(TRAIN_HOPS) + 1)])[:updates]
    per = size // len(TRAIN_HOPS)
    cursors = {h: rng.permutation(per) for h in TRAIN_HOPS}
    pos = {h: 0 for h in TRAIN_HOPS}
    stream = hashlib.sha256()
    log = []
    for i, h in enumerate(hops):
        h = int(h)
        take = []
        while len(take) < BATCH:
            if pos[h] == per:
                cursors[h], pos[h] = rng.permutation(per), 0
            n = min(BATCH - len(take), per - pos[h])
            take.extend(cursors[h][pos[h]:pos[h] + n])
            pos[h] += n
        take = np.array(take)
        stream.update(take.tobytes())
        d = bank[h]
        lhs = torch.from_numpy(d["lhs"][take]).to(device)
        rhs = torch.from_numpy(d["rhs"][take]).to(device)
        q = torch.from_numpy(d["q"][take]).to(device)
        tgt = torch.from_numpy(targets_for(d["path"][take], TRAIN_STEPS)).to(device)
        lr = PEAK_LR / 10 + (PEAK_LR - PEAK_LR / 10) * (1 + math.cos(math.pi * i / (updates - 1))) / 2
        for g in opt.param_groups:
            g["lr"] = lr
        logits = model.run(lhs, rhs, q, TRAIN_STEPS)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_OUT), tgt.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at {i + 1}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % log_every == 0 or i + 1 == updates:
            row = dict(step=i + 1, loss=round(loss.item(), 5), lr=lr, s=round(time.monotonic() - started, 1))
            log.append(row)
            print(seed, size, arm, row, flush=True)
    meta = dict(seed=seed, size=size, arm=arm, updates=updates, params=params(model),
                stream_sha256=stream.hexdigest(), train_seconds=time.monotonic() - started, log=log)
    return model.eval(), meta


@torch.no_grad()
def score(model, device, hops=TEST_HOPS):
    """Exact answers out of TEST_PER_HOP: hops <= 8 read after 8 steps, longer hops after 16."""
    out = {}
    for h in hops:
        d = test_set(h)
        steps = 8 if h <= 8 else 16
        logits = model.run(torch.from_numpy(d["lhs"]).to(device), torch.from_numpy(d["rhs"]).to(device),
                           torch.from_numpy(d["q"]).to(device), steps)
        pred = logits.argmax(-1).cpu().numpy()                 # [n, steps]
        tgt = targets_for(d["path"], steps)
        out[str(h)] = dict(steps=steps, exact=int((pred[:, -1] == tgt[:, -1]).sum()),
                           per_step=[int(x) for x in (pred == tgt).sum(0)])
    return out
