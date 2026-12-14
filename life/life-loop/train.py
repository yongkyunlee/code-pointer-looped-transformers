"""Train local-attention Transformers on periodic Life boards in Kaggle.

The block, readout, matched block copies and FP16 optimizer loop adapt the maze
experiment's train.py. The neighborhood is given; its transition rule is learned.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SEEDS = (17, 29, 43, 71)
ARMS = ("tied_fixed", "tied_final", "tied_every", "tied_gate", "regular_final", "regular_every")
WIDTH = 32
HEAD_WIDTH = 8
MAX_DEPTH = 8
STEPS = 1000
BATCH = 16
SIDE = 16
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


class LocalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * HEAD_WIDTH)
        self.out = nn.Linear(HEAD_WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(), nn.Linear(64, WIDTH))
        self.state_norm = nn.LayerNorm(WIDTH)

    def forward(self, state, neighbors, gate=None):
        batch, height, width, channels = state.shape
        tokens = state.reshape(batch, height * width, channels)
        query, key_value = self.qkv(self.norm1(tokens)).split([HEAD_WIDTH, 2 * HEAD_WIDTH], dim=-1)
        # One gather serves both keys and values. The board wraps at its edges.
        keys, values = key_value[:, neighbors].split(HEAD_WIDTH, dim=-1)
        scores = (query.unsqueeze(-2) * keys).sum(-1) / math.sqrt(HEAD_WIDTH)
        attention = scores.softmax(-1).to(values.dtype)
        mixed = (attention.unsqueeze(-1) * values).sum(-2)
        hidden = tokens + self.out(mixed)
        updated = hidden + self.ff(self.norm2(hidden))
        if gate is not None:
            update_fraction = gate(tokens).sigmoid()
            updated = tokens + update_fraction * (updated - tokens)
        return self.state_norm(updated).reshape(batch, height, width, channels)


class LifeTransformer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.regular = arm.startswith("regular")
        self.cells = nn.Embedding(2, WIDTH)
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        block = LocalBlock()
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(MAX_DEPTH if self.regular else 1)])
        self.time_direction = nn.Parameter(torch.randn(WIDTH) * .1) if self.regular else None
        self.gate = nn.Linear(WIDTH, WIDTH) if arm == "tied_gate" else None
        self._neighbors = {}

    def start(self, boards, T):
        state = self.cells(boards.long())
        if self.regular:
            state = state + (T / MAX_DEPTH) * self.time_direction
        return state

    def advance(self, state, step):
        if step < 1 or (self.regular and step > MAX_DEPTH):
            raise ValueError(f"invalid step {step} for {self.arm}")
        height, width = state.shape[1:3]
        cache_key = (state.device, height, width)
        if cache_key not in self._neighbors:
            positions = torch.arange(height * width, device=state.device).reshape(height, width)
            adjacent = [positions.roll((-dy, -dx), dims=(0, 1)).flatten() for dy, dx in OFFSETS]
            self._neighbors[cache_key] = torch.stack(adjacent, dim=1)
        block = self.blocks[step - 1 if self.regular else 0]
        return block(state, self._neighbors[cache_key], self.gate)

    def features(self, state):
        return self.head[0](state)

    def read(self, state):
        return self.head[1](self.features(state)).squeeze(-1)

    def forward(self, boards, T):
        state = self.start(boards, T)
        for step in range(1, (MAX_DEPTH if self.regular else T) + 1):
            state = self.advance(state, step)
        return self.read(state)


def life_step(board):
    """Update every cell from its eight neighbors in the previous board."""
    near = sum(np.roll(board, (dy, dx), axis=(-2, -1)) for dy, dx in OFFSETS)
    return ((near == 3) | ((board != 0) & (near == 2))).astype(np.uint8)


def batches(seed):
    board_rng = np.random.default_rng(seed + 10000)
    time_rng = np.random.default_rng(seed + 20000)
    for start in range(0, STEPS, MAX_DEPTH):
        for depth in time_rng.permutation(np.arange(1, MAX_DEPTH + 1))[:STEPS - start]:
            board = board_rng.random((BATCH, SIDE, SIDE), dtype=np.float32) < .30
            yield board.astype(np.uint8), int(depth)


def weights_hash(model, shared=False):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if shared and not name.startswith(("cells.", "head.", "blocks.0.")):
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.shape}|{array.dtype}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(seed, arm, job_dir, source_commit):
    if not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise ValueError("full Git source revision required")
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError((seed, arm))
    job_dir = Path(job_dir)
    job_dir.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(seed)
    model = LifeTransformer(arm)
    metadata = dict(
        seed=seed, arm=arm, source_commit=source_commit, attempts=STEPS,
        initial_shared_sha256=weights_hash(model, shared=True),
        initial_model_sha256=weights_hash(model), params=sum(p.numel() for p in model.parameters()),
        skipped_steps=[], log=[], block_calls=0, depth_counts={str(k): 0 for k in range(1, MAX_DEPTH + 1)},
    )
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    board_hash, drawn_hash, used_hash = (hashlib.sha256() for _ in range(3))
    started = time.monotonic()
    for i, (board, drawn) in enumerate(batches(seed)):
        T = 4 if arm == "tied_fixed" else drawn
        depth = MAX_DEPTH if model.regular else T
        every = arm in ("tied_every", "tied_gate", "regular_every")
        board_hash.update(board.tobytes())
        drawn_hash.update(bytes([drawn]))
        used_hash.update(bytes([T]))
        metadata["depth_counts"][str(T)] += 1
        metadata["block_calls"] += depth
        targets = [board]
        for _ in range(T):
            targets.append(life_step(targets[-1]))
        sequence = torch.from_numpy(np.stack(targets)).to(device=device, dtype=torch.float32)
        lr = .0002 + .0018 * (1 + math.cos(math.pi * i / (STEPS - 1))) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = []
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            state = model.start(sequence[0], T)
            for step in range(1, depth + 1):
                state = model.advance(state, step)
                if every or step == depth:
                    logits = model.read(state)
                    target = sequence[min(step, T)]
                    losses.append(F.binary_cross_entropy_with_logits(logits.float(), target))
            loss = torch.stack(losses).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            metadata["skipped_steps"].append(i + 1)
        if (i + 1) % 100 == 0:
            row = dict(step=i + 1, loss=loss.item(), elapsed_s=time.monotonic() - started)
            metadata["log"].append(row)
            print(seed, arm, row, flush=True)
    metadata.update(board_stream_sha256=board_hash.hexdigest(), drawn_depth_sha256=drawn_hash.hexdigest(),
                    used_depth_sha256=used_hash.hexdigest())
    path = job_dir / "checkpoint.pt"
    temp_path = job_dir / "checkpoint.pt.part"
    torch.save(dict(seed=seed, arm=arm, source_commit=source_commit, weights=model.state_dict()), temp_path)
    temp_path.replace(path)
    metadata["checkpoint_sha256"] = file_hash(path)
    temp_meta = job_dir / "train.json.part"
    temp_meta.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temp_meta.replace(job_dir / "train.json")
    return model.eval()


def load_model(seed, arm, job_dir, source_commit):
    job_dir = Path(job_dir)
    path = job_dir / "checkpoint.pt"
    metadata = json.loads((job_dir / "train.json").read_text())
    if file_hash(path) != metadata["checkpoint_sha256"]:
        raise ValueError(f"checkpoint digest differs: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    for key, expected in dict(seed=seed, arm=arm, source_commit=source_commit).items():
        if payload[key] != expected or metadata[key] != expected:
            raise ValueError(f"incorrect checkpoint {key}: {path}")
    model = LifeTransformer(arm)
    model.load_state_dict(payload["weights"], strict=True)
    return model.to(torch.device("cuda", torch.cuda.current_device())).eval()
