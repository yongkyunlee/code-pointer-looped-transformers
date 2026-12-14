"""Life-loop model and optimizer adapted from 24a3843f379f525211beb8c75cfe9a063277cae2."""
import copy
import hashlib
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from design import ARMS, digest, dump, schedule

WIDTH = 32
HEAD_WIDTH = 8
MAX_DEPTH = 8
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


def weights_hash(model, shared=False):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if shared and not name.startswith(("cells.", "head.", "blocks.0.")):
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.shape}|{array.dtype}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def fit(seed, size, arm, boards, folder, revision, steps, peak_lr):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    torch.manual_seed(seed)
    model = LifeTransformer(arm)
    indices, depths = schedule(seed, size, steps)
    meta = dict(seed=seed, size=size, arm=arm, source_commit=revision, steps=steps, peak_lr=peak_lr,
                params=sum(p.numel() for p in model.parameters()),
                initial_shared_sha256=weights_hash(model, shared=True),
                initial_model_sha256=weights_hash(model),
                bank_sha256=digest(boards[:size].tobytes()),
                index_sha256=digest(indices.tobytes()), depth_sha256=digest(depths.tobytes()),
                skipped_steps=[], successful_steps=0, block_calls=0, log=[])
    board_hash = hashlib.sha256()
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    for i, (batch_indices, drawn) in enumerate(zip(indices, depths, strict=True)):
        T = int(drawn)
        depth = MAX_DEPTH if model.regular else T
        board = boards[batch_indices]
        board_hash.update(board.tobytes())
        targets = [board]
        for _ in range(T):
            targets.append(life_step(targets[-1]))
        sequence = torch.from_numpy(np.stack(targets)).to(device=device, dtype=torch.float32)
        lr = peak_lr / 10 + (peak_lr - peak_lr / 10) * (1 + math.cos(math.pi * i / (steps - 1))) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr
        for attempt in range(8):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                state = model.start(sequence[0], T)
                for step in range(1, depth + 1):
                    state = model.advance(state, step)
                    logits = model.read(state)
                    losses.append(F.binary_cross_entropy_with_logits(logits.float(), sequence[min(step, T)]))
                loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {i + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Nonfinite gradient norm at step {i + 1}")
                break
            meta["skipped_steps"].append(i + 1)
            print("Overflow; retrying batch", seed, size, arm, i + 1, attempt + 1, flush=True)
        else:
            raise FloatingPointError(f"Eight overflows at step {i + 1}")
        meta["successful_steps"] += 1
        meta["block_calls"] += depth
        if (i + 1) % 100 == 0 or i + 1 == steps:
            row = dict(step=i + 1, lr=lr, loss=loss.item(), elapsed_s=time.monotonic() - started)
            meta["log"].append(row)
            print(seed, size, arm, row, flush=True)
    model = model.to("cpu").eval()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Invalid final weights")
    checkpoint = folder / "checkpoint.pt"
    torch.save(dict(seed=seed, size=size, arm=arm, source_commit=revision, steps=steps, peak_lr=peak_lr,
                    weights=model.state_dict()), checkpoint)
    meta.update(board_stream_sha256=board_hash.hexdigest(),
                checkpoint_sha256=digest(checkpoint.read_bytes()), train_seconds=time.monotonic()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    dump(folder / "train.json", meta)
    return model
