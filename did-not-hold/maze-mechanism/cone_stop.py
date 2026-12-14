"""Frozen-model causal intervention and same-phase stopping measurements (Kaggle)."""
import hashlib
import json

import numpy as np
import torch

from data import make_maze, make_wall_drop


def grid_tensor(boards, device):
    return torch.as_tensor(np.stack([b.grid for b in boards]), dtype=torch.long, device=device)


def fingerprint(grid):
    return hashlib.sha256(grid.astype("u1").tobytes()).hexdigest()


def record(file, **fields):
    file.write(json.dumps(fields, separators=(",", ":"), allow_nan=False) + "\n")


def read_attention(block, inputs, sites):
    """Recompute one query per board from the actual block's inputs."""
    state, rel = inputs
    batch, height, width, dim = state.shape
    tokens = state.reshape(batch, height * width, dim)
    q, k, _ = block.qkv(block.norm1(tokens)).reshape(
        batch, height * width, 3, block.heads, dim // block.heads
    ).unbind(2)
    batch_id = torch.arange(batch, device=state.device)
    query_id = sites[:, 0] * width + sites[:, 1]
    query = q[batch_id, query_id]
    logits = (query[:, None] * k).sum(-1).transpose(1, 2) / (dim // block.heads) ** 0.5
    bias = block.row_bias[:, rel[0][query_id]] + block.col_bias[:, rel[1][query_id]]
    return (logits + bias.transpose(0, 1)).softmax(-1).mean(1).reshape(batch, height, width)


def measure_cone(model, seed, kind, out, device):
    split = "mechanism-cone-v1"
    with (out / "cone.jsonl").open("w") as file:
        for base in range(0, 64, 8):
            triples = [make_wall_drop(17, split, i) for i in range(base, base + 8)]
            open_boards, wall_boards, coords = zip(*triples)
            sites = torch.as_tensor(coords, device=device)
            owner = torch.arange(len(sites), device=device)
            loc = (owner, sites[:, 0], sites[:, 1])
            x = clean = model.embed(grid_tensor(open_boards, device))
            wall_x = donor = model.embed(grid_tensor(wall_boards, device))
            for block in range(4):
                clean = model.step(clean, x, block)
                donor = model.step(donor, wall_x, block)
            patched = clean.clone()
            patched[loc] = donor[loc]
            sham = clean.clone()
            sham[loc] = clean[loc]
            for lag in range(5):
                attn = None
                if lag:
                    block = 3 + lag
                    actual = model.blocks[block % 2 if kind == "tied" else block]
                    captured = []
                    def sample(module, args):
                        captured.append(read_attention(module, args, sites))
                    hook = actual.register_forward_pre_hook(sample)
                    try:
                        clean = model.step(clean, x, block)
                    finally:
                        hook.remove()
                    if len(captured) != 1:
                        raise ValueError("Expected one executed attention block.")
                    attn = captured[0].cpu().numpy()
                    patched = model.step(patched, x, block)
                    sham = model.step(sham, x, block)
                delta = (patched - clean).norm(dim=-1).float().cpu().numpy()
                sham_max = (sham - clean).norm(dim=-1).flatten(1).amax(1).cpu().tolist()
                for offset, site in enumerate(coords):
                    record(file, seed=seed, kind=kind, board=base + offset, split=split,
                           grid=fingerprint(open_boards[offset].grid), source=list(site), lag=lag,
                           sham_max=sham_max[offset], l2=delta[offset].tolist(),
                           attention=None if attn is None else attn[offset].tolist())


def measure_stop(model, seed, kind, out, device):
    split = "mechanism-stop-v1"
    horizon = 16 if kind == "tied" else 4
    with (out / "stop.jsonl").open("w") as file:
        for base in range(0, 128, 8):
            boards = [make_maze(17, split, i) for i in range(base, base + 8)]
            grid = grid_tensor(boards, device)
            walkable = (grid != 0).unsqueeze(-1)
            truth = torch.as_tensor(np.stack([b.path for b in boards]), device=device)
            x = state = model.embed(grid)
            for loop in range(1, horizon + 1):
                previous = state
                for block in (2 * loop - 2, 2 * loop - 1):
                    state = model.step(state, x, block)
                change = ((state - previous) * walkable).flatten(1).norm(dim=1)
                scale = (previous * walkable).flatten(1).norm(dim=1)
                mask = model.read(state) >= 0
                metrics = torch.stack((change, scale, (mask & truth).sum((1, 2)),
                                       (mask & ~truth).sum((1, 2)),
                                       (~mask & truth).sum((1, 2))), dim=1).cpu().tolist()
                for offset, (board, values) in enumerate(zip(boards, metrics)):
                    delta, previous_norm, tp, fp, fn = values
                    record(file, seed=seed, kind=kind, board=base + offset, split=split,
                           grid=fingerprint(board.grid), path_edges=int(board.distance[board.goal]),
                           loop=loop, change=delta, previous_norm=previous_norm,
                           tp=int(tp), fp=int(fp), fn=int(fn))


@torch.inference_mode()
def run(model, seed, kind, out):
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Run measurements on Kaggle GPUs.")
    model.eval()
    measure_cone(model, seed, kind, out, device)
    measure_stop(model, seed, kind, out, device)
