"""Checkpoint diagnostics for Experiment A's frozen path models. Run on Kaggle."""

import copy
import hashlib
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import batch


@lru_cache(maxsize=3)
def _boards(size, split, count):
    # The data generator keys each maze on split, size, index, and generator seed.
    return batch(size, split, 0, count, seed=0)


def _layer_states(model, grid):
    device = model.embed.weight.device
    x = h = model.embed(torch.as_tensor(grid, device=device))
    for index in range(model.depth):
        h = model.step(h, x, index)
        yield h.detach().float().cpu().numpy()


def _features(h):
    ones = np.ones((*h.shape[:-1], 1), dtype=np.float64)
    return np.concatenate((h, ones), axis=-1)


def _fit_readers(model, grid, truth):
    # Keep only ordinary floor cells, then give the two classes equal total
    # weight over the entire fit set. Normalize before adding the ridge penalty.
    floor = grid == 1
    y = truth[floor].astype(np.float64)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if min(n_pos, n_neg) == 0:
        raise ValueError("The path reader needs positive and negative fit cells")
    p = model.embed.embedding_dim + 1
    gram = np.zeros((model.depth, p, p))
    rhs = np.zeros((model.depth, p))
    for offset in range(0, len(grid), 8):
        sl = slice(offset, offset + 8)
        keep = floor[sl]
        target = truth[sl][keep]
        weights = np.where(target, 0.5 / n_pos, 0.5 / n_neg)
        for layer, state in enumerate(_layer_states(model, grid[sl])):
            x = _features(state[keep])
            gram[layer] += x.T @ (weights[:, None] * x)
            rhs[layer] += x.T @ (weights * target)
    # Penalize the coefficients, leaving the intercept free.
    gram[:, np.arange(p - 1), np.arange(p - 1)] += 1e-4
    return [np.linalg.solve(g, r) for g, r in zip(gram, rhs)]


@torch.no_grad()
def path_probe_rows(model):
    """Refit eight linear path readers on disjoint boards and score ordinary floor."""
    if model.kind != "untied" or model.depth != 8:
        raise ValueError("Path probes expect the eight-layer regular maze model")
    fit_grid, fit_truth = _boards(17, "maze-film-probe-fit", 64)
    grid, truth = _boards(17, "maze-film-test", 128)
    readers = _fit_readers(model, fit_grid, fit_truth)
    rows = []
    for offset in range(0, len(grid), 8):
        sl = slice(offset, offset + 8)
        floor = grid[sl] == 1
        target = truth[sl] & floor
        for index, state in enumerate(_layer_states(model, grid[sl])):
            w = readers[index]
            pred = (state @ w[:-1] + w[-1] >= 0.5) & floor
            for j, (mask, label, keep) in enumerate(zip(pred, target, floor)):
                rows.append(dict(
                    layer=index + 1,
                    board=offset + j,
                    tp=int(np.sum(mask & label)),
                    fp=int(np.sum(mask & ~label)),
                    fn=int(np.sum(~mask & label)),
                    tn=int(np.sum(~mask & ~label & keep)),
                    mask_hex=np.packbits(mask, bitorder="little").tobytes().hex(),
                ))
    return rows


def _block_gradients(net, grid, target):
    logits = net(grid)
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=target.new_tensor(3.0))
    grads = torch.autograd.grad(loss, tuple(net.blocks.parameters()))
    return logits.detach(), torch.cat([g.detach().reshape(-1) for g in grads])


@torch.inference_mode(False)
@torch.enable_grad()
def gradient_rows(model):
    """Recover each unrolled visit's partial derivative of the *final* task loss."""
    if model.kind != "tied" or len(model.blocks) != 2 or model.depth != 8:
        raise ValueError("Expected four visits to the same pair of maze blocks")
    device = model.embed.weight.device
    shared = copy.deepcopy(model).eval()
    shared.rel = {}
    copies = copy.deepcopy(shared)
    copies.kind = "untied"
    copies.blocks = nn.ModuleList([
        copy.deepcopy(block) for _ in range(4) for block in shared.blocks
    ])
    grid, truth = _boards(9, "maze-film-gradient", 128)
    rows = []
    with torch.autocast(device_type=device.type, enabled=False):
        for batch_id in range(4):
            sl = slice(batch_id * 32, (batch_id + 1) * 32)
            x = torch.as_tensor(grid[sl], device=device)
            y = torch.as_tensor(truth[sl], device=device).float()
            expected, tied_grad = _block_gradients(shared, x, y)
            actual, per_use = _block_gradients(copies, x, y)
            # Changing parameter identity must preserve the forward pass. In
            # the copied graph the cotangent from later loops is still intact.
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
            terms = per_use.double().reshape(4, -1)
            tied = tied_grad.double()
            gram = (terms @ terms.T).cpu().numpy()
            tied_norm_sq = tied.square().sum().item()
            residual_norm_sq = (terms.sum(0) - tied).square().sum().item()
            if (not np.all(np.isfinite(gram)) or np.min(gram.diagonal()) <= 0
                    or not np.isfinite(tied_norm_sq) or tied_norm_sq <= 0
                    or not np.isfinite(residual_norm_sq)
                    or residual_norm_sq > 1e-8 * tied_norm_sq):
                raise ValueError(f"Invalid gradient decomposition on diagnostic batch {batch_id}")
            digest = hashlib.sha256(grid[sl].tobytes() + truth[sl].tobytes()).hexdigest()
            for i in range(4):
                for j in range(i, 4):
                    rows.append(dict(
                        batch=batch_id, batch_sha256=digest, loop_i=i + 1, loop_j=j + 1,
                        dot=float(gram[i, j]), tied_norm_sq=tied_norm_sq,
                        residual_norm_sq=residual_norm_sq,
                    ))
    return rows
