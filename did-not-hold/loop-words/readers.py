"""GPU vocabulary readers. Model states and token IDs use the row-vector convention."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def _unit_rms(x):
    x = x.float()
    return x * x.square().mean(dim=1, keepdim=True).clamp_min(1e-20).rsqrt()


@torch.no_grad()
def final_rms(y):
    """Mean of the per-position RMS of native final head-input states in training."""
    return y.float().square().mean(dim=1).sqrt().mean()


@torch.no_grad()
def raw_reader(x, y_training_rms):
    return _unit_rms(x) * y_training_rms


@dataclass
class DepthReader:
    matrix: torch.Tensor
    bias: torch.Tensor


@torch.no_grad()
def fit_reader(x, y):
    """Ridge regression from unit-RMS rows to native final head-input rows."""
    if x.shape != y.shape or x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Reader training requires paired state matrices with at least two rows")
    x = _unit_rms(x)
    y = y.float()
    x_mean, y_mean = x.mean(0), y.mean(0)
    x = x - x_mean
    y = y - y_mean
    penalty = 0.01 * x.square().sum() / x.shape[1]
    if not torch.isfinite(penalty) or penalty <= 0:
        raise ValueError("Degenerate reader training states")
    # Equivalent dual form avoids factoring a hidden-width matrix for short fits.
    if x.shape[0] < x.shape[1]:
        gram = x @ x.T
        gram.diagonal().add_(penalty)
        matrix = x.T @ torch.linalg.solve(gram, y)
    else:
        gram = x.T @ x
        gram.diagonal().add_(penalty)
        matrix = torch.linalg.solve(gram, x.T @ y)
    return DepthReader(matrix, y_mean - x_mean @ matrix)


@torch.no_grad()
def predict_reader(fit, x):
    return _unit_rms(x) @ fit.matrix + fit.bias


@torch.no_grad()
def read_logits(z, output, bias=None, row_chunk=64):
    """Full native vocabulary top ID and probability for each head-input row.

    The head uses its weight dtype, as in native inference. The denominator
    includes all output rows, even model padding IDs, and is accumulated in fp32.
    """
    ids, probabilities = [], []
    for rows in z.split(row_chunk):
        logits = F.linear(rows.to(output.dtype), output, bias).float()
        top, idx = logits.max(dim=1)
        ids.append(idx)
        probabilities.append((top - logits.logsumexp(dim=1)).exp())
    return torch.cat(ids), torch.cat(probabilities)


@dataclass
class Alignment:
    matrix: torch.Tensor
    embeddings: torch.Tensor
    vocab_ids: torch.Tensor
    vocab_norms: torch.Tensor
    mean_norm: torch.Tensor


@torch.no_grad()
def fit_alignment(output, embeddings, vocab_ids, vocab_chunk=2048):
    """Vocab-only LatentMAS ridge map O A ~= E, using tokenizer-supported IDs."""
    ids = torch.as_tensor(vocab_ids, device=output.device, dtype=torch.long)
    ids = torch.unique(ids, sorted=True)
    if ids.ndim != 1 or not ids.numel() or ids[0] < 0 or ids[-1] >= min(len(output), len(embeddings)):
        raise ValueError("Vocabulary IDs must identify rows present in both model matrices")
    d = output.shape[1]
    if embeddings.shape[1] != d:
        raise ValueError("Input embeddings and output rows must have the same width")
    gram = torch.zeros((d, d), dtype=torch.float32, device=output.device)
    cross = torch.zeros_like(gram)
    norms = []
    for chunk in ids.split(vocab_chunk):
        o = output.index_select(0, chunk).float()
        e = embeddings.index_select(0, chunk).float()
        gram.addmm_(o.T, o)
        cross.addmm_(o.T, e)
        norms.append(e.norm(dim=1))
    norms = torch.cat(norms)
    penalty = 0.001 * gram.trace() / d
    gram.diagonal().add_(penalty)
    return Alignment(torch.linalg.solve(gram, cross), embeddings, ids, norms, norms.mean())


@torch.no_grad()
def align_states(fit, x, identity=False):
    """Scale a mapped or untreated state to the mean input-row Euclidean norm."""
    z = x.float() if identity else x.float() @ fit.matrix
    return F.normalize(z, dim=1) * fit.mean_norm


@torch.no_grad()
def geometry(fit, x_matched, target_ids, row_chunk=128, vocab_chunk=4096):
    """Nearest input embeddings and position-specific cosine with a recipient target.

    Cosine and Euclidean searches are separate because input row norms vary.
    Distances are divided by the mean input-row norm for cross-model comparison.
    Geometry values are similarities/distances, never token probabilities.
    """
    names = ("cosine_id", "euclidean_id", "distance", "target_cosine", "cosine")
    result = {key: [] for key in names}
    targets = torch.as_tensor(target_ids, device=x_matched.device, dtype=torch.long)
    if targets.shape != (x_matched.shape[0],):
        raise ValueError("Supply one recipient target token ID per state")
    for offset in range(0, len(x_matched), row_chunk):
        z = x_matched[offset:offset + row_chunk].float()
        z_norm = z.norm(dim=1)
        cosine = torch.full_like(z_norm, -torch.inf)
        best_sq = torch.full_like(z_norm, torch.inf)
        cosine_id = torch.zeros(len(z), dtype=torch.long, device=z.device)
        euclidean_id = torch.zeros_like(cosine_id)
        for start in range(0, len(fit.vocab_ids), vocab_chunk):
            ids = fit.vocab_ids[start:start + vocab_chunk]
            norms = fit.vocab_norms[start:start + vocab_chunk]
            dot = z @ fit.embeddings.index_select(0, ids).float().T
            # Exclude zero rows from cosine matching; their angle is undefined.
            sim = dot / (z_norm.clamp_min(1e-12)[:, None] * norms.clamp_min(1e-12))
            sim.masked_fill_(norms[None, :] == 0, -torch.inf)
            similarity, loc = sim.max(dim=1)
            update = similarity > cosine
            cosine_id = torch.where(update, ids[loc], cosine_id)
            cosine = torch.maximum(cosine, similarity)
            squared = z_norm.square()[:, None] + norms.square() - 2.0 * dot
            distance, loc = squared.min(dim=1)
            update = distance < best_sq
            euclidean_id = torch.where(update, ids[loc], euclidean_id)
            best_sq = torch.minimum(best_sq, distance)
        target_rows = fit.embeddings.index_select(0, targets[offset:offset + len(z)]).float()
        values = (cosine_id, euclidean_id, best_sq.clamp_min(0).sqrt() / fit.mean_norm,
                  F.cosine_similarity(z, target_rows, dim=1), cosine)
        for key, value in zip(names, values):
            result[key].append(value)
    return {key: torch.cat(values) for key, values in result.items()}
