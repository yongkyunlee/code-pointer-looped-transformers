"""Small causal Transformers and the registered linear decoder."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from task import PAD, VOCAB, record


def batch(texts):
    rows = [record(text) for text in texts]
    end = torch.tensor([len(tokens) - 1 for tokens, _ in rows])
    width = int(end.max()) + 1
    ids = torch.tensor([tokens + [PAD] * (width - len(tokens)) for tokens, _ in rows])
    target = torch.tensor([nodes[-1][1] for _, nodes in rows])
    return ids, end, target


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(48)
        self.qkv = nn.Linear(48, 144)
        self.out = nn.Linear(48, 48)
        self.norm2 = nn.LayerNorm(48)
        self.ff = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 48))

    def forward(self, x, cos, sin):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, 4, 12).permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, 48))
        return x + self.ff(self.norm2(x))


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(len(VOCAB), 48)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, 10)
        self.layers = nn.ModuleList([Layer() for _ in range(2 if kind == "looped" else 8)])
        angle = torch.outer(torch.arange(96), 10000 ** (-torch.arange(6) / 6))
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def states(self, ids, loops):
        embed = self.embed(ids)
        x = embed
        n = ids.shape[1]
        for i in range(loops if self.kind == "looped" else 4):
            if i:
                x = x + embed
            j = 0 if self.kind == "looped" else 2 * i
            x = self.layers[j](x, self.cos[:n], self.sin[:n])
            x = self.layers[j + 1](x, self.cos[:n], self.sin[:n])
            if self.kind == "looped" or i == 3:
                yield x

    def logits(self, ids, end, loops):
        idx = torch.arange(len(ids))
        return [self.head(self.norm(x[idx, end])) for x in self.states(ids, loops)]


def update(model, optimizer, data, loops):
    ids, end, target = data
    logits = model.logits(ids, end, loops)
    loss = F.cross_entropy(torch.stack(logits).flatten(0, 1), target.repeat(len(logits)))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), norm.item()


def fit_probe(x, y):
    x = x.double()
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-8)
    z = (x - mean) / scale
    targets = F.one_hot(y, 10).double()
    bias = targets.mean(0)
    penalty = .001 * len(z) * torch.eye(z.shape[1], dtype=z.dtype)
    weights = torch.linalg.solve(z.T @ z + penalty, z.T @ (targets - bias))
    return mean, scale, weights, bias


def predict(probe, x):
    mean, scale, weights, bias = probe
    return (((x.double() - mean) / scale) @ weights + bias).argmax(-1)

