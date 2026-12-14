"""Operate on one logical output-row slice and verify its executed use count."""
from contextlib import contextmanager
import torch

TYPES = ("q", "k", "v", "o", "up", "gate", "down")
SMALL = tuple(t for t in TYPES if t != "gate")
LEVELS = (.001, .003, .01, .03, .1, .3)
SEEDS = tuple(range(7101, 7106))


def target(block, key, matrix):
    if key == "regular":
        layer = block.self_attn if matrix in ("q", "k", "v", "o") else block.mlp
        return getattr(layer, matrix + "_proj"), slice(None)
    if key == "llama4":
        if matrix in ("q", "k", "v"):
            chunks = block.attn.chunks
            i = ("q", "k", "v").index(matrix)
            return block.attn.Wqkv, slice(sum(chunks[:i]), sum(chunks[:i+1]))
        if matrix in ("up", "gate"):
            n = block.mlp.fc.out_features // 2
            return block.mlp.fc, slice(0, n) if matrix == "gate" else slice(n, 2*n)
        return (block.attn.proj if matrix == "o" else block.mlp.proj), slice(None)
    if matrix in ("q", "k", "v"):
        n = block.qkv.out_features // 3
        i = ("q", "k", "v").index(matrix)
        return block.qkv, slice(i*n, (i+1)*n)
    return {"o": block.out, "up": block.ff[0], "down": block.ff[2]}[matrix], slice(None)


class Damage:
    def __init__(self, panel, matrix, group, seed):
        self.group = group
        self.visits = panel.visits
        self.layers = []
        count = 6 if group == "six" else 1
        for i, block in enumerate(panel.blocks[:count]):
            module, rows = target(block, panel.key, matrix)
            clean = module.weight.detach()[rows].cpu().float()
            norm = clean.norm()
            if seed:
                gen = torch.Generator().manual_seed(seed + 100_000 * TYPES.index(matrix) + 10_000 * i)
                delta = torch.randn(clean.shape, generator=gen)
                delta *= norm / delta.norm()
            else:
                scale = clean.abs().amax(1, keepdim=True) / 7
                delta = ((clean / scale.masked_fill(scale == 0, 1)).round().clamp(-7, 7) * scale) - clean
            self.layers.append((module, rows, clean, norm, delta))

    @contextmanager
    def apply(self, fraction):
        originals, hooks, errors = [], [], []
        counter = {"calls": 0, "uses": 0}
        try:
            for module, rows, clean, norm, delta in self.layers:
                original = module.weight
                changed = torch.nn.Parameter(original.detach().clone(), requires_grad=False)
                quantized = (clean + delta * fraction).to(original.dtype)
                errors.append(float((quantized.float() - clean).norm() / norm))
                changed[rows].copy_(quantized)
                originals.append((module, original))
                def switch(layer, args, base=original, alt=changed):
                    first = counter["calls"] % self.visits == 0
                    use = self.group != "first" or first
                    layer.weight = alt if use else base
                    counter["calls"] += 1
                    counter["uses"] += int(use)
                hooks.append(module.register_forward_pre_hook(switch))
            yield errors, counter
        finally:
            for hook in hooks:
                hook.remove()
            for module, original in originals:
                module.weight = original

