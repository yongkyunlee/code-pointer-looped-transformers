"""One-dimensional binary addition with the maze Transformer's block and readout."""

import copy

import torch
from torch import nn
import torch.nn.functional as F

from train import GridBlock, Net as MazeNet


class DigitBlock(GridBlock):
    """Each digit attends to itself and its immediate less-significant neighbor."""

    def __init__(self, width):
        super().__init__(width)
        # The maze block starts with a cost of one per cell of displacement.
        self.offset_bias = nn.Parameter(self.col_bias[:, 8:10].detach().clone())
        del self.row_bias
        del self.col_bias

    def forward(self, state, geometry):
        batch, length, width = state.shape
        qkv = self.qkv(self.norm1(state)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        offsets, forbidden = geometry
        bias = self.offset_bias[:, offsets].masked_fill(forbidden, float('-inf')).to(q.dtype)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        hidden = state + self.out(attention.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.ff(self.norm2(hidden))


class Net(MazeNet):
    """Use the maze model's native forward/read and alternating input recall."""

    def __init__(self, kind, width):
        nn.Module.__init__(self)
        self.kind = kind
        self.depth = 32 if kind == 'deep' else 8
        width = width // 2 if kind == 'narrow' else width
        self.embed = nn.Embedding(4, width)
        pair = [DigitBlock(width), DigitBlock(width)]
        nblocks = 2 if kind == 'tied' else self.depth
        self.blocks = nn.ModuleList([copy.deepcopy(pair[i % 2]) for i in range(nblocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.rel = {}

    def step(self, h, x, i, block_index=None):
        key = (x.device, x.shape[1])
        if key not in self.rel:
            pos = torch.arange(x.shape[1], device=x.device)
            delta = pos[:, None] - pos
            self.rel[key] = (delta.clamp(0, 1), (delta < 0) | (delta > 1))
        # MazeNet's execution order reinjects inputs before the first block of
        # each subsequent loop, including in an edited regular stack.
        block = i % 2 if self.kind == 'tied' else (i if block_index is None else block_index)
        return self.blocks[block](h + x if i and i % 2 == 0 else h, self.rel[key])
