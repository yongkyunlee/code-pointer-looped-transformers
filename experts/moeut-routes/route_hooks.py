"""Scoped native route observation and interventions. One Trace covers one forward."""

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch


@dataclass
class Route:
    scores: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


class Trace:
    """A transform(physical, repeat, site, route, gate) returns (IDs, weights) or None.

    Coordinates are zero-based. gate(ids) reads native gates for the current scores.
    state(pass_index, output) may observe or replace the post-layer residual.
    """

    def __init__(self, adapter, transform=None, state=None, record=True):
        self.adapter = adapter
        self.transform = transform
        self.state = state
        self.record = record
        self.visits = []
        self.routes = []
        self.stack = ExitStack()

    def __enter__(self):
        try:
            for physical, block in enumerate(self.adapter.model.unique_layers):
                self.install(physical, block)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, kind, value, tb):
        self.stack.close()
        if kind is None:
            self.check()

    def check(self):
        expected = [(p, r) for r in range(self.adapter.repeats) for p in range(self.adapter.width)]
        if self.visits != expected or any(set(row) != {"mlp", "v", "o"} for row in self.routes):
            raise ValueError(f"Incomplete or misordered trace: {self.visits}")

    def install(self, physical, block):
        mlp, att = block.pkm, block.self_attn
        if (
            mlp.activation_after_topk
            or mlp.selection_mode != "sigmoid"
            or att.selection_mode != "sigmoid"
            or set(att.selections) != {"v", "o"}
        ):
            raise ValueError("Unrecognized checkpoint router configuration")
        layer_visit = 0
        raw = None
        native_activation = mlp.sel_activation
        native_topk = mlp.topk
        native_get = att.get_sel

        def enter(module, args):
            nonlocal layer_visit
            layer_visit = len(self.visits) // self.adapter.width
            self.visits.append((physical, layer_visit))
            self.routes.append({})

        def observe(site, route, gate):
            if site in self.routes[-1]:
                raise ValueError(f"Duplicate route site {site}")
            self.routes[-1][site] = route if self.record else None
            if self.transform:
                return self.transform(physical, layer_visit, site, route, gate)

        def activation(scores, length):
            nonlocal raw
            raw = scores
            return native_activation(scores, length)

        def topk(activated, k):
            weights, ids = native_topk(activated, k)
            result = observe("mlp", Route(raw, ids, weights), lambda i: activated.gather(-1, i))
            return (result[1], result[0]) if result is not None else (weights, ids)

        def get_sel(t, w, name):
            from layers.cvmm import cvmm_prepare_sel2

            original = native_get(t, w, name)
            scores, weights, ids, _ = original
            result = observe(
                name, Route(scores, ids, weights), lambda i: scores.gather(-1, i).sigmoid()
            )
            if result is None:
                return original
            ids, weights = result
            offsets = torch.arange(att.get_n_copies(name), device=ids.device) * att.n_experts[name]
            packed = cvmm_prepare_sel2((ids + offsets[:, None]).flatten(-2), weights)
            return type(original)(scores, weights, ids, packed)

        def leave(module, args, output):
            if self.state:
                return self.state(len(self.visits) - 1, output)

        self.stack.callback(block.register_forward_pre_hook(enter).remove)
        self.stack.callback(block.register_forward_hook(leave).remove)
        for obj, name, fn in (
            (mlp, "sel_activation", activation),
            (mlp, "topk", topk),
            (att, "get_sel", get_sel),
        ):
            self.stack.enter_context(patch.object(obj, name, fn))


class Freeze:
    def __init__(self, mode, anchor, donor_positions=None):
        self.mode = mode
        self.anchor = anchor
        self.donor_positions = donor_positions
        self.saved = {}
        self.touched = 0

    def __call__(self, physical, repeat, site, route, gate):
        if repeat < self.anchor:
            return
        ids, weights = route.ids, route.weights
        key = physical, site
        if self.mode == "random":
            if repeat == self.anchor:
                donor = ids.roll(-1, 0)
                batch = torch.arange(len(ids), device=ids.device)[:, None]
                borrowed = donor[batch, self.donor_positions]
                return borrowed, gate(borrowed)
            return
        if repeat == self.anchor:
            self.saved[key] = ids, weights
        saved, old_weights = self.saved[key]
        if self.mode == "weights":
            return saved, old_weights
        if self.mode == "set":
            return saved, gate(saved)
        if self.mode != "noop":
            raise ValueError(self.mode)
        # Matching memberships may have different native slot orders. Preserve the
        # reduction order and recompute weights for just those matching positions.
        equal = (ids.sort().values == saved.sort().values).all(-1, keepdim=True)
        self.touched += equal.sum().item()
        return ids, torch.where(equal, gate(ids), weights)
