"""GPU measurements; files contain per-item observations for the offline audit."""

import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F

from corpus import read_rows
from moeut_loader import kernel_counter
from route_hooks import Trace
from spec import BLOCKS, SCALES, SEED, WINDOW, write_json


def array(t):
    return t.detach().cpu().numpy()


def batches(rows, size=4):
    for i in range(0, len(rows), size):
        yield i, rows[i : i + size]


def inputs(rows):
    return torch.tensor([r["ids"][:40] for r in rows], dtype=torch.long, device="cuda")


def bits(t):
    return hashlib.sha256(array(t.contiguous()).tobytes()).hexdigest()


def identical(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def gate(adapter, data, out):
    from math import log

    from spec import MODELS, TOL

    ref = read_rows(data / "prompts.jsonl")
    checks = []
    for i, group in batches(ref):
        x = inputs(group)
        with kernel_counter() as calls:
            clean = adapter.logits(x)
        with Trace(adapter) as trace:
            hooked = adapter.logits(x)
        row = dict(
            start=i,
            visits=trace.visits,
            sites=[sorted(r) for r in trace.routes],
            native_sha256=bits(clean),
            hooked_sha256=bits(hooked),
            calls=calls[0],
            dtype=str(clean.dtype),
            shape=list(clean.shape),
        )
        checks.append(row)
        write_json(out / "parity.json", checks)
        if not calls[0] or not identical(clean, hooked):
            raise ValueError("Triton or hook parity gate failed")
        np.savez_compressed(out / f"reference-{i:03d}.npz", ids=array(x), logits=array(clean))
    stream = np.load(data / "validation.npy", mmap_mode="r")
    losses = []
    # No recurrent context across windows in these checkpoints. Score identical
    # released windows in batches of two to fit all three models on a T4.
    for start in range(0, BLOCKS, 2):
        chunk = np.stack([stream[i * WINDOW : (i + 1) * WINDOW + 1] for i in (start, start + 1)])
        z = torch.tensor(chunk.astype(np.int64), device="cuda")
        y = adapter.logits(z[:, :-1])
        nll = F.cross_entropy(y.float().transpose(1, 2), z[:, 1:], reduction="none")
        losses.extend(array(nll.double().sum(1)).tolist())
        if len(losses) % 64 == 0:
            write_json(out / "validation.json", losses)
    write_json(out / "validation.json", losses)
    measured = sum(losses) / (BLOCKS * WINDOW)
    if abs(measured - log(MODELS[out.name][2])) > TOL:
        raise ValueError(f"Validation NLL {measured} outside tolerance")


class Translator(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.down = torch.nn.Linear(dim, 16, bias=False)
        self.up = torch.nn.Linear(16, dim)
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)

    def forward(self, state):
        return state.float() + self.up(self.down(state.float()))


def states(adapter, x):
    saved = []
    # No route hooks needed to train the diagnostic.
    handles = [
        adapter.model.unique_layers[-1].register_forward_hook(
            lambda mod, args, y: saved.append(y.detach())
        )
    ]
    try:
        final = adapter.logits(x)
    finally:
        for h in handles:
            h.remove()
    return saved, final


def project(adapter, state):
    with torch.autocast("cuda", dtype=torch.float16):
        return adapter.model.gen_output(state, None).transpose(0, 1)


def fit_lenses(adapter, data, out):
    # State dimension can differ from the unembedding dimension.
    dim = adapter.model.unique_layers[0].pkm.k_vec_dim
    lenses = torch.nn.ModuleList([Translator(dim) for _ in range(adapter.repeats - 1)]).cuda()
    optimizer = torch.optim.AdamW(lenses.parameters(), lr=0.001)
    fit = read_rows(data / "fit.jsonl")

    def loss(y, target):
        return F.kl_div(y.float().log_softmax(-1), target, reduction="sum") / target[..., 0].numel()

    for epoch in range(2):
        for _, group in batches(fit):
            saved, final = states(adapter, inputs(group))
            target = final.float().softmax(-1)
            optimizer.zero_grad()
            for layer, state in zip(lenses, saved):
                kl = loss(project(adapter, layer(state)), target)
                if not kl.isfinite():
                    write_json(out / "lens.json", {"status": "nonfinite"})
                    return None
                kl.backward()
            optimizer.step()
    checks = []
    with torch.no_grad():
        for i, group in batches(read_rows(data / "lens-check.jsonl")):
            saved, final = states(adapter, inputs(group))
            target = final.float().softmax(-1)
            for j, (layer, state) in enumerate(zip(lenses, saved)):
                base = loss(project(adapter, state), target).item()
                tuned = loss(project(adapter, layer(state)), target).item()
                if not np.isfinite([base, tuned]).all():
                    write_json(out / "lens.json", {"status": "nonfinite"})
                    return None
                checks.append(dict(start=i, repeat=j, identity=base, tuned=tuned))
    write_json(out / "lens.json", {"status": "fitted", "checks": checks})
    torch.save(lenses.state_dict(), out / "translators.pt")
    return lenses


def route_arrays(trace):
    result = {}
    for site in ("mlp", "v", "o"):
        for field in ("ids", "scores", "weights"):
            tensor = torch.stack([getattr(v[site], field) for v in trace.routes])
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Nonfinite {site} {field}")
            result[f"{site}_{field}"] = array(tensor.short() if field == "ids" else tensor)
        scores = torch.stack([v[site].scores.float() for v in trace.routes])
        k = trace.routes[0][site].ids.shape[-1]
        boundary = scores.topk(k + 1).values
        result[f"{site}_margin"] = array(boundary[..., -2] - boundary[..., -1])
    return result


@torch.no_grad()
def itinerary(adapter, group, x, lengths, lenses, dest):
    saved = []

    def collect(i, y):
        if (i + 1) % adapter.width == 0:
            saved.append(y)

    with Trace(adapter, state=collect) as trace:
        y = adapter.logits(x)
    output = route_arrays(trace)
    final_top = y.argmax(-1)
    for name in ("identity", "tuned"):
        if name == "tuned" and lenses is None:
            continue
        tops = []
        for j, state in enumerate(saved[:-1]):
            readout = lenses[j](state) if name == "tuned" else state
            projected = project(adapter, readout)
            if not projected.isfinite().all():
                raise FloatingPointError("Nonfinite lens projection")
            tops.append(projected.argmax(-1))
        output[name] = array(torch.stack(tops + [final_top]).short())
    np.savez_compressed(
        dest,
        **output,
        inputs=array(x),
        lengths=lengths,
        docs=[r["doc"] for r in group],
        visits=trace.visits,
    )
    return trace, final_top


def route_changes(clean, other):
    result = {}
    for site in ("mlp", "v", "o"):
        flags, margins = [], []
        for before, after in zip(clean.routes, other.routes):
            ref, cur = before[site], after[site]
            flags.append((ref.ids.sort().values != cur.ids.sort().values).any(-1))
            if not torch.isfinite(cur.scores).all():
                raise FloatingPointError("Nonfinite routing score")
            k = cur.ids.size(-1)
            s = cur.scores.float().topk(k + 1).values
            margins.append(s[..., -2] - s[..., -1])
        result[site + "_change"] = array(torch.stack(flags))
        result[site + "_margin"] = array(torch.stack(margins))
    return result


@torch.no_grad()
def r1_r4(adapter, data, out, lenses):
    prompts = read_rows(data / "prompts.jsonl")
    for i, group in batches(prompts):
        x = inputs(group)
        clean, final = itinerary(
            adapter, group, x, [40] * len(group), lenses, out / f"clean-{i:03d}.npz"
        )
        shuffled = []
        for r in group:
            words = r["text"].split()
            random.Random(SEED + r["doc"]).shuffle(words)
            shuffled.append(adapter.tokenizer.encode(" ".join(words))[:40])
        lens = [len(ids) for ids in shuffled]
        sx = torch.tensor([ids + [0] * (40 - len(ids)) for ids in shuffled], device="cuda")
        itinerary(adapter, group, sx, lens, lenses, out / f"shuffle-{i:03d}.npz")
        for scale in SCALES:
            magnitudes = []

            def inject(layer, y):
                if layer != 0:
                    return
                h = y[:, 7].float()
                directions = []
                for row in group:
                    rng = torch.Generator(device="cpu").manual_seed(SEED + row["doc"])
                    directions.append(torch.randn(h.size(-1), generator=rng))
                d = F.normalize(torch.stack(directions).to(h.device), dim=-1)
                changed = y.clone()
                changed[:, 7] = (h + float(scale) * h.norm(dim=-1, keepdim=True) * d).to(y.dtype)
                magnitudes.extend(array((changed[:, 7].float() - h).norm(dim=-1) / h.norm(dim=-1)))
                return changed

            with Trace(adapter, state=inject) as nudged:
                new = adapter.logits(x)
            record = route_changes(clean, nudged)
            if any(
                record[s + "_change"][:, :, :7].any() or record[s + "_change"][0].any()
                for s in ("mlp", "v", "o")
            ):
                raise ValueError("A route changed before the intervention could reach it")
            np.savez_compressed(
                out / f"nudge-{scale}-{i:03d}.npz",
                **record,
                clean_answer=array(final[:, -1]),
                answer=array(new[:, -1].argmax(-1)),
                realized=magnitudes,
            )
