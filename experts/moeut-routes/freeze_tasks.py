"""Evaluate clean eligibility before attempting route freezes."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from corpus import read_rows, task_rows
from measure import array, batches, bits
from route_hooks import Freeze, Trace
from spec import MODES, SEED, write_json


def batch_inputs(group):
    width = 64  # Right padding is outside every scored causal prefix.
    if any(len(ids) - 1 > width for ids, _ in group):
        raise ValueError("Task exceeds preregistered context buffer")
    x = torch.tensor([ids[:-1] + [0] * (width - len(ids) + 1) for ids, _ in group], device="cuda")
    return x


def score(logits, group):
    rows = []
    for y, (ids, offset) in zip(logits, group):
        scores = y[offset - 1 : len(ids) - 1].float()
        target = torch.tensor(ids[offset:], device=y.device)
        valid = array(scores.isfinite().all(-1)).tolist()
        tops = array(scores.argmax(-1)).tolist()
        nll = array(F.cross_entropy(scores, target, reduction="none")).tolist()
        rows.append(dict(ids=ids, start=offset,
                         top=[v if ok else None for v, ok in zip(tops, valid)],
                         nll=[v if ok else None for v, ok in zip(nll, valid)]))
    return rows


def accuracy(rows, task):
    correct = [[a == b for a, b in zip(row["top"], row["ids"][row["start"] :])] for row in rows]
    if task == "text":
        return sum(map(sum, correct)) / sum(map(len, correct))
    return sum(map(all, correct)) / len(correct)


@torch.no_grad()
def run(adapter, data, out):
    tasks = task_rows(adapter.tokenizer, read_rows(data / "prompts.jsonl"))
    clean, hashes = {}, {}
    for task, items in tasks.items():
        clean[task], hashes[task] = [], []
        for i, group in batches(items, 8):
            logits = adapter.logits(batch_inputs(group))
            hashes[task].append(bits(logits))
            clean[task].extend(score(logits, group))
    write_json(out / "eligibility.json", clean)
    eligible = [t for t, rows in clean.items() if accuracy(rows, t) >= 0.60]
    if len(eligible) < 2:
        return
    with (out / "freeze.jsonl").open("w") as stream:
        for mode in MODES:  # all no-op checks finish before an active intervention
            for task in eligible:
                for repeat in range(adapter.repeats):
                    for i, group in batches(tasks[task], 8):
                        x = batch_inputs(group)
                        donors = None
                        if mode == "random":
                            rng = np.random.default_rng(SEED + repeat * 1000 + i)
                            limits = [offset for ids, offset in group[1:] + group[:1]]
                            donors = torch.tensor(
                                np.stack(
                                    [rng.integers(limit, size=x.shape[1]) for limit in limits]
                                ),
                                device=x.device,
                            )
                        intervention = Freeze(mode, repeat, donors)
                        with Trace(adapter, transform=intervention, record=False):
                            logits = adapter.logits(x, require_finite=(mode == "noop"))
                        observed = bits(logits)
                        expected = hashes[task][i // 8]
                        row = dict(
                            mode=mode,
                            task=task,
                            repeat=repeat,
                            start=i,
                            touched=intervention.touched,
                            native_sha256=expected,
                            logit_sha256=observed,
                            rows=score(logits, group),
                            nonfinite_positions=array((~logits.isfinite().all(-1)).nonzero()).tolist(),
                        )
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        if mode == "noop" and (observed != expected or not intervention.touched):
                            write_json(
                                out / "noop-failed.json", dict(task=task, repeat=repeat, start=i)
                            )
                            return
