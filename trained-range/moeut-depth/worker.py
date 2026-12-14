"""One checkpoint per T4. The main phase starts after both native gates."""
import itertools
import json
import math
import os
import random
import sys
import time
import traceback
from contextlib import contextmanager, ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from corpus import read_rows
from growth_measure import inject, norms, real_mask
from measure import batches, bits, identical, inputs
from moeut_loader import kernel_counter, restore
from prompts import MAX_NEW_TOKENS, PROMPTS, classify
from route_hooks import Trace
from spec import BLOCKS, MODELS, SEED, TOL, WINDOW, write_json

HERE = Path(__file__).resolve().parent
VISITS = (9, 13.5, 18, 36)
BOUNDARIES = sorted({*range(1, 37), 13.5})


@contextmanager
def schedule(ad, calls):
    original = ad.model.layers
    try:
        ad.model.layers = list(itertools.islice(itertools.cycle(ad.model.unique_layers), calls))
        yield
    finally:
        ad.model.layers = original


def readouts(ad, x, depths):
    """Apply the native head at exact boundaries of a shared prefix."""
    wanted = {int(d * ad.width): d for d in depths}
    result = {}
    count = 0

    def take(_, args, state):
        nonlocal count
        count += 1
        if count in wanted and count < max(wanted):
            result[wanted[count]] = ad.model.gen_output(state, None).transpose(0, 1)

    with schedule(ad, max(wanted)), ExitStack() as stack:
        for layer in ad.model.unique_layers:
            stack.callback(layer.register_forward_hook(take).remove)
        result[max(depths)] = ad.logits(x, require_finite=False)
    if count != max(wanted) or set(result) != set(depths):
        raise ValueError("Missing exit")
    return result


def validation(ad, stream, depths, extended):
    result = {d: [] for d in depths}
    for i in range(0, BLOCKS, 2):
        chunk = np.stack([stream[j * WINDOW:(j + 1) * WINDOW + 1] for j in (i, i + 1)])
        z = torch.as_tensor(chunk.astype(np.int64), device="cuda")
        x = z[:, :-1]
        scores = readouts(ad, x, depths) if extended else {9: ad.logits(x)}
        for d, logits in scores.items():
            nll = F.cross_entropy(logits.float().transpose(1, 2), z[:, 1:], reduction="none")
            bad = (~torch.isfinite(logits).all(-1) | ~torch.isfinite(nll)).sum(-1).tolist()
            totals = nll.double().sum(1).tolist()
            for misses, total in zip(bad, totals, strict=True):
                result[d].append(dict(bad=misses, nll_sum=None if misses else total))
        if i % 64 == 0:
            print("validation", i, "of", BLOCKS, depths, flush=True)
    return result


def gate(ad, name, raw, out, stream):
    pins = json.loads((HERE / "k1-logit-hashes.json").read_text())[name]
    checks = []
    for i, group in batches(read_rows(raw / "data/prompts.jsonl")):
        x = inputs(group)
        with kernel_counter() as calls:
            native = ad.logits(x)
        with Trace(ad):
            hooked = ad.logits(x)
        row = dict(start=i, native=bits(native), hooked=bits(hooked), calls=calls[0],
                   dtype=str(native.dtype), shape=list(native.shape))
        checks.append(row)
        write_json(out / "parity.json", checks)
        if (row["native"] != pins[i // 4] or not identical(hooked, native)
                or tuple(native.shape) != (4, 40, 8000) or native.dtype != torch.float16
                or not calls[0]):
            raise ValueError(f"K1 native logits differ on batch {i}")
    rows = validation(ad, stream, [9], False)[9]
    write_json(out / "native-validation.json", rows)
    nll = sum(r["nll_sum"] for r in rows) / (BLOCKS * WINDOW)
    if len(checks) != 25 or abs(nll - math.log(MODELS[name][2])) > TOL:
        raise ValueError(f"K1 gate failed: {nll}")
    write_json(out / "gate-ok.json", dict(nll=nll, timestamp=time.time()))


def greedy(ad, depth):
    # Right padding is causal. Index the last real position separately for each row.
    rows = []
    for group in [list(PROMPTS)[i:i+4] for i in range(0, len(PROMPTS), 4)]:
        prefix = [ad.tokenizer.encode(PROMPTS[k]["text"]) for k in group]
        tokens = [[] for _ in group]
        texts = [""] * len(group)
        stops = [""] * len(group)
        for step in range(MAX_NEW_TOKENS):
            ids = [p + tail for p, tail in zip(prefix, tokens)]
            last = [len(row) - 1 for row in ids]
            x = torch.tensor([row + [0] * (max(last) + 1 - len(row)) for row in ids], device="cuda")
            logits = ad.logits(x, require_finite=False)[range(len(group)), last]
            for j, (p, tail) in enumerate(zip(prefix, tokens)):
                if stops[j]:
                    continue
                if not torch.isfinite(logits[j]).all():
                    stops[j] = "nonfinite"
                    continue
                token = logits[j].argmax().item()
                tail.append(token)
                if token == ad.tokenizer.eos_id():
                    stops[j] = "eos"
                else:
                    texts[j] = ad.tokenizer.decode(tail)
                    if "\n" in texts[j]:
                        stops[j] = "newline"
                        texts[j] = texts[j].partition("\n")[0]
            if all(stops):
                break
        for k, p, tail, text, stop in zip(group, prefix, tokens, texts, stops):
            label = "nonfinite" if stop == "nonfinite" else classify(k, text)[0]
            rows.append(dict(id=k, depth=depth, input_ids=p, tokens=tail, text=text,
                             stop=stop or "limit", label=label))
    return rows


def routes(ad, group, filename):
    # Trace checks the visit and site order, and observes native top-k choices.
    captured = {site: [] for site in ("mlp", "v", "o")}

    def observe(p, r, site, route, _):
        ids = route.ids.to(torch.int16)
        valid = torch.isfinite(route.scores).all(-1) & torch.isfinite(route.weights).all(-1)
        captured[site].append(ids.masked_fill(~valid[..., None], -1).cpu().numpy())

    native_repeats = ad.repeats
    try:
        ad.repeats = 36
        with schedule(ad, ad.repeats * ad.width), Trace(ad, transform=observe, record=False) as trace:
            ad.logits(inputs(group), require_finite=False)
    finally:
        ad.repeats = native_repeats
    np.savez_compressed(filename, visits=trace.visits, docs=[r["doc"] for r in group],
                        **{site: np.stack(rows) for site, rows in captured.items()})


def growth(ad, group, offset, *, noop=False):
    ids = [ad.tokenizer.encode(r["text"]) for r in group]
    lengths = [len(x) for x in ids]
    x = torch.tensor([seq + [0] * (max(lengths) - len(seq)) for seq in ids], device="cuda")
    calls = {int(d * ad.width): d for d in BOUNDARIES}
    clean, distances = {}, {}
    state_norms = None
    carried_dtype = None

    def trajectory(moved):
        count = 0

        def boundary(_, args, y):
            nonlocal count, state_norms, carried_dtype
            count += 1
            if count not in calls:
                return
            depth = calls[count]
            if not moved:
                clean[depth] = y.detach().clone()
                return
            changed = y
            if depth == 1:
                if not identical(clean[depth], y):
                    raise ValueError("Paired trajectories disagree before injection")
                # Compute direction and scale in FP32, then measure the realized
                # difference in the carried dtype once it enters the next block.
                perturbed, _, _, state, _ = inject(y.float(), lengths,
                                                    [51000 + offset + j for j in range(len(group))])
                changed = y.clone() if noop else perturbed.to(y.dtype)
                state_norms = state.tolist()
                carried_dtype = str(y.dtype)
            dist = norms(changed.float() - clean[depth].float(), real_mask(y, lengths)).tolist()
            distances[depth] = [v if math.isfinite(v) else None for v in dist]
            if depth == 1:
                return changed

        with schedule(ad, 36 * ad.width), ExitStack() as stack:
            for layer in ad.model.unique_layers:
                stack.callback(layer.register_forward_hook(boundary).remove)
            ad.logits(x, require_finite=False)
        if count != 36 * ad.width:
            raise ValueError("Missing state boundary")

    trajectory(False)
    trajectory(True)
    if noop and any(v != 0 for values in distances.values() for v in values):
        raise ValueError("Zero nudge changed the trajectory")
    rows = []
    for j, row in enumerate(group):
        d1 = distances[1][j]
        if not noop and (d1 is None or abs(d1 / state_norms[j] - 0.001) > 1e-5):
            raise ValueError("Realized nudge outside tolerance")
        rows.append(dict(id=row["id"], seed=51000+offset+j, input_ids=ids[j], dtype=carried_dtype,
                         norm=state_norms[j], distances=[distances[d][j] for d in BOUNDARIES]))
    return rows


@torch.no_grad()
def run(phase, name, raw, cache):
    out = raw / name
    out.mkdir(exist_ok=True)
    started = time.time()
    try:
        assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(2)
        ad = restore(name, cache / f"C4_{name}.ckpt", cache / "tokenizer.model",
                     cache / "moeut_training_code")
        stream = np.load(raw / "data/validation.npy")
        if phase == "gate":
            gate(ad, name, raw, out, stream)
            return
        assert phase == "main" and all((raw / n / "gate-ok.json").is_file() for n in ("244M", "1040M"))
        prompts = read_rows(raw / "data/prompts.jsonl")
        x = inputs(prompts[:4])
        projected = readouts(ad, x, VISITS)
        checks = {}
        for d in VISITS:
            with schedule(ad, int(d * ad.width)):
                standalone = ad.logits(x, require_finite=False)
            checks[d] = dict(separate=bits(standalone), shared=bits(projected[d]))
            if not identical(standalone, projected[d]):
                raise ValueError(f"Different logits at shared exit {d}")
        write_json(out / "exit-checks.json", checks)
        for d in VISITS:
            with schedule(ad, int(d * ad.width)):
                write_json(out / f"answers-{d}.json", greedy(ad, d))
        probe = [dict(id="control", text="The red box holds a pear. It holds a")]
        write_json(out / "zero-nudge.json", growth(ad, probe, 900, noop=True))
        for i, group in batches(prompts):
            routes(ad, group, out / f"routes-{i:03d}.npz")
        bank = read_rows(HERE / "growth-prompts.jsonl")
        trajectory = []
        for i, group in batches(bank):
            trajectory.extend(growth(ad, group, i))
        write_json(out / "growth.json", trajectory)
        vals = validation(ad, stream, VISITS, True)
        write_json(out / "validation.json", vals)
        if vals[9] != json.loads((out / "native-validation.json").read_text()):
            raise ValueError("Native exit validation sums changed during extension")
    except Exception:
        (out / f"{phase}-failure.log").write_text(traceback.format_exc())
        raise
    finally:
        write_json(out / f"{phase}-time.json", dict(start=started, end=time.time(),
                   gpu=torch.cuda.get_device_name(), card=os.environ["CUDA_VISIBLE_DEVICES"],
                   peak_cuda_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
