"""M6 offline MPS worker. Every invocation starts with one fresh frozen checkpoint."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import sys
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from data import DEPTHS, MODELS, RAW, ROOT, SEEDS, SPECS, batches, dump, load_rows, sha
from m0_sibling import Adapter, MODELS as SCHEDULE, _model


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 16, bias=False)
        self.b = nn.Linear(16, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.a.to(base.weight)
        self.b.to(base.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x)) * 2.0


def attach(model, regular, seed):
    torch.manual_seed(seed)
    targets = ("self_attn.o_proj", "mlp.down_proj") if regular else ("attn.proj", "mlp.proj")
    layers = [(n, mod) for n, mod in model.named_modules() if n.endswith(targets)]
    assert len(layers) == (32 if regular else 28)
    for name, base in layers:
        model.set_submodule(name, LoRA(base))
    params = [v for v in model.parameters() if v.requires_grad]
    assert len(params) == 2 * len(layers)
    return params


class Meter:
    def __init__(self):
        self.metal = self.rss = 0
        self.proc = psutil.Process()
        self.done = threading.Event()

    def sample(self):
        self.metal = max(self.metal, torch.mps.driver_allocated_memory())
        self.rss = max(self.rss, self.proc.memory_info().rss)

    def loop(self):
        while not self.done.wait(0.04):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        torch.mps.synchronize()
        self.done.set()
        self.thread.join()
        self.sample()
        self.record = dict(wall_seconds=time.perf_counter()-self.start, sampled_metal_bytes=self.metal,
                           sampled_rss_bytes=self.rss, process_highwater_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs(ad, rows):
    ids = torch.tensor([r["ids"] for r in rows], device="mps")
    state = ad._state(ids, [r["state_seed"] for r in rows])
    return ids, state


def sweep(ad, ids, state, depths):
    if ad.spec["kind"] == "regular":
        return ad._regular(ids, set(depths))
    return ad._recurrent(ids, set(depths), state)


def one(ad, ids, state, depth):
    return next(sweep(ad, ids, state, [depth]))[1]


def gate(ad, name):
    rows = load_rows("pilot")[:4]
    ids, state = inputs(ad, rows)
    base = {}
    checks = {}
    native_depth = SPECS[name]["native_depth"]
    train_depth = 1 if name == "regular" else 4
    with torch.no_grad():
        for depth in sorted({native_depth, 4}):
            x = one(ad, ids, state, depth)
            ref = ad._native(ad.model, ids, state, depth)
            err = float((x-ref).abs().max() / ref.abs().max().clamp_min(1))
            checks[str(depth)] = dict(error=err, top=x.argmax(-1).tolist(), native_top=ref.argmax(-1).tolist(),
                                      finite=bool(torch.isfinite(x).all() & torch.isfinite(ref).all()))
            base[depth] = x
    torch.mps.empty_cache()
    params = attach(ad.model, name == "regular", SEEDS[0])
    with torch.no_grad():
        identical = all(torch.equal(one(ad, ids, state, d), v) for d,v in base.items())
    before = base[train_depth]
    last = ad.model.model.layers[11] if name == "regular" else ad.model.transformer.core_block[-1]
    visits = []
    def record(module, args, out):
        visits.append(out)
        out.retain_grad()
    hook = last.register_forward_hook(record)
    logits = one(ad, ids, state, train_depth)
    hook.remove()
    gold = torch.tensor([r["gold"] for r in rows], device="mps")
    F.cross_entropy(logits, gold).backward()
    norms = [float(x.grad.norm()) if x.grad is not None else 0.0 for x in visits]
    grad = float(nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0, foreach=False)
    opt.step()
    with torch.no_grad():
        after = one(ad, ids, state, train_depth)
        changed = float((after-before).abs().max())
    frozen = all(not p.requires_grad and p.grad is None for n,p in ad.model.named_parameters()
                 if not n.endswith((".a.weight",".b.weight")))
    passed = all(c["finite"] and c["top"] == c["native_top"] and c["error"] < 0.001 for c in checks.values())
    passed = passed and identical and frozen and len(norms)==train_depth and all(0<v<float("inf") for v in [*norms,grad,changed])
    return dict(passed=passed, native=checks, zero_adapter_exact=identical, frozen=frozen, visit_grad_norms=norms,
                adapter_grad_norm=grad, max_logit_change=changed, trainable=sum(p.numel() for p in params))


def evaluate(ad, tag):
    panel = load_rows("test")
    with (RAW / f"{tag}-predictions.jsonl.tmp").open("w") as out, torch.inference_mode():
        for start in range(0, len(panel), 8):
            rows = panel[start:start+8]
            ids, state = inputs(ad, rows)
            preds = {}
            for depth, logits in sweep(ad, ids, state, DEPTHS):
                if not torch.isfinite(logits).all():
                    raise ArithmeticError(f"Nonfinite logits at {tag}, {start}, {depth}")
                preds[depth] = logits.argmax(-1).tolist()
            for i,r in enumerate(rows):
                out.write(json.dumps(dict(id=r["id"], gold=r["gold"], top=[preds[d][i] for d in DEPTHS]))+"\n")
    (RAW / f"{tag}-predictions.jsonl.tmp").replace(RAW / f"{tag}-predictions.jsonl")


def train(ad, name, seed, tag):
    params = attach(ad.model, name == "regular", seed)
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0, foreach=False)
    depth = 1 if name == "regular" else 4
    with (RAW / f"{tag}-steps.jsonl").open("w") as out, Meter() as meter:
        for step, rows in enumerate(batches(load_rows("train"), seed), 1):
            torch.mps.synchronize()
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            losses = []
            for i in (0, 4):
                micro = rows[i:i+4]
                ids, state = inputs(ad, micro)
                logits = one(ad, ids, state, depth)
                gold = torch.tensor([r["gold"] for r in micro], device="mps")
                loss = F.cross_entropy(logits,gold)
                (loss / 2).backward()
                losses.append(loss.detach())
            norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            torch.mps.synchronize()
            elapsed = time.perf_counter()-start
            row = dict(step=step, ids=[r["id"] for r in rows], loss=float(torch.stack(losses).mean()),
                       grad_norm=float(norm), seconds=elapsed)
            out.write(json.dumps(row, allow_nan=False)+"\n")
            out.flush()
            if step == 1 or step % 16 == 0:
                print(tag, step, round(row["loss"],3), round(elapsed,3), flush=True)
    from safetensors.torch import save_file
    directory = ROOT / "adapters"
    directory.mkdir(exist_ok=True)
    path = directory / f"{tag}.safetensors"
    save_file({n:p.detach().cpu().contiguous() for n,p in ad.model.named_parameters() if p.requires_grad},
              str(path), metadata={"checkpoint":SPECS[name]["revision"],"seed":str(seed),"rank":"16","alpha":"32"})
    opt.zero_grad(set_to_none=True)
    del opt
    torch.mps.empty_cache()
    return dict(**meter.record, adapter_file=path.name, adapter_sha256=sha(path), trainable=sum(p.numel() for p in params))


def run(stage, name, seed):
    tag = f"{stage}-{name}" + (f"-{seed}" if stage=="trained" else "")
    assert SCHEDULE[name]["sha"] == SPECS[name]["revision"] and SCHEDULE[name]["repo"] == SPECS[name]["repo"]
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available()
    result = dict(tag=tag, stage=stage, name=name, seed=seed if stage=="trained" else None,
                  dtype="float32", weights=SPECS[name], machine=platform.platform(), python=sys.version,
                  packages={p:importlib.metadata.version(p) for p in ("torch","transformers","tokenizers","psutil","numpy","matplotlib","safetensors","accelerate")},
                  sources={p:sha(ROOT/p) for p in ("worker.py","m0_sibling.py","data.py","PREREGISTRATION.md","models.json")})
    print("Starting",tag,flush=True)
    with Meter() as total, sdpa_kernel(SDPBackend.MATH):
        model = _model(SCHEDULE[name], "mps", torch.float32)
        ad = Adapter(SCHEDULE[name], model, None, "mps")
        if stage == "gate":
            result["gate"] = gate(ad, name)
        else:
            if stage == "trained":
                result["training"] = train(ad, name, seed, tag)
            with Meter() as ev:
                evaluate(ad, tag)
            result["evaluation"] = ev.record
    result["worker"] = total.record
    dump(RAW / f"{tag}.json",result)
    print("Finished", tag, result.get("gate",{}), total.record,flush=True)
    return stage != "gate" or result["gate"]["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("gate","zero","trained"))
    p.add_argument("name", choices=MODELS)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    a = p.parse_args()
    sys.exit(0 if run(a.stage,a.name,a.seed) else 2)
