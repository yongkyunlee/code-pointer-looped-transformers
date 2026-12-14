"""Run the pilot first, then sequential paired training on the Mac CPU lane."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from model import Net, batch, fit_probe, predict, update
from task import OPS, SEEDS, datasets, draw, examples, record, schedule

RAW = Path("raw")
STEPS = 1800
BATCH = 32


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RAW.mkdir(exist_ok=True)


def env():
    hwkeys = ("hw.model", "machdep.cpu.brand_string", "hw.logicalcpu", "hw.memsize")
    hardware = {}
    for key in hwkeys:
        result = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        hardware[key] = result.stdout.strip() or result.stderr.strip()
    return dict(platform=platform.platform(), python=sys.version, executable=sys.executable,
                packages={p:metadata.version(p) for p in ("torch", "numpy", "matplotlib", "Pillow")},
                pytorch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                hardware=hardware, device="cpu", dtype="float32",
                ready=(Path.home()/".venvs/loop-mac/READY").read_text().splitlines(),
                repository="yongkyunlee/code-pointer", source_commit=git("rev-parse","HEAD"),
                source_sha256={f:sha(Path(f)) for f in ("task.py","model.py","run.py","measure.py")},
                preregistration_commit=git("log","-1","--format=%H","--","PREREGISTRATION.md"))


def stack_labels(text):
    stack, nodes = [], []
    for i, w in enumerate(text.split()):
        if w in OPS:
            stack.append((w, []))
        elif w == "]":
            op, children = stack.pop()
            vals = [v for v, _ in children]
            val = min(vals) if op == "[MIN" else max(vals) if op == "[MAX" else sum(vals) % 10
            height = max(h for _, h in children) + 1
            nodes.append((i, val, height))
            if stack:
                stack[-1][1].append((val, height))
        else:
            stack[-1][1].append((int(w), 0))
    assert not stack
    return nodes


def gate():
    started = time.monotonic()
    evidence = {"environment":env()}
    rng = random.Random(41001)
    pilot = examples(rng, 1, 12, range(7), set())
    while len({t.split()[0] for t in pilot}) < 3 or len({record(t)[1][-1][1] for t in pilot}) < 5:
        pilot = examples(rng, 1, 12, range(7), set())
    evidence["fixture"] = pilot
    trees = [draw(rng, d)[0] for d in range(1, 11) for _ in range(12)]
    evidence["oracle"] = [dict(expression=t, ok=record(t)[1] == stack_labels(t)) for t in trees]
    data = batch(pilot)
    models = {}
    for kind in ("looped", "regular"):
        torch.manual_seed(41002)
        models[kind] = Net(kind)
    evidence["common_initial"] = all(torch.equal(t, models["regular"].state_dict()[k])
                                     for k, t in models["looped"].state_dict().items())
    ids, end, _ = data
    with torch.no_grad():
        net = models["looped"]
        original = torch.stack(net.logits(ids, end, 12))
        padded = torch.stack(net.logits(F.pad(ids, (0, 7), value=14), end, 12))
        evidence["padding_max_difference"] = (original-padded).abs().max().item()
        evidence["exits"] = original.shape[0]
    calls = {}
    for k, net in models.items():
        order = []
        hooks = [layer.register_forward_hook(lambda *_, i=i: order.append(i)) for i, layer in enumerate(net.layers)]
        with torch.no_grad():
            net.logits(ids, end, 12)
        for hook in hooks:
            hook.remove()
        calls[k] = order
    evidence["layer_calls"] = calls
    y = torch.arange(10).repeat(5)
    features = F.one_hot(y, 10)
    evidence["probe_check_correct"] = int((predict(fit_probe(features, y), features) == y).sum())
    evidence["fits"] = {}
    for kind, net in models.items():
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        losses = [update(net, opt, data, 6)[0] for _ in range(120)]
        with torch.no_grad():
            pred = net.logits(ids, end, 6)[-1].argmax(1)
        evidence["fits"][kind] = dict(loss=losses, prediction=pred.tolist(), target=data[2].tolist(),
                                      correct=int((pred == data[2]).sum()))
    evidence["passed"] = (all(t["ok"] for t in evidence["oracle"]) and evidence["common_initial"]
                          and evidence["padding_max_difference"] <= 1e-5 and evidence["exits"] == 12
                          and calls == {"looped":[0,1]*12,"regular":list(range(8))}
                          and evidence["probe_check_correct"] == 50 and all(
                              f["correct"] >= 11 and all(map(math.isfinite, f["loss"]))
                              for f in evidence["fits"].values()))
    evidence.update(elapsed_seconds=time.monotonic()-started, peak_rss_bytes=rss())
    save(RAW/"gate.json",evidence)
    print("gate", evidence["passed"], {k:v["correct"] for k,v in evidence["fits"].items()}, flush=True)
    return evidence["passed"]


def train(seed, kind, source_commit):
    fitdir = RAW/str(seed)/kind
    fitdir.mkdir(exist_ok=True,parents=True)
    receipt = fitdir/"fit.json"
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert r["source_commit"] == source_commit and r["weight_sha256"] == sha(fitdir/"weights.pt")
        assert r["log_sha256"] == sha(fitdir/"steps.csv")
        return
    started = time.monotonic()
    torch.manual_seed(seed)
    net = Net(kind)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    rng = random.Random(seed + 10000)
    depths = schedule(rng, range(1, 5))
    exits = schedule(random.Random(seed + 20000), range(1, 7))
    stream = hashlib.sha256()
    with (fitdir/"steps.csv").open("w") as f:
        log = csv.writer(f)
        log.writerow(("step","depth","loops_or_groups","batch_sha256","loss","gradient_norm","lr"))
        for step in range(STEPS):
            depth = next(depths)
            texts = examples(rng, depth, BATCH, range(7))
            payload = ("\n".join(texts)+"\n").encode()
            stream.update(payload)
            loops = next(exits) if kind == "looped" else 4
            lr = .0001 + .0009 * (1 + math.cos(math.pi * step / (STEPS-1))) / 2
            optimizer.param_groups[0]["lr"] = lr
            loss, grad = update(net, optimizer, batch(texts), loops)
            log.writerow((step+1, depth, loops, hashlib.sha256(payload).hexdigest(), loss, grad, lr))
            if (step+1) % 300 == 0:
                f.flush()
                print(seed, kind, step+1, round(loss,3), round(time.monotonic()-started,1), flush=True)
    path = fitdir/"weights.pt"
    torch.save(dict(kind=kind, seed=seed, source_commit=source_commit, state=net.state_dict()), path)
    result = dict(seed=seed, kind=kind, parameters=sum(p.numel() for p in net.parameters()),
                  source_commit=source_commit, updates=STEPS, data_sha256=stream.hexdigest(),
                  weight_sha256=sha(path), log_sha256=sha(fitdir/"steps.csv"),
                  peak_process_rss_bytes=rss(), elapsed_seconds=time.monotonic()-started)
    save(receipt, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["gate","train","measure"])
    args = parser.parse_args()
    setup()
    if args.phase == "gate":
        if (RAW/"gate.json").exists():
            raise SystemExit("Gate receipt already exists")
        raise SystemExit(0 if gate() else 1)
    g = json.loads((RAW/"gate.json").read_text())
    assert g["passed"]
    for f, digest in g["environment"]["source_sha256"].items():
        assert sha(Path(f)) == digest, f
    revision = g["environment"]["source_commit"]
    if args.phase == "train":
        for seed in SEEDS:
            for kind in ("looped","regular"):
                train(seed, kind, revision)
    else:
        from measure import measure
        measure()


if __name__ == "__main__":
    main()

