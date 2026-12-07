"""A5 worker: one forced call per item, scored by depth, computation amount and arm.

Usage: python worker.py OUT MODEL [--limit N] [--deadline UNIX] [--device cuda:0] [--budgets chain=H,ops=H] [--outer]
Items run in the outer loop and depths, arms and k in the inner loops, so a stopped run keeps paired cells.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from a5env import CHAIN_HS, OPS_KS, chain_item, chain_prefix, ops_item, ops_prefix
from ae_worker import Out, Prefixes, call_toks, validate
from engine import SPECS, Model

DEPTHS = {"ouro14": (1, 2, 3, 4), "ouro26": (1, 2, 3, 4), "r4": (1, 2, 4, 8), "regular": (1,), "qwen": (1,)}
CHAIN_PER_H = 128            # seeds 10000*h + k; k < 64 match A2's m = 0 episodes in agent-episodes
OPS_ITEMS = 160              # seeds 70000 + i; each item is shown with all four tasks
ARMS = (("hidden", False), ("written", True))


def decide(M, pre, depth, item, record):
    sess, rest = pre.start(depth, item["prompt"])
    sess.feed(M.encode(rest), want_loops=record)
    idx, info = sess.choose([call_toks(M, t) for t, _ in item["cands"]], record_loops=record)
    pick = item["cands"][idx][1]
    return pick, info, sess.len


def run(M, out, part, n, deadline, outer=False):
    """Items outermost by default. With outer, one (depth, arm) at a time, native depth first, holding a single
    cached prefix: Ouro-2.6B ran out of T4 memory caching eight ops prefixes at once."""
    pre = Prefixes(M)
    if part == "chain":
        pre.texts = [chain_prefix(True), chain_prefix(False)]
        cells = [(h, 10000 * h) for h in CHAIN_HS]
    else:
        pre.texts = [ops_prefix(True), ops_prefix(False)]
        cells = [(k, 70000) for k in OPS_KS]
    depths = DEPTHS[M.name]
    if outer:
        depths = sorted(depths, key=lambda d: d != M.spec["native"])
        groups = [([d], [a]) for d in depths for a in ARMS]
    else:
        groups = [(depths, ARMS)]
    for gd, ga in groups:
        if outer:
            pre.cache.clear()
            if M.device.type == "cuda":
                torch.cuda.empty_cache()
        for i in range(n):
            if time.time() > deadline:
                out.write(kind="stopped", exp=part, at=i, depths=gd, arms=[a for a, _ in ga])
                return
            for depth in gd:
                record = M.kind == "ouro" and depth == M.spec["native"]
                for arm, written in ga:
                    for level, base in cells:
                        item = (chain_item(level, base + i, written) if part == "chain"
                                else ops_item(base + i, level, written))
                        pick, info, plen = decide(M, pre, depth, item, record)
                        lure = next((name for name, c in item["lures"].items() if tuple(c) == tuple(pick)), None)
                        out.write(exp=part, kind="point", model=M.name, depth=depth, arm=arm, level=level,
                                  item=i, seed=base + i, pick=list(pick), gold=list(item["gold"]),
                                  correct=tuple(pick) == tuple(item["gold"]), lure=lure, ncand=len(item["cands"]),
                                  prompt_tokens=plen, branches=info["branches"])
    out.write(kind="exp_done", exp=part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("model")
    ap.add_argument("--exps", default="ops,chain")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--budgets", default="", help="hours per part, e.g. chain=0.6,ops=0.6")
    ap.add_argument("--outer", action="store_true", help="one depth and arm at a time (low memory)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = Out(a.out / f"{a.model}.jsonl")
    t0 = time.time()
    M = Model(a.model, torch.device(a.device), getattr(torch, a.dtype))
    v = validate(M)
    out.write(kind="meta", model=a.model, spec=SPECS[a.model], validation=v, load_seconds=round(time.time() - t0, 1),
              dtype=a.dtype, device=torch.cuda.get_device_name(M.device) if M.device.type == "cuda" else str(M.device))
    print(a.model, "validation", v, flush=True)
    if not v["passed"]:
        raise RuntimeError(f"{a.model} failed validation: {v}")
    exps = a.exps.split(",")
    budgets = {k: float(v) * 3600 for k, v in (p.split("=") for p in a.budgets.split(",") if p)}
    for j, part in enumerate(exps):
        later = sum(budgets.get(e, 0) for e in exps[j + 1:])
        deadline = a.deadline - later
        n = a.limit or (CHAIN_PER_H if part == "chain" else OPS_ITEMS)
        t1 = time.time()
        try:
            run(M, out, part, n, deadline, a.outer)
        except Exception as e:                   # noqa: BLE001 - keep the other part running
            import traceback
            out.write(kind="error", exp=part, error=repr(e), trace=traceback.format_exc()[-2000:])
            print(a.model, part, "error", repr(e), flush=True)
        print(a.model, part, "done in", round(time.time() - t1), "s", flush=True)


if __name__ == "__main__":
    main()
