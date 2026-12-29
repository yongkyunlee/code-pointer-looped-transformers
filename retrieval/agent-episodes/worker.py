"""Run A1 points and episodes for one model, every planned depth, writing JSONL rows as they finish.

Usage: python worker.py OUT_DIR MODEL [--limit N] [--deadline EPOCH] [--device cuda:0]
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from engine import SPECS, Model
from envs import A1_HEADER, A1KB, A1Episode, a1_points, norm

HERE = Path(__file__).resolve().parent
# Depths per model. Ouro: trained 4, loops 1-3 are trained exits. Recurrent Llama 4 samples depths in training.
# Regular models run once.
PLAN = {"ouro14": (1, 2, 3, 4), "ouro26": (1, 2, 3, 4), "r4": (1, 2, 4, 8), "regular": (1,), "qwen": (1,)}
A1_DISTRACTORS = (0, 4)


class Out:
    def __init__(self, path):
        self.f = path.open("a")

    def write(self, **row):
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()


def call_toks(M, text):
    return M.encode(" " + text + "\n")


def decide(sess, ep, record):
    cands = ep.candidates()
    idx, info = sess.choose([call_toks(sess.M, t) for t, _ in cands], record_loops=record)
    return cands[idx][1], info, len(cands)


class Prefixes:
    """One cached session per (depth, prefix text); episodes fork it instead of re-reading the header."""
    def __init__(self, M):
        self.M, self.cache = M, {}

    def start(self, depth, text):
        for prefix in self.texts:
            if text.startswith(prefix):
                key = (depth, prefix)
                if key not in self.cache:
                    s = self.M.session(depth)
                    s.feed(self.M.encode(prefix))
                    self.cache[key] = s
                return self.cache[key].fork(), text[len(prefix):]
        return self.M.session(depth), text

    texts = []


def run_episode(M, depth, ep, record, prefixes):
    sess, rest = prefixes.start(depth, ep.prompt)
    sess.feed(M.encode(rest), want_loops=record)
    steps = []
    t0 = time.monotonic()
    while True:
        call, info, n = decide(sess, ep, record)
        res, done = ep.step(call)
        steps.append(dict(call=list(call), result=res[:200], ncand=n, branches=info["branches"], len=sess.len))
        if done:
            break
        sess.feed(M.encode(f"Result: {res}\nCall:"), want_loops=record)
    return dict(summary=ep.summary(), steps=steps, tokens=sess.len + len(sess.pending),
                block_tokens=sess.block_tokens + len(sess.pending) * M.blocks(depth),
                seconds=round(time.monotonic() - t0, 3))


def a1(M, out, depths, limit, deadline):
    data = json.loads((HERE / "a1_items.json").read_text())
    kb = A1KB(data["kb"])
    pre = Prefixes(M)
    pre.texts = [A1_HEADER + data["demo"]]
    items = [dict(it, demo=data["demo"]) for it in data["items"]]
    items = items[:limit] if limit else items
    for k, it in enumerate(items):
        if time.time() > deadline:
            out.write(kind="stopped", exp="a1", at=k)
            return
        for d in A1_DISTRACTORS:
            seed = 1000 * k + d
            for depth in depths:
                record = M.kind == "ouro" and depth == M.spec["native"]
                for p in a1_points(kb, it, d, seed):
                    ep = p["ep"]
                    sess, rest = pre.start(depth, ep.transcript())
                    sess.feed(M.encode(rest), want_loops=record)
                    call, info, n = decide(sess, ep, record)
                    gold = p["gold"]
                    ok = (call[0] == gold[0] and norm(call[1]) in {norm(a) for a in it["answers"]}) \
                        if gold[0] == "answer" and p["name"] != "CF" else tuple(call) == tuple(gold)
                    out.write(exp="a1", kind="point", model=M.name, depth=depth, item=it["group"],
                              category=it["category"], d=d, point=p["name"], call=list(call), gold=list(gold),
                              correct=bool(ok), tool_ok=call[0] == gold[0],
                              memory=(tuple(call) == tuple(p["memory"])) if "memory" in p else None,
                              ncand=n, prompt_tokens=sess.len, branches=info["branches"])
                ep = A1Episode(kb, it, d, seed, extra=[])
                r = run_episode(M, depth, ep, record, prefixes=pre)
                out.write(exp="a1", kind="episode", model=M.name, depth=depth, item=it["group"],
                          category=it["category"], d=d, **r)


@torch.inference_mode()
def validate(M):
    """Chunked cached feeding must match one uncached-equivalent feed, and Ouro/raven must match native forwards."""
    data = json.loads((HERE / "a1_items.json").read_text())
    text = A1Episode(A1KB(data["kb"]), dict(data["items"][0], demo=data["demo"]), 4, 0).prompt
    toks = M.encode(text)
    d = M.spec["native"]
    # Keep only logits between sessions, so four caches never sit on the T4 next to the weights.
    a = M.session(d)
    a.feed(toks)
    a_logits = a.logits
    del a
    b = M.session(d)
    cut = len(toks) // 2
    b.feed(toks[:cut])
    b.feed(toks[cut:-1])
    b.feed(toks[-1:])
    b_logits = b.logits
    del b
    c = M.session(d)
    c.feed(toks[:cut])
    f = c.fork()
    f.feed(toks[cut:])
    f_logits = f.logits
    del f
    c.feed(toks[cut:])
    c_logits = c.logits
    del c
    if M.device.type == "cuda":
        torch.cuda.empty_cache()
    ids = torch.tensor([toks], device=M.device)
    if M.kind == "ouro":
        nat = M.m(ids, use_cache=False, exit_at_step=d - 1, logits_to_keep=1).logits[0, -1].float()
    elif M.kind == "raven":
        pos = torch.arange(len(toks), device=M.device)
        nat = M.m(ids, input_states=M.noise[pos][None], num_steps=d, use_cache=False).logits[0, -1].float()
    else:
        nat = M.m(ids, use_cache=False).logits[0, -1].float()

    def rel(x, y):
        return float((x - y).norm() / y.norm())
    res = dict(chunked_rel=rel(b_logits, a_logits), native_rel=rel(a_logits, nat),
               fork_rel=rel(f_logits, a_logits), parent_rel=rel(c_logits, a_logits),
               top_same=int(a_logits.argmax()) == int(b_logits.argmax()) == int(nat.argmax()), tokens=len(toks))
    res["tolerance"] = 0.05 if M.name == "r4" else 0.02
    res["passed"] = res["top_same"] and max(res["chunked_rel"], res["native_rel"], res["fork_rel"],
                                            res["parent_rel"]) < res["tolerance"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = Out(a.out / f"{a.model}.jsonl")
    t0 = time.time()
    M = Model(a.model, torch.device(a.device), getattr(torch, a.dtype))
    v = validate(M)
    out.write(kind="meta", model=a.model, spec=SPECS[a.model], per=M.per, base=M.base, validation=v,
              load_seconds=round(time.time() - t0, 1), dtype=a.dtype,
              device=torch.cuda.get_device_name(M.device) if M.device.type == "cuda" else str(M.device))
    print(a.model, "validation", v, flush=True)
    if not v["passed"]:
        raise RuntimeError(f"{a.model} failed validation: {v}")
    t1 = time.time()
    try:
        a1(M, out, PLAN[a.model], a.limit, a.deadline)
    except Exception:
        out.write(kind="error", exp="a1", model=a.model, trace=traceback.format_exc())
        print(a.model, "FAILED", traceback.format_exc(), flush=True)
    out.write(kind="exp_done", exp="a1", seconds=round(time.time() - t1, 1))
    print(a.model, "done in", round(time.time() - t1), "s", flush=True)


if __name__ == "__main__":
    main()
