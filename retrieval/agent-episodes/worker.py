"""Run A1-A3 episodes for one model, every planned depth, writing JSONL rows as they finish.

Usage: python worker.py OUT_DIR MODEL [--exps a1,a2,a3] [--limit N] [--deadline EPOCH] [--device cuda:0]
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from engine import SPECS, Model
from envs import (A1_HEADER, A2_DEMO, A2_HEADER, A3_DEMO, A3_DEMO_THINK, A3_HEADER, A1KB, A1Episode, A2Episode,
                  A3Episode, a1_points, norm)

HERE = Path(__file__).resolve().parent
# Depths per model and experiment. Ouro: trained 4, loops 1-3 are trained exits. Recurrent Llama 4 and Huginn sample
# depths in training. Regular models run once.
PLAN = {
    "ouro14": dict(a1=(1, 2, 3, 4), a2=(1, 2, 3, 4), a3=(2, 3, 4), think=2, rule=(2, 4)),
    "ouro26": dict(a1=(1, 2, 3, 4), a2=(1, 2, 3, 4), a3=(2, 3, 4), think=2, rule=(2, 4)),
    "r4": dict(a1=(1, 2, 4, 8), a2=(1, 2, 4, 8), a3=(2, 4)),
    "huginn": dict(a1=(8, 32), a2=(4, 8, 16, 32), a3=()),
    "regular": dict(a1=(1,), a2=(1,), a3=(1,)),
    "qwen": dict(a1=(1,), a2=(1,), a3=(1,)),
}
A1_DISTRACTORS = (0, 4)
A2_CELLS = [(1, 0), (1, 1)] + [(h, m) for h in (2, 3, 4, 6) for m in (0, 1, 2)]
A2_PER_CELL = {"huginn": 24}
A3_TS = (1, 2, 4, 8)
A3_PER_T = 48
A3_THINK_TS = (1, 2, 4)
A3_RULE_TS = (2, 4)


class Out:
    def __init__(self, path):
        self.f = path.open("a")

    def write(self, **row):
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()


def call_toks(M, text):
    return M.encode(" " + text + "\n")


def decide(sess, ep, record, decision_depth=None):
    cands = ep.candidates()
    idx, info = sess.choose([call_toks(sess.M, t) for t, _ in cands], record_loops=record,
                            decision_depth=decision_depth)
    return cands[idx][1], info, len(cands)


def feed_segment(sess, text, record, rule=None):
    toks = sess.M.encode(text)
    if rule:
        sess.feed([])                                 # pending call tokens at the session (decision) depth
        if len(toks) > 1:
            sess.feed(toks[:-1], depth=rule)
        sess.feed(toks[-1:], want_loops=record)
    else:
        sess.feed(toks, want_loops=record)


class Prefixes:
    """One cached session per (depth, rule, prefix text); episodes fork it instead of re-reading the header."""
    def __init__(self, M):
        self.M, self.cache = M, {}

    def start(self, depth, text, rule=None):
        for prefix in self.texts:
            if text.startswith(prefix):
                key = (depth, rule, prefix)
                if key not in self.cache:
                    s = self.M.session(depth)
                    s.feed(self.M.encode(prefix), depth=rule)
                    self.cache[key] = s
                return self.cache[key].fork(), text[len(prefix):]
        return self.M.session(depth), text

    def keep_depth(self, depth):
        """Drop cached prefixes at other depths (a 32-loop Huginn prefix alone is about 1 GB)."""
        self.cache = {k: v for k, v in self.cache.items() if k[0] == depth}
        if self.M.device.type == "cuda":
            torch.cuda.empty_cache()

    texts = []


def run_episode(M, depth, ep, record, rule=None, thinking=False, prefixes=None):
    sess, rest = prefixes.start(depth, ep.prompt, rule) if prefixes else (M.session(depth), ep.prompt)
    feed_segment(sess, rest, record, rule)
    steps = []
    t0 = time.monotonic()
    while True:
        thought = None
        if thinking:
            thought = M.tok.decode(sess.generate_line(48))
            sess.feed(M.encode("Call:"), want_loops=record)
        call, info, n = decide(sess, ep, record)
        res, done = ep.step(call)
        steps.append(dict(call=list(call), result=res[:200], ncand=n, branches=info["branches"], thought=thought,
                          len=sess.len))
        if done:
            break
        feed_segment(sess, f"Result: {res}\n" + ("Thought:" if thinking else "Call:"), record, rule)
    return dict(summary=ep.summary(), steps=steps, tokens=sess.len + len(sess.pending),
                block_tokens=sess.block_tokens + len(sess.pending) * M.blocks(depth), fill_tokens=sess.fill_tokens,
                seconds=round(time.monotonic() - t0, 3))


def a1(M, out, depths, limit, deadline):
    data = json.loads((HERE / "a1_items.json").read_text())
    kb = A1KB(data["kb"])
    pre = Prefixes(M)
    pre.texts = [A1_HEADER + data["demo"]]
    items = [dict(it, demo=data["demo"]) for it in data["items"]]
    items = items[:limit] if limit else items
    if M.name == "huginn":
        items = items[::2]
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


def a2(M, out, depths, limit, deadline):
    per = limit or A2_PER_CELL.get(M.name, 64)
    pre = Prefixes(M)
    pre.texts = [A2_HEADER + A2_DEMO]
    # Huginn cannot hold a cached prefix at all four depths on a T4, so it runs one depth at a time,
    # native depth first. Other models keep depths innermost so a stopped run leaves paired cells.
    groups = [[d] for d in sorted(depths, key=lambda d: d != M.spec["native"])] if M.name == "huginn" else [depths]
    for group in groups:
        if len(group) == 1:
            pre.keep_depth(group[0])
        for k in range(per):
            for h, m in A2_CELLS:
                if time.time() > deadline:
                    out.write(kind="stopped", exp="a2", at=k, depths=list(group))
                    return
                seed = 10000 * h + 1000 * m + k
                for depth in group:
                    record = M.kind == "ouro" and depth == M.spec["native"]
                    r = run_episode(M, depth, A2Episode(h, m, seed), record, prefixes=pre)
                    out.write(exp="a2", kind="episode", model=M.name, depth=depth, h=h, m=m, seed=seed, **r)


def a3(M, out, plan, limit, deadline):
    per = limit or A3_PER_T
    pre = Prefixes(M)
    pre.texts = [A3_HEADER + A3_DEMO_THINK, A3_HEADER + A3_DEMO]
    arms = [("fixed", dep, None, False) for dep in plan["a3"]]
    if "think" in plan:
        arms.append(("think", plan["think"], None, True))
    if "rule" in plan:
        arms.append(("rule", plan["rule"][1], plan["rule"][0], False))
    for k in range(per):
        for T in A3_TS:
            if time.time() > deadline:
                out.write(kind="stopped", exp="a3", at=k)
                return
            seed = 100 * T + k
            for arm, depth, rule, thinking in arms:
                if (arm == "think" and T not in A3_THINK_TS) or (arm == "rule" and T not in A3_RULE_TS):
                    continue
                record = M.kind == "ouro" and depth == M.spec["native"] and arm == "fixed"
                try:
                    r = run_episode(M, depth, A3Episode(T, seed, thinking=thinking), record, rule=rule,
                                    thinking=thinking, prefixes=pre)
                except OverflowError as e:
                    out.write(exp="a3", kind="overflow", model=M.name, depth=depth, arm=arm, T=T, seed=seed,
                              error=str(e))
                    continue
                out.write(exp="a3", kind="episode", model=M.name, depth=depth, arm=arm, rule=rule, T=T, seed=seed,
                          **r)


@torch.inference_mode()
def validate(M):
    """Chunked cached feeding must match one uncached-equivalent feed, and Ouro/raven must match native forwards."""
    text = A2Episode(3, 1, 5).prompt
    toks = M.encode(text)
    d = M.spec["native"]
    # Keep only logits between sessions: four 32-loop Huginn caches do not fit on a T4 next to the weights.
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
    # FP16 drift grows with loop count: Huginn (32 loops) matched to 2e-6 in FP32 on the Mac but 0.07 in FP16.
    res["tolerance"] = {"huginn": 0.1, "r4": 0.05}.get(M.name, 0.02)
    res["passed"] = res["top_same"] and max(res["chunked_rel"], res["native_rel"], res["fork_rel"],
                                            res["parent_rel"]) < res["tolerance"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("model")
    ap.add_argument("--exps", default="a1,a2,a3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--budgets", default="", help="hours per experiment, e.g. a1=1.5,a2=1.5,a3=1.5")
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
    plan = PLAN[a.model]
    budgets = {k: float(v) * 3600 for k, v in (x.split("=") for x in a.budgets.split(",") if x)}
    exps = a.exps.split(",")
    for i, exp in enumerate(exps):
        t1 = time.time()
        # Each experiment may use all remaining time except what later experiments reserve.
        deadline = a.deadline - sum(budgets.get(e, 0) for e in exps[i + 1:])
        try:
            if exp == "a1":
                a1(M, out, plan["a1"], a.limit, deadline)
            elif exp == "a2":
                a2(M, out, plan["a2"], a.limit, deadline)
            elif exp == "a3" and plan["a3"]:
                a3(M, out, plan, a.limit, deadline)
        except Exception:
            out.write(kind="error", exp=exp, model=a.model, trace=traceback.format_exc())
            print(a.model, exp, "FAILED", traceback.format_exc(), flush=True)
        out.write(kind="exp_done", exp=exp, seconds=round(time.time() - t1, 1))
        print(a.model, exp, "done in", round(time.time() - t1), "s", flush=True)


if __name__ == "__main__":
    main()
