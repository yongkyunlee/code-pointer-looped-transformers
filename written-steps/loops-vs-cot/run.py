"""Loops vs written steps (side-by-side and T1), corrupted written steps (T2), hidden-step probes (T3).

    ~/.venvs/loop-mac/bin/python run.py MODEL STAGE      # STAGE: gate | pilot | side | t2 | t3
One model per process. Adapter, loaders and precision come from homing-test (copied unchanged).
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from adapter import Adapter
from prepare import stable_seed
import tasks

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
CONFIG = json.loads((HERE / "config.json").read_text()) if (HERE / "config.json").exists() else {}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def parity(ad):
    """Native forward against the manual loop, copied from homing-test/gates.py (first part)."""
    s = "The red box holds a pear. It holds a"
    c = ad.context([ad.ids(s)])
    initial = ad.initial(c, [stable_seed(s)])
    native = ad.native(c, initial)
    h = initial
    for d in range(1, ad.depth + 1):
        h = ad.step(h, c, d)
    logits = ad.read(h, c)
    delta = (logits - native).abs()
    atol, rtol = (0.001, 0.0001) if ad.dtype == torch.float32 else (0.025, 0.002)
    out = dict(max_error=delta.max().item(), native_top=native.argmax().item(), manual_top=logits.argmax().item(),
               elements_outside=int((delta > atol + rtol * native.abs()).sum()))
    out["pass"] = out["elements_outside"] == 0 and out["native_top"] == out["manual_top"]
    return out


def buckets(rows, key, size):
    groups = defaultdict(list)
    for r in rows:
        groups[len(r[key])].append(r)
    for g in groups.values():
        for i in range(0, len(g), size):
            yield g[i:i + size]


class Runner:
    def __init__(self, name):
        self.ad = Adapter(name)
        self.name = name
        self.tok = self.ad.tokenizer
        self.digits = [self.ad.ids(str(i))[-1] for i in range(10)]
        for i, t in enumerate(self.digits):
            assert self.tok.decode([t]).strip() == str(i), (i, self.tok.decode([t]))

    def passes(self, r):
        if self.name == "regular":
            return 16
        if self.name == "ouro":
            return 24 * r
        return 4 + 6 * r + 4

    def loops(self, rows, depths, states=False):
        """One forward per batch; read the next token after every depth in `depths`.
        For the regular model a depth is a layer count."""
        top = max(depths)
        for batch in buckets(rows, "ids", 16):
            with torch.no_grad(), self.ad.math(), self.ad.precision():
                c = self.ad.context([r["ids"] for r in batch])
                h = self.ad.initial(c, [stable_seed(r["id"]) for r in batch])
                for d in range(1, top + 1):
                    h = self.ad.step(h, c, d)
                    if d in depths:
                        logits = self.ad.read(h, c)
                        tops = logits.argmax(-1).tolist()
                        digit = logits[:, self.digits].argmax(-1).tolist()
                        for r, t, g in zip(batch, tops, digit):
                            r.setdefault("top", {})[d] = t
                            r.setdefault("digit", {})[d] = g
                    if states:
                        last = h[:, -1].float().cpu()
                        for r, v in zip(batch, last):
                            r.setdefault("state", {})[d] = v

    def generate(self, rows, r, max_new):
        for batch in buckets(rows, "ids", 16):
            seqs = [list(x["ids"]) for x in batch]
            n0 = len(seqs[0])
            done = [False] * len(batch)
            for _ in range(max_new):
                with torch.no_grad(), self.ad.math(), self.ad.precision():
                    c = self.ad.context(seqs)
                    h = self.ad.initial(c, [stable_seed(x["id"]) for x in batch])
                    for d in range(1, (16 if self.name == "regular" else r) + 1):
                        h = self.ad.step(h, c, d)
                    nxt = self.ad.read(h, c).argmax(-1).tolist()
                for i, t in enumerate(nxt):
                    seqs[i].append(t)
                    text = self.tok.decode(seqs[i][n0:])
                    if "Answer:" in text and "\n" in text.split("Answer:", 1)[1]:
                        done[i] = True
                    if "\n\n" in text:
                        done[i] = True
                if all(done):
                    break
            for x, s in zip(batch, seqs):
                x["generated"] = self.tok.decode(s[n0:])
                x["generated_tokens"] = len(s) - n0


def parse_answer(text, letter):
    if "Answer:" not in text:
        return None
    tail = text.split("Answer:", 1)[1].strip()
    if not tail.startswith(letter + "="):
        return None
    num = ""
    for ch in tail[len(letter) + 1:]:
        if ch.isdigit():
            num += ch
        else:
            break
    return int(num) if num else None


def parse_work(text, k):
    """Values the model wrote for b..(k), None where missing."""
    head = text.split("Answer:", 1)[0]
    vals = {}
    for part in head.replace(".", ",").split(","):
        part = part.strip()
        if len(part) >= 3 and part[1] == "=" and part[0] in tasks.LETTERS and part[2:].isdigit():
            vals.setdefault(part[0], int(part[2:]))
    return [vals.get(tasks.LETTERS[i]) for i in range(1, k + 1)]


def strip_rows(rows):
    return [{k: v for k, v in r.items() if k not in ("ids", "state")} for r in rows]


def main():
    name, stage = sys.argv[1], sys.argv[2]
    t0 = time.time()
    R = Runner(name)
    out = RAW / name / f"{stage}.json"
    rec = {"model": name, "stage": stage, "dtype": str(R.ad.dtype)}
    if stage == "gate":
        rec["parity"] = parity(R.ad)
        print(rec["parity"])
    elif stage == "pilot":
        rows = tasks.items("loops-vs-cot/pilot", [1, 2, 3, 5], 4)
        native = 16 if name == "regular" else R.ad.depth
        d_rows = [dict(r, ids=R.ad.ids(tasks.direct_prompt(r))) for r in rows]
        R.loops(d_rows, {native})
        w_rows = [dict(r, ids=R.ad.ids(tasks.written_prompt(r))) for r in rows]
        R.generate(w_rows, native, 60)
        for d, w in zip(d_rows, w_rows):
            k = d["k"]
            print(k, d["values"], "direct:", R.tok.decode([d["top"][native]]), "| written:", repr(w["generated"]))
        rec["direct"], rec["written"] = strip_rows(d_rows), strip_rows(w_rows)
    elif stage == "side":
        cfg = CONFIG["side"]
        rows = tasks.items(cfg["seed"], cfg["ks"], cfg["per_k"])
        depths = cfg["direct_depths"][name]
        d_rows = [dict(r, ids=R.ad.ids(tasks.direct_prompt(r))) for r in rows]
        R.loops(d_rows, set(depths))
        rec["direct"] = strip_rows(d_rows)
        rec["written"] = {}
        for r_ in cfg["written_depths"][name]:
            w_rows = [dict(r, ids=R.ad.ids(tasks.written_prompt(r))) for r in rows]
            R.generate(w_rows, r_, cfg["max_new"])
            for w in w_rows:
                w["answer"] = parse_answer(w["generated"], tasks.LETTERS[w["k"]])
                w["work"] = parse_work(w["generated"], w["k"])
                w["prompt_tokens"] = len(w["ids"])
            rec["written"][r_] = strip_rows(w_rows)
            print(name, "written", r_, f"{time.time() - t0:.0f}s", flush=True)
            save(out, rec)
        rec["passes"] = {d: R.passes(d) for d in set(depths) | set(cfg["written_depths"][name])}
    elif stage == "t2":
        cfg = CONFIG["t2"]
        rng = random.Random(cfg["seed"] + "/corrupt")
        rows = []
        for r in tasks.items(cfg["seed"], cfg["ks"], cfg["per_k"]):
            c = tasks.corrupted(r, rng)
            if c is None:
                continue
            m, delta, w = c
            rows.append(dict(r, m=m, delta=delta, written=w, kind="corrupt", ids=R.ad.ids(tasks.t2_prompt(r, w))))
            rows.append(dict(r, id=r["id"] + "/clean", kind="clean", ids=R.ad.ids(tasks.t2_prompt(r, r["values"]))))
        R.loops(rows, set(cfg["depths"][name]))
        rec["rows"] = strip_rows(rows)
    elif stage == "t3":
        cfg = CONFIG["t3"]
        rows = tasks.items(cfg["seed"], cfg["ks"], cfg["per_k"])
        rows = [dict(r, ids=R.ad.ids(tasks.direct_prompt(r))) for r in rows]
        depths = cfg["depths"][name]
        R.loops(rows, set(depths), states=True)
        states = torch.stack([torch.stack([r["state"][d] for d in range(1, max(depths) + 1)]) for r in rows])
        torch.save({"ids": [r["id"] for r in rows], "states": states.half()}, RAW / name / "t3_states.pt")
        rec["rows"] = strip_rows(rows)
    rec["seconds"] = time.time() - t0
    save(out, rec)
    print("wrote", out, f"{rec['seconds']:.0f}s")


if __name__ == "__main__":
    main()
