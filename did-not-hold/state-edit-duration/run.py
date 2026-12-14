"""M11b state-edit duration. One model per process: python run.py {gate,measure} {regular,llama4}."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
from adapter import Adapter
from prepare import stable_seed

ROOT = Path(__file__).resolve().parent
M11 = ROOT.parent / "edit-thought-vs-memory"
RAW = ROOT / "raw"
PREREG = "0a0a2a25"
TOL_ABS, TOL_REL = 1e-3, 1e-4


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def panel(model):
    d = M11 if model == "regular" else M11 / "panels" / model
    want = dict(line.split()[::-1] for line in (d / "inputs.sha256").read_text().splitlines())
    for name in ("facts.jsonl", "donors.jsonl"):
        assert sha256((d / name).read_bytes()).hexdigest() == want[name], name
    facts = [json.loads(s) for s in (d / "facts.jsonl").read_text().splitlines()]
    donors = [json.loads(s) for s in (d / "donors.jsonl").read_text().splitlines()]
    assert [f["id"] for f in facts] == [x["id"] for x in donors]
    return list(zip(facts, donors))


def span(tok, text, subject):
    enc = tok.encode(text, add_special_tokens=False)
    a = text.casefold().index(subject.casefold())  # M11 generate.py span rule
    b = a + len(subject)
    pos = [i for i, (s, e) in enumerate(enc.offsets) if s < b and e > a]
    return enc.ids, pos


def gold(tok, text, answer):
    ids = tok.encode(text, add_special_tokens=False).ids
    whole = tok.encode(text + " " + answer, add_special_tokens=False).ids
    assert whole[:-1] == ids
    return whole[-1]


class Runner:
    def __init__(self, name):
        self.ad = Adapter(name)
        self.name = name
        self.native_depth = 16 if name == "regular" else 4

    def forward(self, ids, seed, depth, variants, donor_states=None, pos=None, trace=None):
        """Run each variant alone (batch size 1). MPS batching changes FP32 results by about 4e-5,
        which would break bit-identity with the unbatched eligibility runs."""
        outs = [self._forward(ids, seed, depth, [v], donor_states, pos, trace) for v in variants]
        return torch.cat([o[0] for o in outs]), outs[0][1], [o[2][0] for o in outs]

    def _forward(self, ids, seed, depth, variants, donor_states=None, pos=None, trace=None):
        """variants: list of dict(edit=set of visits, cut_after=int|None). Returns final logits [B,V] and states."""
        ad = self.ad
        B = len(variants)
        c = ad.context([ids] * B)
        h = ad.initial(c, [seed] * B)
        states = []
        emb = c.emb
        diffs = [[] for _ in range(B)]
        for d in range(1, depth + 1):
            cc = c
            cuts = [v.get("cut_after") is not None and d > v["cut_after"] for v in variants]
            if any(cuts):
                mask = torch.tensor([0.0 if x else 1.0 for x in cuts], device=emb.device).view(B, 1, 1)
                cc = replace(c, emb=emb * mask)
            h = ad.step(h, cc, d)
            if any(d in v["edit"] for v in variants):
                h = h.clone()
                for b, v in enumerate(variants):
                    if d in v["edit"]:
                        h[b, pos] = donor_states[d - 1][0, pos]
            states.append(h[:1].clone())
            if trace is not None and self.name != "regular":
                lg = ad.read(h, c)
                for b in range(B):
                    diffs[b].append((lg[b, trace[1]] - lg[b, trace[0]]).item())
        return ad.read(h, c), states, diffs


def env():
    return dict(python=platform.python_version(), packages={n: version(n) for n in ("torch", "transformers", "tokenizers", "numpy")},
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                memory_bytes=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
                preregistration=PREREG, source_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in ("run.py", "adapter.py", "prepare.py", "models.json")})


def gate(model):
    r = Runner(model)
    tok = r.ad.tokenizer
    out = dict(model=model, env=env())
    rows = []
    for text in (M11 / "heldout.txt").read_text().splitlines():
        ids = r.ad.ids(text)
        c = r.ad.context([ids])
        init = r.ad.initial(c, [stable_seed(text)])
        native = r.ad.native(c, init)
        manual, _, _ = r.forward(ids, stable_seed(text), r.native_depth, [dict(edit=set())])
        diff = (manual - native).abs()
        rows.append(dict(text=text, max_gap=diff.max().item(), same_top=native.argmax().item() == manual.argmax().item(),
                         finite=bool(torch.isfinite(native).all() & torch.isfinite(manual).all()),
                         outside=int((diff > TOL_ABS + TOL_REL * native.abs()).sum())))
    out["parity"] = rows
    out["parity_pass"] = all(x["same_top"] and x["finite"] and x["outside"] == 0 for x in rows)
    # Eligibility and span alignment.
    elig, excluded = [], []
    for f, dn in panel(model):
        bids, bpos = span(tok, f["base"], f["subject"])
        dids, dpos = span(tok, dn["text"], dn["subject"])
        aligned = bpos == dpos and len(bids) == len(dids) and all(a == b for i, (a, b) in enumerate(zip(bids, dids)) if i not in bpos)
        if not aligned:
            excluded.append(f["id"])
            continue
        g, gd = gold(tok, f["base"], f["answer"]), gold(tok, dn["text"], dn["answer"])
        seed = stable_seed(f["id"])
        lb, _, _ = r.forward(bids, seed, r.native_depth, [dict(edit=set())])
        ld, _, _ = r.forward(dids, seed, r.native_depth, [dict(edit=set())])
        elig.append(dict(id=f["id"], relation=f["relation"], base_top=lb.argmax().item(), donor_top=ld.argmax().item(),
                         gold=g, donor_gold=gd, eligible=lb.argmax().item() == g and ld.argmax().item() == gd and g != gd))
    out["excluded_unaligned"] = excluded
    out["screen"] = elig
    counts = {}
    for e in elig:
        if e["eligible"]:
            counts[e["relation"]] = counts.get(e["relation"], 0) + 1
    out["eligible_counts"] = counts
    # No-op: self-donor at every site on the first 20 eligible facts.
    noop = []
    facts = {f["id"]: (f, dn) for f, dn in panel(model)}
    for e in [e for e in elig if e["eligible"]][:20]:
        f, _ = facts[e["id"]]
        ids, pos = span(tok, f["base"], f["subject"])
        seed = stable_seed(f["id"])
        clean, st, _ = r.forward(ids, seed, r.native_depth, [dict(edit=set())])
        variants = [dict(edit={d}) for d in range(1, r.native_depth + 1)] + [dict(edit=set(range(1, r.native_depth + 1)))]
        got, _, _ = r.forward(ids, seed, r.native_depth, variants, donor_states=st, pos=pos)
        noop.append(dict(id=e["id"], exact=all(torch.equal(got[b:b+1].view(torch.int32), clean.view(torch.int32)) for b in range(len(variants)))))
    out["noop"] = noop
    out["noop_pass"] = bool(noop) and all(x["exact"] for x in noop)
    save(RAW / model / "gate.json", out)
    print(model, "parity", out["parity_pass"], "noop", out["noop_pass"], "eligible", counts, "unaligned", len(excluded), flush=True)


def classify(logits, g, gd):
    top = logits.argmax(-1).tolist()
    return ["original" if t == g else "counterfactual" if t == gd else "other" for t in top], top


def measure(model):
    gates = [json.loads((RAW / m / "gate.json").read_text()) for m in ("regular", "llama4")]
    assert all(x["parity_pass"] and x["noop_pass"] for x in gates), "gate failed"
    joint = set.intersection(*({e["id"] for e in g["screen"] if e["eligible"]} for g in gates))
    r = Runner(model)
    tok = r.ad.tokenizer
    D = r.native_depth
    if model == "regular":
        arms = {f"single/{l}": dict(edit={l}) for l in range(1, 17)}
        arms.update({f"prefix/{l}": dict(edit=set(range(1, l + 1))) for l in range(1, 17)})
        plans = [(D, arms)]
    else:
        native = {f"single/{v}": dict(edit={v}) for v in range(1, 5)}
        native.update({f"prefix/{k}": dict(edit=set(range(1, k + 1))) for k in range(1, 5)})
        native.update({f"cut-single/{v}": dict(edit={v}, cut_after=v) for v in range(1, 4)})
        native.update({f"cut-only/{v}": dict(edit=set(), cut_after=v) for v in range(1, 4)})
        native["clean"] = dict(edit=set())
        extra = {"x8-single/1": dict(edit={1}), "x8-prefix/8": dict(edit=set(range(1, 9))), "x8-clean": dict(edit=set())}
        plans = [(D, native), (8, extra)]
    rows = []
    start = time.monotonic()
    for f, dn in panel(model):
        if f["id"] not in joint:
            continue
        bids, pos = span(tok, f["base"], f["subject"])
        dids, _ = span(tok, dn["text"], dn["subject"])
        g, gd = gold(tok, f["base"], f["answer"]), gold(tok, dn["text"], dn["answer"])
        seed = stable_seed(f["id"])
        row = dict(id=f["id"], relation=f["relation"], gold=g, donor_gold=gd, n_span=len(pos))
        for depth, arms in plans:
            _, dst, _ = r.forward(dids, seed, depth, [dict(edit=set())])
            names = list(arms)
            logits, _, diffs = r.forward(bids, seed, depth, [arms[n] for n in names], donor_states=dst, pos=pos, trace=(g, gd))
            cls, top = classify(logits, g, gd)
            for i, n in enumerate(names):
                row[n] = dict(outcome=cls[i], top=top[i],
                              margin=(logits[i, gd] - logits[i, g]).item(), **({"visit_diffs": diffs[i]} if model != "regular" else {}))
        rows.append(row)
        if len(rows) % 25 == 0:
            print(model, len(rows), f"{time.monotonic()-start:.0f}s", flush=True)
    save(RAW / model / "measure.json", dict(model=model, env=env(), seconds=time.monotonic() - start,
                                           peak_metal_driver_bytes=torch.mps.driver_allocated_memory(), rows=rows))
    print(model, "done", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["gate", "measure"])
    p.add_argument("model", choices=["regular", "llama4"])
    a = p.parse_args()
    torch.set_num_threads(4)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        (gate if a.stage == "gate" else measure)(a.model)
