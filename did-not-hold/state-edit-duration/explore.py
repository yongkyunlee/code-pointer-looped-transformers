"""Exploratory arms added after the preregistered sweep (not preregistered).

regular: edit the subject span after every layer from 10 to 16 ("late-all"), and after layers 10 and 16 only.
llama4: replace the subject span of the prelude output, which the core re-reads on every loop ("input"),
        and the same together with state edits after every loop ("input+prefix/4").
Usage: python explore.py {regular,llama4}
"""
import json
import sys
import time
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from run import RAW, Runner, classify, gold, panel, save, span, env
from prepare import stable_seed


def llama_input(r, ids, seed, pos, donor_emb, donor_states, edit_states):
    ad = r.ad
    c = ad.context([ids])
    h = ad.initial(c, [seed])
    emb = c.emb.clone()
    emb[0, pos] = donor_emb[0, pos]
    from dataclasses import replace
    cc = replace(c, emb=emb)
    for d in range(1, 5):
        h = ad.step(h, cc, d)
        if edit_states:
            h = h.clone()
            h[0, pos] = donor_states[d - 1][0, pos]
    return ad.read(h, cc)


def main(model):
    gates = [json.loads((RAW / m / "gate.json").read_text()) for m in ("regular", "llama4")]
    joint = set.intersection(*({e["id"] for e in g["screen"] if e["eligible"]} for g in gates))
    keep = {r["id"] for r in json.loads((RAW / model / "measure.json").read_text())["rows"]}
    r = Runner(model)
    tok = r.ad.tokenizer
    rows, start = [], time.monotonic()
    for f, dn in panel(model):
        if f["id"] not in joint or f["id"] not in keep:
            continue
        bids, pos = span(tok, f["base"], f["subject"])
        dids, _ = span(tok, dn["text"], dn["subject"])
        g, gd = gold(tok, f["base"], f["answer"]), gold(tok, dn["text"], dn["answer"])
        seed = stable_seed(f["id"])
        row = dict(id=f["id"], relation=f["relation"])
        if model == "regular":
            _, dst, _ = r.forward(dids, seed, 16, [dict(edit=set())])
            arms = {"late-all/10-16": dict(edit=set(range(10, 17))), "late-pair/10,16": dict(edit={10, 16})}
            logits, _, _ = r.forward(bids, seed, 16, list(arms.values()), donor_states=dst, pos=pos)
            names = list(arms)
        else:
            dc = r.ad.context([dids])
            _, dst, _ = r.forward(dids, seed, 4, [dict(edit=set())])
            logits = torch.cat([llama_input(r, bids, seed, pos, dc.emb, dst, False), llama_input(r, bids, seed, pos, dc.emb, dst, True)])
            names = ["input", "input+prefix/4"]
        cls, top = classify(logits, g, gd)
        for i, n in enumerate(names):
            row[n] = dict(outcome=cls[i], top=top[i])
        rows.append(row)
    save(RAW / model / "explore.json", dict(model=model, env=env(), seconds=time.monotonic() - start, rows=rows))
    for n in names:
        c = sum(x[n]["outcome"] == "counterfactual" for x in rows)
        o = sum(x[n]["outcome"] == "original" for x in rows)
        print(model, n, "counterfactual", c, "original", o, "of", len(rows), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        main(sys.argv[1])
