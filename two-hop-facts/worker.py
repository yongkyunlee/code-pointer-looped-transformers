"""Score every P2 prompt for the assigned models at every listed depth on one Kaggle T4.

Pass 1 reads the top token at the last prompt position after each depth, plus the ranks of the
bridge entity's and the answer's first tokens on two-hop prompts. Pass 2 teacher-forces each alias
whose first token was the top token at some depth and keeps a depth only if greedy decoding would
reproduce the whole alias. An item is correct at a depth when any alias passes both checks.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import time
import traceback

import torch

from adapter import MODELS, Adapter

HERE = Path(__file__).resolve().parent
TOKEN_BUDGET = 6144
GATE_PROMPTS = 12


def load_items():
    """Items with no answer alias cannot be scored; prepare.py kept one such Compositional Celebrities group."""
    items = [json.loads(l) for l in gzip.decompress((HERE / "items.jsonl.gz").read_bytes()).decode().splitlines()]
    return [x for x in items if x["answers"]]


def usable(answers):
    return [a for i, a in enumerate(answers) if i == 0 or len(a) >= 3]


def batches(seqs, budget):
    """Group sequence indices by exact length, then chunk by a token budget."""
    by_len = defaultdict(list)
    for i, s in enumerate(seqs):
        by_len[len(s)].append(i)
    for n in sorted(by_len):
        idx = by_len[n]
        size = max(1, budget // n)
        for k in range(0, len(idx), size):
            yield idx[k:k + size]


def run_groups(adapter, seqs, positions_of, consume, budget):
    """Run sweep over all sequences; on CUDA OOM halve the budget and retry that group."""
    pending = list(batches(seqs, budget))
    while pending:
        group = pending.pop(0)
        try:
            ids = torch.tensor([seqs[i] for i in group], device=adapter.device)
            pos = positions_of(len(seqs[group[0]]))
            for depth, logits in adapter.sweep(ids, pos):
                consume(group, depth, logits)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(group) == 1:
                raise
            half = len(group) // 2
            pending[:0] = [group[:half], group[half:]]


def gate(adapter, items):
    """Stepwise readout at native depth must give the native forward's top token on every gate prompt."""
    picks = [x for x in items if x["source"] == "twohopfact" and x["kind"] == "hop2"][:GATE_PROMPTS]
    rows = []
    native = adapter.spec["native"]
    for x in picks:
        ids = torch.tensor([adapter.encode(x["prompt"])], device=adapter.device)
        ref = adapter.native(ids)[0]
        got = dict(adapter.sweep(ids, [-1]))[native][0, 0] if native in adapter.spec["depths"] else None
        rows.append(dict(id=x["id"], native_top=int(ref.argmax()), stepwise_top=int(got.argmax()),
                         max_abs_diff=float((ref - got).abs().max()), ref_scale=float(ref.abs().max())))
    passed = all(r["native_top"] == r["stepwise_top"] for r in rows)
    return passed, rows


def score_model(name, device, items, out_dir):
    t0 = time.monotonic()
    adapter = Adapter(name, device)
    load_s = time.monotonic() - t0
    passed, gate_rows = gate(adapter, items)
    meta = dict(model=name, spec=MODELS[name], dtype=str(adapter.dtype), gate_passed=passed, gate=gate_rows,
                load_seconds=load_s, gpu=torch.cuda.get_device_name(device))
    print(name, "gate", passed, flush=True)
    if not passed:
        (out_dir / f"{name}.json").write_text(json.dumps(dict(meta=meta, rows=[])))
        return
    depths = MODELS[name]["depths"]
    budget = TOKEN_BUDGET // (2 if name in ("huginn", "ouro26") else 1)
    prompts = [adapter.encode(x["prompt"]) for x in items]
    alias_ids = [[adapter.encode(" " + a) for a in usable(x["answers"])] for x in items]
    first = [{a[0] for a in al if a} for al in alias_ids]
    bridge_tok = [adapter.encode(" " + x["bridge"])[0] if x["kind"] == "two" else -1 for x in items]
    answer_tok = [alias_ids[i][0][0] if x["kind"] == "two" else -1 for i, x in enumerate(items)]
    top = {d: [None] * len(items) for d in depths}
    ranks = {d: {} for d in depths}

    def consume1(group, depth, logits):
        last = logits[:, -1]
        tops = last.argmax(-1).tolist()
        for j, i in enumerate(group):
            top[depth][i] = tops[j]
            if bridge_tok[i] >= 0:
                row = last[j]
                ranks[depth][i] = (int((row > row[bridge_tok[i]]).sum()), int((row > row[answer_tok[i]]).sum()))

    t1 = time.monotonic()
    run_groups(adapter, prompts, lambda n: [n - 1], consume1, budget)
    print(name, "pass 1", round(time.monotonic() - t1), "s", flush=True)

    # pass 2: aliases whose first token was the top token at some depth
    jobs = []
    for i, al in enumerate(alias_ids):
        hit_depths = [d for d in depths if top[d][i] in first[i]]
        if not hit_depths:
            continue
        for k, a in enumerate(al):
            if a and any(top[d][i] == a[0] for d in hit_depths):
                if len(a) == 1:
                    jobs.append((i, k, None))
                else:
                    jobs.append((i, k, prompts[i] + a[:-1]))
    full = defaultdict(set)                        # (item) -> depths where some alias is fully greedy
    for i, k, seq in jobs:
        if seq is None:
            for d in depths:
                if top[d][i] == alias_ids[i][k][0]:
                    full[i].add(d)
    multi = [(i, k, seq) for i, k, seq in jobs if seq is not None]
    seqs = [s for _, _, s in multi]

    def consume2(group, depth, logits):
        pred = logits.argmax(-1).tolist()
        for j, g in enumerate(group):
            i, k, _ = multi[g]
            target = alias_ids[i][k]
            if top[depth][i] == target[0] and pred[j][-len(target):] == target:
                full[i].add(depth)

    def positions_for(n):
        return None

    # positions differ by alias length, so group by (sequence length, alias length)
    by_shape = defaultdict(list)
    for g, (i, k, s) in enumerate(multi):
        by_shape[(len(s), len(alias_ids[i][k]))].append(g)
    t2 = time.monotonic()
    for (n, m), gs in sorted(by_shape.items()):
        sub = [seqs[g] for g in gs]
        run_groups(adapter, sub, lambda n_, m=m: list(range(n_ - m, n_)),
                   lambda group, depth, logits, gs=gs: consume2([gs[j] for j in group], depth, logits), budget)
    print(name, "pass 2", len(multi), "aliases", round(time.monotonic() - t2), "s", flush=True)

    rows = []
    for i, x in enumerate(items):
        row = dict(id=x["id"], correct=sorted(full.get(i, ())), top={str(d): top[d][i] for d in depths})
        if bridge_tok[i] >= 0:
            row["ranks"] = {str(d): ranks[d][i] for d in depths}
            row["bridge_tok"], row["answer_tok"] = bridge_tok[i], answer_tok[i]
        rows.append(row)
    meta.update(seconds=time.monotonic() - t0, peak_bytes=torch.cuda.max_memory_allocated(device),
                pass2_aliases=len(multi))
    (out_dir / f"{name}.json").write_text(json.dumps(dict(meta=meta, rows=rows)))
    del adapter
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sources", default="", help="comma-separated sources to keep; default all")
    ap.add_argument("--thf-shots", type=int, choices=(0, 3), default=0,
                    help="3 prepends prepare.CLOZE_PREFIX to every TwoHopFact prompt")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    items = load_items()
    if args.sources:
        keep = set(args.sources.split(","))
        items = [x for x in items if x["source"] in keep]
    if args.thf_shots:
        from prepare import CLOZE_PREFIX
        items = [dict(x, prompt=CLOZE_PREFIX + x["prompt"]) if x["source"] == "twohopfact" else x for x in items]
    if args.limit:
        items = [x for x in items if x["source"] != "twohopfact"][: args.limit] + \
                [x for x in items if x["source"] == "twohopfact"][: args.limit]
    device = torch.device("cuda", 0)
    for name in args.models:
        try:
            score_model(name, device, items, args.out)
        except Exception:
            (args.out / f"{name}.error.txt").write_text(traceback.format_exc())
            print(name, "FAILED", traceback.format_exc(), flush=True)
            torch.cuda.empty_cache()
