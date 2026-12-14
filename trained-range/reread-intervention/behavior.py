"""Depth-grid decoding and the full-sequence donor condition of P2."""
import importlib.util
import sys

import torch

from common import BANK, DEPTH, GRID, GROWTH, archived_screen, save
from gates import PROMPTS, buckets
from measure import clean_bank, follow


def depth_module():
    # Its sibling imports (adapters, prompts) are unique in the P2 process.
    sys.path.append(str(DEPTH))
    spec = importlib.util.spec_from_file_location("original_depth_worker", DEPTH / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Decoder:
    """Right-pad and read the final real position, as in the original 00zi grid."""
    def __init__(self, ad):
        from transformers import AutoTokenizer
        from common import PINS
        self.ad = ad
        self.model = ad.m
        # Reuse M5's position-aware exit with the P2 model in its native dtype.
        sys.path.append(str(GROWTH))
        spec = importlib.util.spec_from_file_location("growth_adapter", GROWTH / "adapter.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.name, self.st, self.m, self.raven = ad.name, ad.stack, ad.m, ad.raven
        self.logits = module.Adapter.logits.__get__(self)
        spec = PINS[ad.name]
        self.tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"],
            code_revision=spec["revision"], trust_remote_code=True, local_files_only=True)

    def sweep(self, prefixes, seeds, depths, damped=False):
        assert not damped
        lengths = list(map(len, prefixes))
        width = max(lengths)
        c = self.ad.context([s + [0] * (width - len(s)) for s in prefixes])
        last = (torch.arange(len(prefixes), device=c.ids.device),
                torch.tensor(lengths, device=c.ids.device) - 1)
        h = self.ad.initial(c, seeds)
        for d in range(1, max(depths) + 1):
            h = self.ad.step(h, c, d)
            if d in depths:
                yield d, h[last], self.logits(h, c, last)


def grid(ad, out):
    original = depth_module()
    decoder = Decoder(ad)
    panel = []
    for p in BANK[:20]:
        text = p["text"]
        ids = ad.ids(text)
        assert original.PROMPTS[p["id"]]["text"] == text
        assert ids == decoder.tokenizer.encode(text, add_special_tokens=False)
        panel.append(dict(id=p["id"], ids=ids))
    dest = out / "depth" / "clozes.json"
    if dest.exists():
        return
    seqs = [p["ids"] for p in panel]
    seeds = [17] * len(panel)
    rows = [dict(p, top=[], tokens_text=[], generations={}) for p in panel]
    for d, h, logits in decoder.sweep(seqs, seeds, range(1, 65)):
        if not torch.isfinite(logits).all() or not torch.isfinite(h).all():
            raise FloatingPointError(f"Nonfinite depth trace at loop {d}, items {[p['id'] for p in panel]}")
        for row, token in zip(rows, logits.argmax(-1).tolist(), strict=True):
            row["top"].append(token)
            row["tokens_text"].append(decoder.tokenizer.decode([token], clean_up_tokenization_spaces=False))
    for d in GRID:
        first = [r["top"][d-1] for r in rows]
        try:
            answers = original.continuations(decoder, seqs, seeds, d, False, first)
        except ValueError as e:
            if "Non-finite" not in str(e):
                raise
            raise FloatingPointError(f"{e}, items {[p['id'] for p in panel]}") from e
        for r, (ids, text, stop) in zip(rows, answers, strict=True):
            label, _ = original.classify(r["id"], text)
            r["generations"][d] = dict(ids=ids, text=text, stop=stop, label=label)
    save(dest, rows)
    print(ad.name, "depth grid", [r["id"] for r in rows], flush=True)


def wipes(ad, out):
    screen = archived_screen(ad.name)
    docs = {p["id"]: p for p in PROMPTS}
    tested = {r["id"]: r for r in screen["tested"]}
    jobs = [dict(tested[i], seed=docs[i]["seed"]) for i in screen["selected"]]
    for group in buckets(jobs, 24):
        dest = out / "wipe" / (group[0]["id"] + ".json")
        if dest.exists():
            continue
        try:
            rows = wipe_group(ad, group, docs)
        except FloatingPointError as e:
            e.evidence = dict(recipients=[p["id"] for p in group])
            raise
        save(dest, rows)
        print(ad.name, "wipe", rows[0]["id"], len(rows), flush=True)


def wipe_group(ad, group, docs):
    # Clean recipient and donor have their own positions, seeds and treatment.
    clean = clean_bank(ad, [group], (8,), 32)
    donor_ids = list(dict.fromkeys(p["donor"] for p in group))
    donor_seqs = [ad.ids(docs[i]["text"]) for i in donor_ids]
    assert all(len(s) == len(group[0]["ids"]) for s in donor_seqs)
    c = ad.context(donor_seqs)
    h = ad.initial(c, [docs[i]["seed"] for i in donor_ids])
    for d in range(1, 9):
        h = ad.step(h, c, d)
    donors = dict(zip(donor_ids, h.unbind(), strict=True))
    recipient = ad.context([p["ids"] for p in group])
    h = torch.stack([donors[p["donor"]] for p in group])
    _, wiped, _ = follow(ad, recipient, h, 8, 32)
    rows = [dict(id=p["id"], donor=p["donor"], gold=p["gold"], clean=clean[p["id"]]["top"],
                 wiped=t) for p, t in zip(group, wiped, strict=True)]
    return rows


def measure(ad, out):
    grid(ad, out)
    wipes(ad, out)
