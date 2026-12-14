"""Extract frozen states once per prompt, then fit and score held-out readers on one T4."""
import argparse
import gzip
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import torch

from models import load
from readers import align_states, final_rms, fit_alignment, fit_reader, geometry, predict_reader, raw_reader, read_logits


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def collect(engine, corpus):
    cache = {}
    for index, case in enumerate(corpus):
        ids, offsets, states, target, native_top = engine.encode(case["text"], case["seed"])
        assert len(ids) == len(offsets) == len(target) == len(native_top)
        assert all(state.shape == target.shape for state in states.values())
        n = min(24, len(ids))
        selected = [round(i * (len(ids) - 1) / max(n - 1, 1)) for i in range(n)]
        cache[case["id"]] = dict(ids=ids, offsets=offsets, states={k: v.cpu() for k, v in states.items()},
                                  target=target.cpu(), native=native_top.tolist(), selected=selected)
        if index % 60 == 0:
            print("Captured", index + 1, flush=True)
    return cache


def train_fold(cache, train_ids, sites):
    target = torch.cat([cache[i]["target"][cache[i]["selected"]] for i in train_ids]).cuda()
    fits = {}
    for site in sites:
        states = torch.cat([cache[i]["states"][site][cache[i]["selected"]] for i in train_ids]).cuda()
        fits[site] = fit_reader(states, target)
    return fits, final_rms(target), len(target)


def score_fold(engine, alignment, cache, test, sites, fits, scale, label, stream):
    test_ids = [case["id"] for case in test]
    records = []
    for case in test:
        batch = cache[case["id"]]
        ids = batch["ids"]
        cells = []
        for pos, (token, (start, end), final) in enumerate(zip(ids, batch["offsets"], batch["native"])):
            cells.append(dict(id=token, label=label(token), start=start, end=end, final=final,
                              final_label=label(final), next=ids[pos+1] if pos+1 < len(ids) else None, sites={}))
        records.append(dict(**case, tokens=cells))
    tokens = [token for record in records for token in record["tokens"]]
    input_ids = [token["id"] for token in tokens]
    for site in sites:
        h = torch.cat([cache[i]["states"][site] for i in test_ids]).cuda()
        tuned_id, prob = read_logits(predict_reader(fits[site], h), engine.O)
        raw_id, raw_prob = read_logits(raw_reader(h, scale), engine.O)
        columns = dict(tuned=tuned_id.tolist(), prob=prob.tolist(), raw=raw_id.tolist(), raw_prob=raw_prob.tolist())
        for key, distance in (("aligned", "drift"), ("identity", "identity_drift")):
            values = geometry(alignment, align_states(alignment, h, identity=key == "identity"), input_ids)
            columns[key] = values["euclidean_id"].tolist()
            columns[distance] = values["distance"].tolist()
        for j, token in enumerate(tokens):
            values = {k: v[j] for k, v in columns.items()}
            for reader in ("tuned", "raw", "aligned", "identity"):
                values[reader + "_label"] = label(values[reader])
            token["sites"][site] = values
    for row in records:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


@torch.inference_mode()
def run(name, corpus_path, out):
    started = time.monotonic()
    engine = load(name)
    reference = engine.validate()
    corpus = [json.loads(line) for line in corpus_path.read_text().splitlines()]
    assert len(corpus) == len({r["text"] for r in corpus}) == 240
    cache = collect(engine, corpus)
    sites = sorted(next(iter(cache.values()))["states"])
    alignment = fit_alignment(engine.O, engine.E, engine.vocab_ids)
    tokenizer_ids = set(engine.tokenizer.get_vocab().values())

    @lru_cache(maxsize=None)
    def label(tok):
        if tok not in tokenizer_ids:
            return f"[unused {tok}]"
        return engine.tokenizer.decode([tok], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    folds = []
    partial = out / (name + ".partial.gz")
    with gzip.open(partial, "wt", encoding="utf-8") as stream:
        for seed in sorted({c["seed"] for c in corpus}):
            train_ids = [c["id"] for c in corpus if c["seed"] != seed]
            test = [c for c in corpus if c["seed"] == seed]
            assert len(train_ids) == 180 and len(test) == 60
            fits, scale, n_train = train_fold(cache, train_ids, sites)
            score_fold(engine, alignment, cache, test, sites, fits, scale, label, stream)
            folds.append(dict(seed=seed, train_ids=train_ids, test_ids=[r["id"] for r in test],
                              train_positions=n_train))
            print("Scored", name, seed, round(time.monotonic() - started, 1), flush=True)
    output = out / (name + ".jsonl.gz")
    partial.replace(output)
    metadata = dict(engine.meta, name=name, fp16_reference=reference, folds=folds,
                    sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    corpus_sha256=hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                    seconds=time.monotonic()-started)
    write_json(out / (name + ".meta.json"), metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("retro", "dense", "ouro", "qwen"))
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.name, args.corpus, args.out)
